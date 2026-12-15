"""Prepare possible edits from the actual first-pass output and acoustic times only.
The ICU fallback concerns Mandarin spelling alternatives, never a Tiantai phoneme label.
"""
from pathlib import Path
from functools import lru_cache
import re,json,unicodedata,math,numpy as np
import torch
from torch.nn import functional as F
D=Path(__file__).resolve().parents[1]/'models'
def traceback(em,ids):
 T,L=em.shape
 if len(ids)<1 or T<len(ids):return None
 allow=np.zeros(L,bool);allow[3::2]=ids[1:]!=ids[:-1]
 f=np.full(L,-1e7,np.float32);f[0]=0
 path=np.empty((T,L),np.int8);c=np.full((3,L),-1e7,np.float32)
 for i in range(T):
  c[0]=f;c[1,1:]=f[:-1];c[2,2:]=f[:-2];c[2,~allow]=-1e7
  path[i]=c.argmax(0)
  f=c.max(0)+em[i]
 pos=L-1-int(f[-2]>f[-1])
 lo=np.full(len(ids),T);hi=np.full(len(ids),-1)
 for i in range(T-1,-1,-1):
  if pos%2:
   lo[pos//2]=i
   if hi[pos//2]<0:hi[pos//2]=i
  pos-=int(path[i,pos])
 if (hi<0).any():return None
 return ((lo+hi)*.5).tolist()
def flat(raw):
 step=[];cs=[]
 for j,c in enumerate(raw):
  for a in unicodedata.normalize('NFKC',c).lower():
   if a.isalnum():step.append(j);cs.append(a)
 return ''.join(cs),step
def stripped(s):return s.replace('[不确定]','').replace('[听不清]','')
def ctc_positions(text,logits,alphabet):
 if not text:return []
 ids=np.array([alphabet.get(c,-1) for c in text])
 lab=np.zeros(len(ids)*2+1,np.int64);lab[1::2]=ids
 x=logits[:,torch.tensor(lab.clip(0),device=logits.device)].float()
 if min(ids)<0:x[:,lab<0]=logits[:,1:].amax(-1)[:,None]
 return traceback(x.cpu().numpy(),ids)
def local_ctc(logits,ids,width,flags):
 # Word probabilities sum local CTC alignments ending at each allowed frame.
 # A repeated letter needs a blank between its occurrences. Nonadjacent wildcard gaps disallowed.
 if not len(ids):return logits.new_empty((len(logits),0))
 pd=logits.float().softmax(-1)
 blank=pd[:,0];k=11
 chain=F.pad(blank,(k,0)).unfold(0,k,1)[:len(pd)].flip(-1)
 coef=F.pad(chain[:,:-1].cumprod(-1),(1,0),value=1.)
 prev=pd.index_select(1,ids[:,0])
 active=prev*(1.-F.pad(prev,(0,0,1,0))[:-1])
 for j in range(1,ids.shape[1]):
  vals=F.pad(active,(0,0,k,0)).unfold(0,k,1)[:len(pd)].flip(-1)
  joined=(vals*coef[:,None,:]).sum(-1)-vals[:,:,0]*(ids[:,j-1]==ids[:,j]).float()
  now=pd.index_select(1,ids[:,j])*joined.clamp_min(0.)
  active=torch.where((width>j)[None],now,active)
 return active*flags.float()[None]
def ctc_table(words,alphabet,device):
 if not words:return None
 lengths=[len(w) for w in words];width=max(lengths)
 tab=[[alphabet.get(c,0) for c in w]+[0]*(width-len(w)) for w in words]
 return (torch.tensor(tab,device=device),torch.tensor(lengths,device=device),torch.tensor([0 not in a[:n] for a,n in zip(tab,lengths)],device=device))
class Text:
 def __init__(self,raw,logits,alphabet):
  self.raw=raw;self.flat,self.ch=flat(raw);N=len(self.flat);T=len(logits)
  self.t=T
  self.pos=ctc_positions(self.flat,logits,alphabet)
  self.aligned=self.pos is not None
  if self.pos is None:self.pos=[float((i+.5)*T/max(N,1)-.5) for i in range(N)]
  self.pos=np.array(self.pos)
  self.breaks=np.cumsum([0]+[int(b-a>1 and any(c in '，。！？；,.!?;\n' for c in raw[a+1:b])) for a,b in zip(self.ch,self.ch[1:])])
 def center(self,a,b):
  return float(.5*(self.pos[a]+self.pos[b-1]))
 def raw_span(self,a,b):
  return self.ch[a],self.ch[b-1]+1
 def span(self,a,b):
  p=self.pos;n=self.t
  l=max(0.,p[a]-3.,(p[a-1]+p[a])*.5 if a else 0.)
  r=min(n,p[b-1]+4.,(p[b]+p[b-1])*.5+.7 if b<len(p) else n)
  return float(l),float(r)
 def has(self,w):
  start=0
  while True:
   j=self.flat.find(w,start)
   if j<0:return
   yield j,j+len(w);start=j+1
 def site(self,loc,lens):
  if not self.flat:return []
  at=int(np.argmin(abs(self.pos-loc)));out=[]
  for n in lens:
   if n>len(self.flat) or n<1:continue
   for a in range(max(0,at-n),min(at+2,len(self.flat)-n+1)):
    b=a+n
    if self.breaks[a]==self.breaks[b-1] and abs(self.center(a,b)-loc)<=5.5:
     out.append((a,b))
  return out
class Alphabet:
 def __init__(self,base='hearB'):
  self.conf=json.loads((D/(base+'_confusions.json')).read_text())
  self.near={c:dict(v) for c,v in self.conf['assoc'].items()}
  self.outline=json.loads((D/'outline8.json').read_text())
 @lru_cache(maxsize=131072)
 def changed(self,c,d):
  if c==d:return 1.,'同字'
  n=max(self.near.get(c,{}).get(d,0.),self.near.get(d,{}).get(c,0.))
  if n>.004:return .55+min(.33,7*n),'训练混淆'
  if self.outline.get(c,c)==self.outline.get(d,d):return .67,'普通话同拼'
  return 0.,''
 def similar(self,c,d):return self.changed(c,d)[0]
 @lru_cache(maxsize=65000)
 def match(self,a,b):
  if a==b:return 1.
  m=len(a);n=len(b)
  if not m or not n:return 0.
  if n==m==1:return self.similar(a,b)
  # Sequence similarity preserving the order of the letters.
  last=[0.]*(n+1)
  for c in a:
   z=[0.]
   for j,d in enumerate(b):z.append(max(z[-1],last[j+1],last[j]+self.similar(c,d)))
   last=z
  return min(1.,last[-1]/(.55*max(m,n)+.45*min(m,n)))
 def neighbors(self,s,w):
  n=len(w);M=len(s.flat)
  # Avoid a full combinatorial search. Collect only plausible same-length competitors
  # and one-shorter forms. Site-specific alternative lengths are considered later.
  top=[];first=w[0]
  for a,c in enumerate(s.flat):
   p=self.similar(c,first)
   if not p:continue
   for j in range(n,max(0,n-2),-1):
    b=a+j
    if b>M or s.breaks[b-1]!=s.breaks[a]:continue
    old=s.flat[a:b]
    if n==1:
     top.append((p,a,b));continue
    if j==1:
     if c!=first and p>=.58:top.append((.82*p,a,b))
     continue
    t=self.match(old,w)
    if t>.53:top.append((t,a,b))
  return sorted(top,reverse=True)[:3]
def tsec(t,duration):
 return float(max(0,min(t/13.,duration)))
def boundsec(l,r,duration,offset=0.):
 a=tsec(l,duration);b=tsec(r,duration)
 if b-a<.31:
  a=max(0,min(a-.14,duration-.32));b=min(duration,max(b+.17,a+.32))
 return round(offset+a,3),round(offset+b,3)
