"""Open-ASR alternatives including words omitted entirely from the first pass.
Use full hypotheses on both sides of a possible gap, with word-order constraints.
"""
from word8 import Text,Alphabet,flat,stripped
from choice8 import collect,clamp,critical
from evidence8 import matrix
from vote8 import evidence,risk,preserving
from rescore8 import compute
import numpy as np,torch,math
def inserted(s,words,fields,tracks,cap=4):
 if not s.flat or not s.aligned:return []
 cands=[]
 for j,(word,row) in enumerate(zip(words,fields)):
  if word.lower() in s.flat or risk(word) or critical(word) or len(word)<2:continue
  g,tg,a,ta,b,tb,ct,tc,ss,st,tm,aa,bb=map(float,row)
  if max(ss-2.25,st-2.,g-1.6,(b-1.1)*7.,ct+2.)<0:continue
  locs=set()
  for loc in (tg,tm,tb,tc):
   k=int(np.searchsorted(s.pos,loc))
   for i in (k,k-1,k+1):
    if not 0<=i<=len(s.flat):continue
    l=s.pos[i-1] if i else -1.;r=s.pos[i] if i<len(s.flat) else float(s.t)
    if r-l<2 or loc<l-1. or loc>r+1.:continue
    locs.add(i)
  out=[]
  for i in sorted(locs):
   l=float(s.pos[i-1]) if i else -1.;r=float(s.pos[i]) if i<len(s.flat) else float(s.t)
   if i and i<len(s.flat) and s.breaks[i]!=s.breaks[i-1]:continue
   if (i<len(s.flat) and s.flat[i]==word[-1]) or (i and s.flat[i-1]==word[0]):continue
   idx=s.ch[i] if i<len(s.ch) else s.ch[-1]+1
   if critical(s.raw[max(0,idx-1):idx+1]):continue
   low=max(0,math.floor(l+.5));hi=min(s.t,max(low+1,math.ceil(r)))
   if low>=hi:continue
   t=int(np.argmax(tracks[3,low:hi,j]))+low
   g1,a1,b1=map(float,tracks[:3,t,j])
   here=g1+3*(a1-1.)
   ctc=ct if l-1<=tc<=r+1 else min(-8.,ct)
   gap=r-l
   value=(clamp((here+2)*.62,-1.5,5.5)+clamp((b1-.65)*5,-1.1,4.)+
          clamp((ctc+5.)*.34,0.,1.8)-clamp((1.7*len(word)-gap)*.55,0.,3.)+
          .30*(i==0)+min(.5,.05*gap))
   if value<1.75:continue
   left=max(0.,float(max(l+.2,t-1.75*len(word))));right=min(s.t,float(min(r+.3,t+1.75*len(word)+1.)))
   out.append(dict(word=word,old='',u=idx,v=idx,left=left,right=right,loc=float(t),g=g,a=a,b=b,ct=ct,gt=tg,at=ta,bt=tb,mt=tm,
                   ascore=ss,local=st,g1=g1,a1=a1,b1=b1,c1=ctc,here=here,sim=0.,prox=0.,anchor=0.,unsafe=False,proposal=value,room=gap))
  if out:cands.append(max(out,key=lambda v:v['proposal']))
 return sorted(cands,key=lambda v:(-v['proposal'],v['word']))[:cap]
def expand(hyp,words,alphabet,idx,out,grids,limit=10):
 fields,tracks=matrix(out,grids)
 s=Text(hyp,out['logits'],idx)
 offers,kept,tops=collect(s,words,fields,tracks,alphabet,max_edits=limit)
 new=inserted(s,words,fields,tracks)
 z=dict(raw=hyp,offers=offers+new,kept=kept,aligned=s.aligned,frames=s.t)
 for t in offers+new:
  peers=[v for v in tops if v['word']!=t['word'] and abs(v['loc']-t['loc'])<=4]
  best=max((v['here'] for v in peers),default=-5.)
  t.update(margin=t['here']-max(-5.,best),
           scoreRank=sum(float(k)>t['ascore'] for k in fields[:,8]),
           region=float((t['right']-t['left'])/max(1,len(t['word']))))
 return z
def rewrite(s,raw,z):
 if z['old']:return preserving(s,raw,z)
 # Allow insertion at a verified raw gap only. Preserve warning and punctuation on both sides.
 if stripped(s).strip()!=raw or not raw or any(c in s for c in '[]') or s!=raw:return None
 a=z['u'];b=z['v']
 if not (0<=a==b<=len(s)) or z['word'] in s:return None
 text=s[:a]+z['word']+s[b:]
 if risk(text)!=risk(s):return None
 return text
def rich_features(row,z):
 # Numeric evidence only. No speaker, wave ID, row number, word identities or training labels.
 x=row['raw'];w=z['word'];old=z['old']
 start=z['u'];end=z['v']
 center=z['loc']
 t=z['right']-z['left'];num=len(w)
 on=max(1,len(old));sz=max(1,num)
 idx=evidence(z,'all')
 values=[z[n] for n in ('g','a','b','ct','ascore','local','g1','a1','b1','c1','here','prox','anchor','proposal',
                          'll','body','suffix_gain','gap','basecost','deltaLen','first','txt','tBody','tRight','tCost',
                          'margin','scoreRank','region')]
 values.extend([abs(z[n]-center) for n in ['gt','at','bt','mt']])
 values.extend([z['g1']-z['g'],z['a1']-z['a'],z['b1']-z['b'],z['ll']-z['txt'],
                z['body']-z['tBody'],z['suffix_gain']-z['tRight'],z['body']/sz,z['ll']/sz,z['basecost']/on,
                len(x),num,len(old),len(old)-num,not old,z.get('room',0.),t,start==0,end==len(x),
                w.startswith(old),w.endswith(old),old.startswith(w),old.endswith(w),int(w in old),int(old in w),
                z['unsafe'],idx])
 return np.asarray(values,dtype='float32')
def make_features(row):
 return [rich_features(row,z) for z in row['offers']]

