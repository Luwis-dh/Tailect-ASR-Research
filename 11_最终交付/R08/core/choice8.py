"""Search likely time-local edits. Candidate construction uses model evidence, never answers."""
import math,numpy as np
from word8 import Text,Alphabet,flat,boundsec
PROTECT=set('不没无别未非否错约年月日点时号斤元零一二三四五六七八九十百千万亿两几0123456789')
def critical(s):return ''.join(c for c in s if c in PROTECT)
def sigmoid(x):return 1/(1+math.exp(-max(-35,min(35,float(x)))))
def clamp(x,lo,hi):return max(lo,min(hi,float(x)))
def collect(s,words,fields,tracks,alphabet,max_edits=10,spell=True):
 # Tracks follow the full word bank. Deliberate split of an ASR spelling and an acoustic hit.
 offers=[];kept=[];alltops=[]
 if not s.flat:return offers,kept,alltops
 for j,(w,v) in enumerate(zip(words,fields)):
  g,tg,a,ta,b,tb,ct,tc,ss,st,tm,aa,bb=map(float,v)
  g0=tracks[0,:,j];a0=tracks[1,:,j];b0=tracks[2,:,j]
  m=[g,tg,a,ta,b,tb,ct,tc,ss,st,tm,aa,bb]
  z=w.lower()
  evidence=dict(word=w,g=g,a=a,b=b,ascore=ss,ct=ct,local=st,gt=tg,at=ta,bt=tb,mt=tm)
  exact=list(s.has(z))
  if exact:
   for u,t in exact:
    xt=s.center(u,t);l,r=s.span(u,t);k=int(clamp(round(xt),0,s.t-1))
    kept.append(dict(**evidence,loc=xt,left=l,right=r,confidence=float(tracks[3,k,j]),near=abs(xt-tg)<=5,g_here=float(g0[k])))
   continue
  if not spell:
   b=0;ct=-30.;tb=tg;st=ss;tm=tg
  # Rank using independent spoken, character, and same-time evidence.
  prelim=max(ss-2.,g-2.,st-1.,(b-1.23)*7.,(ct+3.)*.9)
  near=alphabet.neighbors(s,z) if spell else []
  if len(near)==0 and prelim< -2.7:continue
  if not near and ss<-3. and b<.93 and ct<-6.:continue
  # Hypotheses for review use the teacher's word length only as a weak duration prior.
  lengths=[len(z)]
  if len(z)>1:lengths.append(len(z)-1)
  if len(z)>2:lengths.extend([len(z)-2,2])
  lengths+=[len(z)+1,1]
  loc={}
  for p,u,t in near:loc[(u,t)]=p
  for jj,xx in enumerate((tm,tg,tb,tc)):
   if jj==1 and g<0 or jj==2 and b<.85 or jj==3 and ct<-5:continue
   for u,t in s.site(xx,sorted(set(lengths))):loc.setdefault((u,t),0.)
  if not loc:continue
  slots=[]
  for (u,t),anchor in loc.items():
   original=s.flat[u:t]
   l,r=s.raw_span(u,t)
   if s.raw[l:r].find('[')>=0 or len(s.raw[l:r])>len(original)+1 or r<=l:continue
   if s.raw[:l].endswith(w) or s.raw[r:].startswith(w):continue
   crossing=len(z)==1 and t-u>1
   if crossing or t-u>len(z)+1:continue
   when=s.center(u,t);center=int(clamp(round(when),0,s.t-1))
   left,right=s.span(u,t)
   old=s.raw[l:r]
   g1=float(g0[center]);a1=float(a0[center]);b1=float(b0[center]) if spell else 0.
   here=g1+3*(a1-1.)
   same=alphabet.match(original,z) if spell else 0.
   prox=max(anchor,same)
   ctc=ct if abs(s.pos[t-1]-tc)<=4 else min(-8.,ct)
   contrast=critical(original)!=critical(z)
   # Candidate creation is deliberately permissive. Acceptance is a separate decision after re-scoring.
   voice=clamp((here+4)*.48,-1,4.4)
   letters=clamp((b1-.62)*5,-1,4.) if spell else 0.
   cp=clamp((ctc+6.)*.28,0,1.8)
   align=min(abs(tm-when),abs(tg-when),abs(tb-when))
   bonus=4.8*prox+.8*bool(anchor)+voice+letters+cp-.22*align-.72*abs(len(z)-len(original))
   if contrast:bonus-=1.15
   if abs(when-tg)>6 and abs(when-tm)>6 and not anchor and ctc<-5:continue
   if bonus<.8 and not anchor:continue
   slots.append(dict(**evidence,old=old,u=l,v=r,left=left,right=right,loc=when,here=here,g1=g1,a1=a1,b1=b1,c1=ctc,sim=same,prox=prox,anchor=anchor,unsafe=contrast,proposal=bonus))
  if not slots:continue
  slots.sort(key=lambda q:-q['proposal'])
  # Preserve plausible pronunciation competitors even if the acoustic model barely responds.
  if near and slots[0]['anchor']>0 and slots[0]['old']!=w:
   slots[0]['proposal']+=.5
  for rank,alt in enumerate(slots[:3]):
   alt['proposal']-=rank*.75
   offers.append(alt)
  alltops.append(slots[0])
 offers.sort(key=lambda q:(-q['proposal'],q['u'],q['word']))
 shortlist=offers[:max_edits]
 # Keep another phonetic spelling even when the unknown first character cannot
 # compete through the character head. At most two additional complete alternatives.
 for z in offers[max_edits:]:
  if len(shortlist)>=max_edits+2:break
  if z['anchor']>=.51 and z['old'][0]!=z['word'][0] and not any(q['word']==z['word'] and q['u']==z['u'] for q in shortlist):
   shortlist.append(z)
 return shortlist,kept,alltops
def build(s,offers):
 return [s]+[s[:v['u']]+v['word']+s[v['v']:] for v in offers]
def span_delta(left,right,t1,t2):
 n=min(len(t1),len(t2));i=0;k=0
 while i<n and t1[i]==t2[i]:i+=1
 while k<n-i and t1[len(t1)-1-k]==t2[len(t2)-1-k]:k+=1
 a=np.array(left);b=np.array(right)
 x=a[i:len(a)-k,0];y=b[i:len(b)-k,0]
 # local, suffix and first competing token used for checks.
 return [float(b[i:,0].sum()-a[i:,0].sum()),float(y.sum()-x.sum()),float(b[-k:,0].sum()-a[-k:,0].sum()) if k else 0.,float(b[i:,1].min(initial=0)),float(-x.sum()),len(t2)-len(t1),float(y[0] if len(y) else 0.)]
def unpack(candidates,tails,prob,lm):
 for i,z in enumerate(candidates,1):
  a=span_delta(prob[0],prob[i],tails[0],tails[i]);b=span_delta(lm[0],lm[i],tails[0],tails[i])
  edge=z['right']
  z.update(ll=a[0],body=a[1],suffix_gain=a[2],gap=a[3],basecost=a[4],deltaLen=a[5],first=a[6],txt=b[0],tBody=b[1],tRight=b[2],tCost=b[4])
  assert z['right']==edge and z['left']<=edge
 return candidates
