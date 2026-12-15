"""Fixed, word-agnostic retrieval and artificial name assignment for falsification tests.
Same sampler as pack8 and tryMem8. No training or evaluation manifests imported.
"""
import torch,random
def cues(d,m,k=6,mode='normal'):
 # Time-local selector. No reference transcripts enter the retrieval path.
 r0,r1,w,s=[d[n] for n in ['gridA','gridB','a','b']]
 if mode=='audio':s=s*0+.24
 elif mode=='script':r0=r0*0-1.;r1=r1*0-1.;w=w*0+.26
 grid=.42*r0+.58*r1
 # Give the sound a separate chance to enter the six-element memory.
 audio=grid+8*(w-.3)
 both=.64*grid+6*(w-.3)+14*(s-.3)
 letters=18*(s-.34)
 total=torch.maximum(audio,torch.maximum(both,letters-1.4)).masked_fill(~m[:,:,None],-90.)
 rank,center=total.max(1)
 val,chosen=rank.topk(min(k,rank.size(1)),dim=1)
 pos=center.gather(1,chosen)
 bi=torch.arange(len(pos),device=pos.device)[:,None]
 m0=pos.clamp(0,r0.size(1)-1)
 vals=[]
 for i,r in enumerate([r0,r1,w,s]):
  scale=1/4. if i<2 else 4.
  offset=0 if i<2 else .32
  part=(r-offset)*scale
  peak,at=part.masked_fill(~m[:,:,None],-90.).max(1)
  vals.extend([part[bi,m0,chosen],peak.gather(1,chosen),((at.gather(1,chosen)-pos).abs()/8.).clamp(0.,2.)])
 vf=torch.stack(vals+[val/5.,(val-val[:,:1])/5.,pos/m.sum(1,keepdim=True).clamp_min(1),
                  (m.sum(1,keepdim=True)/100.).expand_as(val)],dim=2)
 return chosen,pos,vf.clamp(-4.,4.)
def rename(words):
 options=[a+b for a in '蓝紫粉白灰红橙青金银淡翠碧暖冷晴暗雪丰' for b in '松狐海鲸猫帆林沙竹风鸟湖云山铃石舟杏梅笋']
 rng=random.Random(802201);rng.shuffle(options)
 options=[w for w in options if w not in words];assert len(options)>=len(words)
 return dict(zip(sorted(words),options))
def retag(z,nm):
 s=z['ref']
 out=[];i=0
 while i<len(s):
  elig=[v for v in nm if s.startswith(v,i)]
  if not elig:out.append(s[i]);i+=1
  else:
   w=max(elig,key=len);out.append(nm[w]);i+=len(w)
 return dict(z,ref=''.join(out))

