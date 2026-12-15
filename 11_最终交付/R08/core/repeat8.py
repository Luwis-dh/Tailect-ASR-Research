"""One original demonstration, deliberately varied framing, timing and pitch.
An intervention on the same example, not extra independent recordings. No speech synthesis.
"""
from sonar8 import Sonar,Acoustic,Index,readbank,full,decode,D,R,B,sha,torch,run,shuffled,devcurves,sys,np
from ear8 import Encoder,nets,engine,resample
from auxrefs8 import paths
from banks8 import group
import os,math
ROLES=['native','pads','again','faster','slower']
def paired(x,mode):
 # Keep a precise record of which samples belong to the original token.
 a,b=nets.wordrange(x)
 if mode=='native':return x,a,b
 if mode=='pads':
  pre=3953
  return np.pad(x,(pre,6047)),a+pre,b+pre
 if mode=='again':
  z=x[a:b];gap=np.zeros(2360,np.float32)
  pre=len(z)+len(gap)
  return np.concatenate([z,gap,x,gap,z]),a+pre,b+pre
 if mode in ('faster','slower'):
  factor=1.07 if mode=='slower' else .93
  n=round(len(x)*factor)
  v=np.interp(np.arange(n)/factor,np.arange(len(x)),x).astype('float32')
  return v,round(a*factor),round(b*factor)
 raise ValueError('intervention')
@torch.inference_mode()
def altered(e,x,mode):
 y,a,b=paired(x,mode)
 h=e.frame(y)
 l=min(len(h)-1,int(a*13/16000));r=max(l+1,round(b*13/16000))
 return resample(h[l:r],16)
def prepare(p,e):
 target=B/('multi.'+group(p)+'.pt')
 signature=dict(origin=sha(B/(group(p)+'.json')),format=e.fmt,source=sha(__file__))
 if target.exists():
  z=torch.load(target,map_location='cpu',weights_only=True);assert z['signature']==signature
  return z['values']
 assert p in ('factory','cold','proxy','meaning')
 b=full(p)
 if p=='factory':
  w,entries,_=readbank(b['config'],e.fmt);items=dict(zip(w,entries,strict=True))
 else:items=dict(zip(b['record_ids'],b['config']['entries'],strict=True))
 values={}
 for i,(k,path) in enumerate(paths(p)):
  x=engine.read_audio(path);entry=items[k]
  t=torch.stack([altered(e,x,m) for m in ROLES]).cpu().half()
  assert torch.equal(t[0].float(),decode(entry,e.fmt))
  values[entry['digest8']]=t
 assert len(values)==len(items)
 v=target.with_suffix('.tmp')
 torch.save(dict(signature=signature,values=values),v);v.replace(target)
 print('[VIEWS]',p,len(values),sha(target))
 return values
class Repeat(Acoustic):
 def __init__(self,names):
  self.index=Index(grids=['gridA','gridB'])
  self.sonar=Sonar(self.index,names)
  assert self.sonar.project is None
  self.combos=['mean','stable','frame','rate','high']
  self.methods=[k+'_'+mode for k in names for mode in ROLES+self.combos]
 @torch.inference_mode()
 def configure(self,p):
  b=full(p);e=self.index.encoder
  self.ids,entries,_=readbank(b['config'],e.fmt)
  table=prepare('factory',e) if b['config']['factory'] else {}
  table.update(prepare(p,e))
  x=torch.stack([table[v['digest8']] for v in entries],1)
  self.sonar.install(x.flatten(0,1))
  assert self.index.text is None and self.index.table is None
 @torch.inference_mode()
 def one(self,x):
  h=self.index.encoder.frame(x)
  _,raw,t,values=self.sonar.listen(h)
  n=len(ROLES);m=len(self.ids)
  t=t.reshape(n,m);raw=raw.reshape(n,m)
  loc=np.abs(t[:,None,:]-t[None,:,:])
  out=[]
  def emit(r,s,u):out.append(np.stack([r,s,u.astype('float32')]))
  for k,v in values.items():
   z=v.reshape(n,m)
   for j in range(n):emit(raw[j],z[j],t[j])
   for mode in self.combos:
    if mode=='mean':w=np.full((n,m),1./n)
    elif mode=='frame':w=np.array([.5,.25,.25,0.,0.])[:,None]
    elif mode=='rate':w=np.array([.5,0.,0.,.25,.25])[:,None]
    elif mode=='high':w=np.exp(z-z.max(0))
    else:
     # A high score cannot borrow support from a peak in an unrelated part of the utterance.
     energy=z[:,None,:]-.28*np.maximum(0,loc-2)
     winner=energy.mean(0).argmax(0)
     w=(loc[winner,np.arange(n)[:,None],np.arange(m)[None,:]]<=4).astype('float32')
    w=w/w.sum(0)
    wh=(w*(z-z.min(0)+.35)).argmax(0);chosen=t[wh,np.arange(m)]
    areas=(z*w).sum(0)
    if mode=='stable':areas-=np.maximum(0,np.abs(t-chosen)-3.).clip(0,7).mean(0)*.1
    emit((w*raw).sum(0),areas,chosen)
  return torch.as_tensor(np.stack(out),dtype=torch.float32)
if __name__=='__main__':
 os.umask(0o077);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.43)
 tag=sys.argv[1];names=sys.argv[2:];assert all(s.isalnum() for s in [tag]+names)
 e=Repeat(names);folder=R/'training'/tag
 for p in ['cold','proxy']:
  run(e,p,folder)
  for k in e.methods:
   for mode in ['swap','salt']:shuffled(folder/p/(k+'.npz'),folder/p/(k+'_'+mode+'.npz'),mode)
 devcurves(e.methods,folder,['cold','proxy'])

