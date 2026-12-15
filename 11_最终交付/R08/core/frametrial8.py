"""Test if changing only the start/end treatment of enrollment affects open-vocabulary search.
Previously opened development material only. No new challenge or original test path.
"""
from sonar8 import Index,Sonar,Acoustic,torch,np,R,D,B,readbank,run,full,shuffled,devcurves,sha,decode
from ear8 import engine,nets,resample
from audgrid8 import Project
from auxrefs8 import paths,readaux
from fixedvoice8 import pad,center
import sys,json,time,os
ROLES=['Original','Bare','Short','Medium','Long']
MODES=[None,0,640,1920,4160]
class Check(Acoustic):
 def __init__(self):
  self.index=Index(grids=['gridA','gridB'])
  self.steth=Sonar(self.index,['soundTide','soundRange'])
  self.half=Sonar(self.index,['soundTrace'])
  self.methods=[a+b for a in ['Tide','Range','Trace'] for b in ROLES+['Mean','Median','Follow']]
  self.proj=self.steth.project
 @torch.inference_mode()
 def prepare(self,label):
  f=B/('frame.'+label+'.pt')
  spec=[sha(B/(label+'.json')),self.proj.digest,sha(R/'core/fixedvoice8.py'),sha(__file__)]
  if f.exists():
   z=torch.load(f,map_location='cpu',weights_only=True);assert z['spec']==spec;return z['ref']
  assert label in ('factory','proxy','cold')
  old=full(label)
  if label=='factory':
   w,entries,_=readbank(old['config'],self.index.encoder.fmt)
   originals=dict(zip(w,entries,strict=True))
  else:originals=dict(zip(old['record_ids'],old['config']['entries'],strict=True))
  ref={}
  for key,path in paths(label):
   x=engine.read_audio(path);e=originals[key]
   for a,b in [(59,527),(3953,6047),(16000,18883)]:assert np.array_equal(pad(x)[0],pad(np.pad(x,(a,b)))[0])
   q=[];p=[]
   for j,zero in enumerate(MODES):
    if zero is None:y=x;left,right=nets.wordrange(x)
    else:y,left,right=pad(x,zero,zero if zero==0 else zero+320)
    h,u=self.proj.frames(self.index.encoder,y)
    l=min(len(h)-1,int(left*13/16000));r=max(l+1,round(right*13/16000))
    q.append(resample(h[l:r],16).cpu().half());p.append(resample(u[l:r],16).cpu())
   assert torch.equal(q[0].float(),decode(e,self.index.encoder.fmt))
   ref[e['digest8']]=[torch.stack(q),torch.stack(p)]
  assert len(ref)==len(originals)
  tmp=f.with_suffix('.partial')
  torch.save(dict(spec=spec,ref=ref),tmp);tmp.replace(f)
  print('[CHECKED]',label,len(ref),'invariance',len(ref)*3,sha(f))
  return ref
 @torch.inference_mode()
 def configure(self,p):
  assert p in ('proxy','cold')
  config=full(p)['config']
  ref=self.prepare('factory') if config['factory'] else {}
  ref.update(self.prepare(p))
  self.ids,entries,x=readbank(config,self.index.encoder.fmt)
  rows=[ref[e['digest8']] for e in entries]
  h,v=[torch.stack(t,dim=1) for t in zip(*rows)]
  assert torch.equal(v[0],readaux(p,self.proj,entries)) and torch.equal(h[0].float(),x.cpu())
  a=h.flatten(0,1).float().cuda();self.steth.install(a,v.flatten(0,1).cuda())
  self.half.install(a,install=False)
  assert self.index.table is None and self.index.text is None
 @torch.inference_mode()
 def one(self,x):
  h,u=self.proj.frames(self.index.encoder,x)
  d=self.index.listen(h)
  group=[]
  _,raw,t,scores=self.steth.listen(h,unit=u,d=d)
  for k in ['soundTide','soundRange']:group.append((raw,scores[k],t))
  _,raw,t,scores=self.half.listen(h,d=d);group.append((raw,scores['soundTrace'],t))
  out=[]
  for group0 in group:
   im=[v.reshape(len(ROLES),len(self.ids)) for v in group0]
   for j in range(len(ROLES)):out.append(np.stack([v[j] for v in im]))
   r,s,t=[v[1:] for v in im]
   for key in ['mean','median','follow']:
    if key=='median':v=np.median(s,0);base=np.median(r,0);times=t[np.abs(s-v).argmin(0),np.arange(len(self.ids))]
    else:
     if key=='follow':
      dist=abs(t[None]-t[:,None])
      best=(s[:,None]-np.minimum(1.7,.28*np.maximum(0.,dist-2))).mean(0).argmax(0)
      times=t[best,np.arange(len(self.ids))]
      penalty=np.minimum(1.7,.28*np.maximum(0.,abs(t-times[None])-2))
      v=(s-penalty).mean(0)
     else:v=s.mean(0);times=t[s.argmax(0),np.arange(len(self.ids))]
     base=r.mean(0)
    out.append(np.stack([base,v,times]))
  return torch.as_tensor(np.stack(out),dtype=torch.float32)
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.43)
 os.umask(0o077)
 e=Check();folder=R/'training/devFrame'
 for p in ['cold','proxy']:run(e,p,folder)
 # Read only authentic-score development arrays. Shuffle controls are re-computed per variant.
 for p in ['cold','proxy']:
  for s in e.methods:
   for mode in ('swap','salt'):shuffled(folder/p/(s+'.npz'),folder/p/(s+'_'+mode+'.npz'),mode)
 devcurves(e.methods,folder,['cold','proxy'])

