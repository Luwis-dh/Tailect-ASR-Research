"""One-letter neighborhood pressure vs an equal-steps further-training control.
No competitor spelling or query bank membership is passed to the detector."""
from court8 import *
class Similar:
 choices=['Closer','Regular','BlendEdge','MixEdge','GuardEdge']
 def __init__(self,index,names):
  self.index=index;self.project=Project();self.methods=names
  assert set(names)<=set(self.choices)
  self.a=Local('edgeGrid');self.b=Local('keepGrid');self.c=Local('unitjoined')
 @torch.inference_mode()
 def install(self,x,unit,install=True):
  if install:self.index.install(x,None)
  for n in (self.a,self.b,self.c):n.install(x,unit.cuda())
 @torch.inference_mode()
 def listen(self,h,unit,d=None):
  m=torch.ones(1,len(h),device=h.device,dtype=torch.bool)
  if d is None:d=self.index.listen(h)
  a,b,c=[op.batch(h[None],unit[None],m)[0] for op in (self.a,self.b,self.c)]
  # Comparable raw units within this family. A low local score reduces this moment only.
  v={'Closer':a,'Regular':b,'BlendEdge':.5*c+.5*a,'MixEdge':.45*a+.25*c+.20*d['gridB']+.10*b+.72*(d['an']-1.),
      'GuardEdge':c+.58*(a-c).clamp(-2.5,.35)}
  out=[]
  for name in self.methods:
   s,t=v[name].max(0);out.append(torch.stack([s,s,t.float()]))
  return torch.stack(out)
class EdgeEval(Acoustic):
 def __init__(self,names):
  self.index=Index(grids=['gridA','gridB'])
  self.desk=Similar(self.index,names);self.methods=names
 @torch.inference_mode()
 def configure(self,p):
  b=full(p)
  if 'blind' in b:self.ids=b['record_ids'];entries=b['blind']
  else:self.ids,entries,_=readbank(b['config'],self.index.encoder.fmt)
  x=torch.stack([decode(e,self.index.encoder.fmt) for e in entries]).cuda()
  unit=readaux(p,self.desk.project,entries)
  self.desk.install(x,unit)
  assert self.index.table is None and self.index.text is None
 def one(self,x):return self.desk.listen(*self.desk.project.frames(self.index.encoder,x))
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.40)
 os.umask(0o077);folder=R/'training/devEdge'
 e=EdgeEval(Similar.choices)
 for p in ['cold','proxy']:
  run(e,p,folder)
  for k in e.methods:
   for mode in ['swap','salt']:shuffled(folder/p/(k+'.npz'),folder/p/(k+'_'+mode+'.npz'),mode)
 devcurves(e.methods,folder,['cold','proxy'])
