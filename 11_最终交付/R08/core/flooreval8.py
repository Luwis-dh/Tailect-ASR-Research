"""Time-local comparison with the enrollment-boundary correction in training only."""
from edgetest8 import *
class Reference:
 choices=['Exact','BothFrames','PairExact','PairedFrames']
 def __init__(self,index,names):
  self.index=index;self.project=Project();self.methods=names
  assert set(names)<=set(self.choices)
  self.local=[Local(k) for k in ['unitjoined','unitearly','exactGrid']]
 @torch.inference_mode()
 def install(self,x,unit,install=True):
  if install:self.index.install(x,None)
  for n in self.local:n.install(x,unit.cuda())
 @torch.inference_mode()
 def listen(self,h,unit,d=None):
  m=torch.ones(1,len(h),device=h.device,dtype=torch.bool)
  a,b,c=[op.batch(h[None],unit[None],m)[0] for op in self.local]
  v={'Exact':c,'BothFrames':.5*(a+c),'PairExact':.7*c+.3*b,'PairedFrames':.35*(a+c)+.3*b}
  out=[]
  for name in self.methods:
   s,t=v[name].max(0)
   out.append(torch.stack([s,s,t.float()]))
  return torch.stack(out)
class FrameEval(EdgeEval):
 def __init__(self,names):
  self.index=Index(grids=['gridA','gridB'])
  self.desk=Reference(self.index,names);self.methods=names
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.40)
 os.umask(0o077);folder=R/'training/devExact'
 e=FrameEval(Reference.choices)
 for p in ['cold','proxy']:
  run(e,p,folder)
  for k in e.methods:
   for mode in ['swap','salt']:shuffled(folder/p/(k+'.npz'),folder/p/(k+'_'+mode+'.npz'),mode)
 devcurves(e.methods,folder,['cold','proxy'])

