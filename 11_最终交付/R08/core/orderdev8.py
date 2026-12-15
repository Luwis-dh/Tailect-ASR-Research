"""Compare the alignment branch with the original matcher on matching episodes.
Separate interventions in the new paths from reversal of all *encoded* support features.
There is no speech synthesis, answer-constrained location or scoring across utterances.
"""
from court8 import Project,Local,D,sha,torch,R,Index,Acoustic,readbank,full,decode,readaux,shuffled,devcurves,run,sys,os
from order8 import Order
class Alignment(Local):
 def __init__(self):
  self.mode='joined';self.name='orderGrid'
  state=torch.load(D/'orderGrid.pt',weights_only=True,map_location='cpu')
  s=state['spec']
  assert state['step']==s['steps']==4000 and s['layer']==1024 and s['mode']==self.mode
  assert s['pca']==sha(D/'acoustics8.pt') and s['base']==sha(D/'hearB.pt') and s['order']==sha(R/'core/order8.py')
  self.net=Order(s['layer']);self.net.load_state_dict(state['net']);self.net.cuda().eval().requires_grad_(False)
class Synchronized:
 choices=['Ordered','Twist','Reverse','Rewind','OldOrder','OldRewind','Aligned','Sync']
 def __init__(self,index,names):
  assert set(names)<=set(self.choices)
  self.index=index;self.project=Project();self.methods=names
  self.l=Alignment()
  self.old=Local('unitjoined')
 @torch.inference_mode()
 def install(self,x,unit,install=True):
  if install:self.index.install(x,None)
  self.both=bool(set(self.methods)&{'Rewind','OldRewind'})
  if self.both:
   x=torch.cat([x,x.flip(1)]);unit=torch.cat([unit,unit.flip(1)])
  for n in (self.l,self.old):n.install(x,unit.cuda())
 @torch.inference_mode()
 def listen(self,h,unit,d=None):
  mask=torch.ones(1,len(h),device=h.device,dtype=torch.bool)
  arr={}
  def apply(op,mode='normal'):
   if op is self.l:op.net.control=mode
   return op.batch(h[None],unit[None],mask)[0]
  y=apply(self.l);z=apply(self.old)
  if self.both:
   y,arr['Rewind']=y.chunk(2,1)
   z,arr['OldRewind']=z.chunk(2,1)
  arr.update(Ordered=y,OldOrder=z,Aligned=.5*(y+z))
  for k,control in [('Twist','scramble'),('Reverse','reverse')]:
   if k in self.methods:arr[k]=apply(self.l,control)[:,:y.size(1)]
  self.l.net.control='normal'
  if 'Sync' in self.methods:
   if d is None:d=self.index.listen(h)
   arr['Sync']=.38*y+.38*z+.24*d['gridB']+1.1*(d['an']-1.)
  out=[]
  for name in self.methods:
   s,t=arr[name].max(0);out.append(torch.stack([s,s,t.float()]))
  return torch.stack(out)
class OrderEval(Acoustic):
 def __init__(self,names):
  self.index=Index(grids=['gridA','gridB'])
  self.order=Synchronized(self.index,names);self.methods=names
 @torch.inference_mode()
 def configure(self,p):
  b=full(p)
  if 'blind' in b:self.ids=b['record_ids'];entries=b['blind']
  else:self.ids,entries,_=readbank(b['config'],self.index.encoder.fmt)
  x=torch.stack([decode(e,self.index.encoder.fmt) for e in entries]).cuda()
  unit=readaux(p,self.order.project,entries)
  self.order.install(x,unit)
  assert self.index.table is None and self.index.text is None
 def one(self,x):return self.order.listen(*self.order.project.frames(self.index.encoder,x))
if __name__=='__main__':
 os.umask(0o077);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.40)
 assert sys.argv[1].isalnum();folder=R/'training'/sys.argv[1]
 e=OrderEval(sys.argv[2:] or Synchronized.choices)
 for p in ['cold','proxy']:
  run(e,p,folder)
  for k in e.methods:
   for mode in ['swap','salt']:shuffled(folder/p/(k+'.npz'),folder/p/(k+'_'+mode+'.npz'),mode)
 devcurves(e.methods,folder,['cold','proxy'])
