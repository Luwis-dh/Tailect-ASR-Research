"""F0: compare full-rank residual vs E0 rank-16 residual on the last eight audio FFNs.
Keep initialization and every unchanged adapter equal through the same construction path.
FP32 master deltas, effective dense learning rate 0.1x after Adam normalization."""
import os,sys,hashlib,math,torch
from pathlib import Path as P
import torch.nn as nn
import torch.nn.functional as F
import r3_train as e
a=e.a
SCALE=.1
FORMAT='R03-fc-dense-v1'
class Residual(nn.Module):
 def __init__(self,layer):
  super().__init__()
  assert isinstance(layer,a.LowRank) and not layer.B.detach().count_nonzero().item()
  self.base=layer.base
  assert not self.base.weight.requires_grad
  self.delta=nn.Parameter(torch.zeros_like(self.base.weight,dtype=torch.float32))
 def forward(self,x):
  return self.base(x)+F.linear(x,(self.delta*SCALE).to(x.dtype))
class Dense(e.Study):
 def make_data(self,args):
  assert self.name=='R02_C1' and self.arm=='ce' and args.steps==1280
  data,summary=super().make_data(args)
  peer=a.read_obj(P('runs/R03_E0/config.json'))
  for k in ['parent','pointer','manifest','schedule','schedule_code','counts','units','unique','occurrences','scores','driver']:
   assert summary[k]==peer['data'][k],k
  for k in ['lr','seed','batch','accum','steps','eval_every','save_every','weight_decay','warmup']:
   assert vars(args)[k]==peer['args'][k],k
  summary.update(extension=a.sha(__file__),comparison=a.sha(P('runs/R03_E0/config.json')),format=FORMAT,scale=SCALE,targets=16)
  return data,summary
 def attach(self,w,rank,layers):
  old=super().attach(w,rank,layers)
  m=w.model.thinker
  for layer in m.audio_tower.layers[-8:]:
   for k in ('fc1','fc2'):setattr(layer,k,Residual(getattr(layer,k)))
  new={k:v for k,v in w.model.named_parameters() if v.requires_grad}
  common={k for k in old if not any('.'+n+'.' in k for n in ('fc1','fc2'))}
  delta={k for k in new if k.endswith('.delta')}
  assert len(common)==304 and len(delta)==16 and set(new)==common|delta
  assert sum(new[k].numel() for k in delta)==67108864
  assert all(old[k] is new[k] for k in common)
  if (P('runs/R03_E0/checkpoints/step-00000000/adapter.safetensors')).exists():
   from safetensors.torch import load_file
   path=P('runs/R03_E0/checkpoints/step-00000000/adapter.safetensors')
   assert a.sha(path)==a.read_obj(path.parent/'checksums.json')[path.name]
   initial=load_file(str(path),device='cpu')
   assert set(initial)==set(old)
   for k in initial:assert torch.equal(initial[k],old[k].detach().cpu()),k
   print('[INIT] E0 initial values verified, 16 zero B maps replaced by zero dense deltas')
  else:raise RuntimeError('missing E0 step 0')
  print('[DENSE]',len(new),sum(t.numel() for t in new.values()),SCALE,flush=True)
  return new
 def checkpoint(self,out,sig,meta,params,opt,sched,progress):
  return self.orig_checkpoint(out,sig,{**meta,'format':FORMAT,'arm':self.arm,'parent':self.name,'dense_multiplier':str(SCALE)},params,opt,sched,progress)
def selftest():
 from copy import deepcopy
 torch.manual_seed(1)
 b=nn.Linear(12,13).requires_grad_(False)
 layer=a.LowRank(b,4)
 x=torch.randn(7,12)
 d=Residual(layer)
 assert torch.equal(d(x),layer(x))
 opt=torch.optim.AdamW([d.delta],lr=6.5e-5)
 d(x).square().sum().backward()
 assert d.delta.grad is not None and b.weight.grad is None
 opt.step()
 merged=deepcopy(b);merged.weight.copy_(b.weight+d.delta.detach()*SCALE)
 assert torch.allclose(d(x),merged(x),atol=5e-7)
 assert torch.linalg.matrix_rank(d.delta)>4
 print('[PASS] zero, gradient, rank, merge')
if __name__=='__main__':
 assert __debug__
 if '--selftest' in sys.argv:selftest()
 else:raise SystemExit(Dense('ce','R02_C1',3505).run())
