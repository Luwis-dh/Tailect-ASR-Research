"""F1: E4 versus full-rank residual. Matched seed, starting tensors, stream, censor weights and schedule."""
from r3_cover import Full, SEED
from r3_dense import *
class Wide(Full):
 def make_data(self,args):
  data,summary=super().make_data(args)
  path=P("runs/R03_E4/config.json")
  cfg=a.read_obj(path)
  assert summary==cfg["data"]
  for k,v in cfg["args"].items():
   if k!="out":assert vars(args)[k]==v,k
  assert args.out=="runs/R03_F1"
  summary.update(wide_sha=a.sha(__file__),dense_driver=a.sha("r3_dense.py"),comparison=a.sha(path),format=FORMAT,scale=SCALE,targets=16)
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
  if (P('runs/R03_E4/checkpoints/step-00000000/adapter.safetensors')).exists():
   from safetensors.torch import load_file
   path=P('runs/R03_E4/checkpoints/step-00000000/adapter.safetensors')
   assert a.sha(path)==a.read_obj(path.parent/'checksums.json')[path.name]
   initial=load_file(str(path),device='cpu')
   assert set(initial)==set(old)
   for k in initial:assert torch.equal(initial[k],old[k].detach().cpu()),k
   print('[INIT] E4 initial values verified, 16 zero B maps replaced by zero dense deltas')
  else:raise RuntimeError('missing E4 step 0')
  print('[DENSE]',len(new),sum(t.numel() for t in new.values()),SCALE,flush=True)
  return new
 def checkpoint(self,out,sig,meta,params,opt,sched,progress):
  return self.orig_checkpoint(out,sig,{**meta,'format':FORMAT,'arm':self.arm,'parent':self.name,'dense_multiplier':str(SCALE)},params,opt,sched,progress)

if __name__=="__main__":
 assert __debug__
 if "--selftest" in sys.argv:selftest()
 else:raise SystemExit(Wide("ce","R02_C1",SEED).run())
