"""Task arithmetic at load time. No external labels or test data. No extra pass."""
import hashlib,json,sys,time,os
from pathlib import Path
from collections import Counter
from trace6 import APP,D,V,F,tensors,torch
sys.path.insert(0,str(APP))
import engine
def weight(k,name):
 if name=='mid50':return .5
 if name=='sandwich':
  if k.startswith('thinker.audio_tower.layers.'):
   i=int(k.split('.')[3])
   return [.25,.40,.55,.70][min(3,max(0,(i-12)//2))]
  if k.startswith('thinker.audio_tower.'):
   return .75 if '.proj' in k or '.ln_post' in k else .25
  if k.startswith('thinker.model.layers.'):
   i=int(k.split('.')[3]);return .75-.5*min(1,max(0,(i-8)/12))
  return .25
 raise ValueError(name)
@torch.no_grad()
def fuse(model,name):
 # Do not assume a previously merged copy is still V51. Always read both directly.
 f=tensors(F);v=tensors(V)
 if set(f)-set(v)!={'thinker.lm_head.weight'} or set(v)-set(f):raise RuntimeError('unexpected source weights')
 pars=dict(model.named_parameters())
 if pars.keys()!=v.keys():raise ValueError((set(pars)-set(v),set(v)-set(pars)))
 if model.thinker.lm_head.weight.data_ptr()!=model.thinker.model.embed_tokens.weight.data_ptr():raise RuntimeError('unexpected untied head')
 counts=Counter()
 for k,p in pars.items():
  alpha=weight(k,name)
  a=v[k].get_tensor(k);b=f[k].get_tensor(k)
  assert p.dtype==a.dtype==b.dtype==torch.bfloat16 and p.shape==a.shape==b.shape
  counts[alpha]+=p.numel()
  for z,x,y in zip(*(t.view(-1).split(2**22) for t in [p,a,b])):
   # Compute in float32, round once. Avoid storing both model copies on GPU.
   z.copy_(torch.lerp(x.to(z.device,dtype=torch.float32),y.to(z.device,dtype=torch.float32),alpha))
 torch.cuda.synchronize();torch.cuda.empty_cache()
 return counts
def build(name):
 r=engine.Engine(V);r.cfg['pauses']=False
 fuse(r.w.model,name)
 return r
def run(part,names):
 import soundfile as sf
 from concurrent.futures import ThreadPoolExecutor
 torch.set_num_threads(2)
 torch.cuda.set_per_process_memory_fraction(.40)
 os.umask(0o077)
 pool=ThreadPoolExecutor(4)
 inp=D.parent/'panel'/(part+'.inputs.jsonl')
 records=list(map(json.loads,inp.open()))
 order=sorted(records,key=lambda x:sf.info(x['audio']).frames)
 print('[START]',part,len(records),names)
 init=time.monotonic()
 r=engine.Engine(V);r.cfg['pauses']=False
 loaded=time.monotonic()-init
 for name in names:
  start=time.monotonic()
  factors=fuse(r.w.model,name)
  fused=time.monotonic()-start
  print('[MODEL]',name,loaded,fused,dict(factors))
  prefix=part+'.'+name
  cache=D/(prefix+'.rows')
  cache.mkdir(exist_ok=True)
  elapsed=0.;statuses=Counter()
  torch.cuda.reset_peak_memory_stats()
  for j in range(0,len(order),16):
   q=order[j:j+16]
   def dest(item):return cache/(item['id']+'.json')
   if all(dest(z).exists() for z in q):continue
   xs=list(pool.map(engine.read_audio,[z['audio'] for z in q]))
   t=time.monotonic();out=r.recognize(xs);torch.cuda.synchronize();elapsed+=time.monotonic()-t
   for z,h in zip(q,out,strict=True):
    p=dest(z);tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(dict(id=z['id'],text=h['hyp'],status=h['status'],tokens=h['tokens']),ensure_ascii=False))
    os.replace(tmp,p)
   if j%128==0:print('[PROGRESS]',j,round(elapsed,2),torch.cuda.max_memory_allocated()//2**20)
  rows=[json.load(dest(z).open()) for z in records]
  statuses.update(z['status'] for z in rows)
  fn=D/(prefix+'.jsonl')
  fn.write_text(''.join(json.dumps(z,ensure_ascii=False)+'\n' for z in rows))
  metric=dict(name=name,part=part,loaded=loaded,fused=fused,counts=statuses,elapsed=elapsed,n=len(rows),peak=torch.cuda.max_memory_allocated()//2**20,sha256=hashlib.sha256(fn.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest())
  (D/(prefix+'.metrics.json')).write_text(json.dumps(metric,indent=2))
  print('[DONE]',metric)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
