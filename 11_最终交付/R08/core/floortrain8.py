"""Equal schedule to unitjoined. Isolate treatment of the *support* batches.
The measurements on open sets are run one by one, unchanged, for both arms.
"""
from unittrain8 import *
import floorrefs8 as cache
import json
def patch(ds):
 spec=cache.mark();path=R/'logs/floorrefs8.json'
 m=json.loads(path.read_text());assert m['mark']==spec
 mid=[]
 for j,checksum in zip(range(0,cache.COUNT,cache.STRIDE),m['sha256'],strict=True):
  fn=cache.file(j);assert checksum==digest(fn)
  z=load(fn,mmap=True);assert z['seq']==j and z['spec']==spec
  h=z['h'];x=z['u']
  assert h.shape==(len(x),16,384) and x.shape[1:]==(16,640)
  a,b=ds.auxrefs[j:j+len(x)],ds.refs[j:j+len(x)]
  mid.append(np.stack([cache.cosine(a.cpu(),h),cache.cosine(b.cpu(),x)],axis=1))
  a.copy_(h);b.copy_(x)
 q=np.concatenate(mid)
 assert q.shape==(94331,2)
 checks={}
 for k,v in [('crop',q[:90000]),('whole',q[90000:])]:
  checks[k]=[cache.describe(x) for x in v.T]
  print('[DISTRIBUTION]',k,[round(c['mean'],6) for c in checks[k]])
 return dict(sha256=digest(path),compare=checks)
def train():
 os.umask(0o077);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
 torch.cuda.set_per_process_memory_fraction(.432)
 name='exactGrid';ref=load(D/'unitjoined.pt')
 spec=ref['spec'];assert ref['step']==spec['steps']==4000 and spec['batch']==144 and spec['seed']==8079
 assert spec['code']==digest(R/'core/unittrain8.py') and spec['mode']=='joined'
 assert spec['base']==digest(D/'hearB.pt') and spec['pca']==digest(PCA)
 assert spec['grid']==[digest(G/(s+'.py')) for s in ['gridtrain8','gridnet8','dialoggrid8']]
 tic=time.monotonic();torch.manual_seed(spec['seed'])
 ds=Corpus(spec['mode'])
 before=torch.get_rng_state()
 audit=patch(ds)
 assert torch.equal(before,torch.get_rng_state())
 spec=dict(spec,cache=audit,variant=digest(Path(__file__)))
 net=Grid(dim=spec['layer']).cuda()
 params=list(net.parameters());opt=torch.optim.AdamW(params,lr=.001,fused=True,weight_decay=.05)
 f=D/(name+'.resume');start=0
 if f.is_file():
  z=load(f);assert z['spec']==spec;net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);start=z['step'];del z
 print('[BEGIN]',name,start,sum(p.numel() for p in params),torch.cuda.memory_allocated()//1048576)
 acc=[]
 for j in range(start,spec['steps']):
  s=spec['seed']*1131357+j;torch.manual_seed(s)
  batch=ds.batch(s,spec['batch'],True)
  with torch.autocast('cuda',dtype=torch.bfloat16):loss,stats=episode(net,batch)
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=.00125*min(1.,(j+1)/110)*(.06+.94*.5*(1+math.cos(math.pi*j/spec['steps'])))
  torch.nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True);opt.step()
  acc.append(torch.stack(stats))
  if j==0 or (j+1)%200==0 or j+1==spec['steps']:
   vals=[round(v,4) for v in torch.stack(acc).mean(0).tolist()];acc=[]
   print('[UNIT]',j+1,vals,round(time.monotonic()-tic,2),'s',torch.cuda.max_memory_allocated()//1048576)
  if (j+1)%500==0 or j+1 in [100,spec['steps']//2,spec['steps']]:
   u=dict(net=net.state_dict(),spec=spec,step=j+1)
   save(dict(**u,opt=opt.state_dict()),f)
   if j+1 in [500,spec['steps']//2,spec['steps']]:save(u,D/f'{name}-{j+1}.pt')
   if j+1==spec['steps']:save(u,D/(name+'.pt'))
 print('[END]',name,spec['steps'],round(time.monotonic()-tic,2))
if __name__=='__main__':train()

