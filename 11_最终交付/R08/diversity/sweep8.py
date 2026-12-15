"""Score the four opened pools only. No ASR intervention or text feature enters the matcher."""
from cohort8 import *
from inspectmeta8 import material,resample,spanmask
from native8 import MASK
from proxy8 import targets
PARTS={'proxy':615,'cold':250,'dev':1213,'old':3196}
ARMS=('tiny','middle','fixed','reference')
PRIVATE=HERE/'private'
def weight(arm,j):
 assert arm in ARMS and j in CHECKS
 return G/f'gridB-{j}.pt' if arm=='reference' else HERE/f'{arm}-{j}.pt'
def validate(arm,j,proof):
 path=weight(arm,j)
 z=load(path)
 assert z['j']==j
 if arm=='reference':
  assert z['spec']==ORIGIN
 else:
  a=json.loads((HERE/f'{arm}.audit.json').read_text())
  assert z['spec']==a['spec']
  assert a['spec']['proofs']==proof and a['spec']['control']==ORIGIN
  assert a['spec']['arm']==arm
  assert a['spec']['inputs']==json.loads((HERE/'preflight8.json').read_text())['inputs'][arm]
 model=Grid()
 model.load_state_dict(z['net'])
 return model.eval(),digest(path)

def panel(part):
 assert part in PARTS
 w,rt,xs,v,y=material('hearB',part)
 assert len(v)==len(xs)==PARTS[part] and len(set(w))==len(w)==len(rt)
 assert y.shape==(len(xs),len(w)) and y.dtype==bool
 group=np.arange(len(xs))
 double=np.zeros(len(w),bool)
 if part=='proxy':
  assert len(w)==112 and y.sum()==201
  b=targets()[0]
  assert all(b[j]['group']!=v[i]['group'] and b[j]['ref']!=v[i]['ref'] for i,j in zip(*np.where(y)))
  names={}
  group=np.array([names.setdefault(t['group'],len(names)) for t in v])
  assert len(names)>=5
 if part=='cold':
  double=np.array([len(t)==2 and t not in MASK for t in w])
  assert y.sum()==84 and y[:,double].sum()==15
 r=torch.stack([resample(z,16) for z in rt]).float()
 return r,xs,dict(y=y,group=group,cold2=double)

def score(model,r,xs,device):
 keys=model.key(r.to(device))
 order=sorted(range(len(xs)),key=lambda j:len(xs[j]))
 a=torch.empty((len(xs),len(r)))
 while order:
  width=max(1,min(48,1050//len(xs[order[-1]])))
  ii=order[-width:];del order[-width:]
  rows=[xs[j] for j in ii]
  t=torch.nn.utils.rnn.pad_sequence(rows,batch_first=True).to(device=device,dtype=torch.float32)
  m=spanmask(torch.tensor(list(map(len,rows)),device=device),t.size(1))
  best=model.score(model.search(t,m),keys,m).amax(2)
  a[ii]=best.cpu()
 assert torch.isfinite(a).all()
 single=model.evidence(xs[0].to(device=device,dtype=torch.float32),keys).max(0).values.cpu()
 delta=float((single-a[0]).abs().max())
 assert delta<1e-4
 return a.numpy(),delta

@torch.inference_mode()
def run(check=False):
 os.umask(0o077)
 torch.set_num_threads(2)
 torch.set_num_interop_threads(1)
 torch.set_float32_matmul_precision('highest')
 if check:
  assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
  device='cpu'
 else:
  device='cuda'
  torch.cuda.set_per_process_memory_fraction(min(.32,9.7*1024**3/torch.cuda.get_device_properties(0).total_memory))
  PRIVATE.mkdir(mode=0o700,exist_ok=True)
 proof=sealed()
 weights=[('reference',4000)] if check else [(arm,j) for arm in ARMS for j in CHECKS]
 models={f'{arm}_{j}':validate(arm,j,proof) for arm,j in weights}
 stamp=digest(Path(__file__))
 info={k:z for k,(_,z) in models.items()}
 tic=time.monotonic()
 for part in PARTS:
  path=PRIVATE/f'{part}.npz'
  refs,xs,meta=panel(part)
  print('[PANEL]',part,len(xs),len(refs),int(meta['y'].sum()))
  if check:xs=xs[:6]
  elif path.exists():
   with np.load(path) as z:
    assert str(z['source'])==stamp and json.loads(str(z['models']))==info
    assert all(np.array_equal(z[k],v) for k,v in meta.items())
    assert all(z[k].shape==meta['y'].shape and np.isfinite(z[k]).all() for k in models)
   print('[REUSE]',part,digest(path));continue
  scores={};deltas={}
  for k,(model,_) in models.items():
   scores[k],deltas[k]=score(model.to(device),refs,xs,device)
   print('[SCORED]',part,k,round(time.monotonic()-tic,3),round(deltas[k],8))
  if check:continue
  tmp=path.with_suffix('.part')
  with tmp.open('wb') as f:
   np.savez(f,**scores,**meta,source=stamp,models=json.dumps(info,sort_keys=True),singleton=json.dumps(deltas,sort_keys=True))
  tmp.replace(path)
  print('[CLOSED]',part,digest(path),'MiB',torch.cuda.max_memory_allocated()//1048576)
 print('[DONE SWEEP]',round(time.monotonic()-tic,3),stamp)
if __name__=='__main__':
 assert sys.argv[1:] in ([],['--cpu-check'])
 run(bool(sys.argv[1:]))
