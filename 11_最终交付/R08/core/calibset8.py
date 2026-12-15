"""Generate an acoustic-only, order-preserving table of training pairs.
Look up membership only AFTER the acoustic features are complete. Keep 1/7 banks whole.
All positives, hard negatives, and probability-weighted random residuals from the other banks.
"""
from transfer8 import PLAN8,EXAMPLES8
from unitcache8 import *
from tapes8 import fitdata
from sensors8 import Sensors,CG
from listener8 import spanmask
def prepare():
 f=load(EXAMPLES8,mmap=True);assert f['plan']==digest(PLAN8)
 p=load(PLAN8)
 e=load(out('hearB'),mmap=True)
 support=load(SUPPORT,mmap=True)
 q=load(QUERY,mmap=True)
 state,g,ix=getfit('hearB')
 assert p['spec']['base']==e['checksum']==support['base']==digest(D/'hearB.pt')
 assert support['ids']==q['ids']==state['ids_sha'] and q['pca']==support['pca']==p['spec']['pca']
 table={i:j+f['n'] for j,i in enumerate(f['short'])}
 lookup=dict(crop=lambda i,j:(f['h'][j],f['u'][j]),whole=lambda i,j:(e['values'][j],support['refs'][90000+j]),
             isolated=lambda i,j:(f['h'][table[i]],f['u'][table[i]]))
 yq=list(q['x'].split(q['lens']));g,x=fitdata('hearB')
 assert len(yq)==len(x)==len(g) and list(map(len,x))==q['lens']
 for b in p['banks']:
  h,u=zip(*(lookup[k](i,j) for i,(k,j) in b['items']))
  yield torch.stack(h),torch.stack(u),[x[i] for i in b['rows']],[yq[i] for i in b['rows']],b['positive'],b['loc']
def subset(b,raw,y):
 # Inverse inclusion probabilities for random background. Validation sets remain complete.
 n,w=raw.shape;keep=raw.new_zeros((n,w),dtype=torch.bool);wt=torch.ones_like(raw)
 if b%7==1:return ~keep,wt
 order=raw.argsort(1,descending=True)
 keep.scatter_(1,order[:,:20],True)
 rng=torch.Generator().manual_seed(8850+b)
 q=torch.rand((n,w-20),generator=rng)
 more=order[:,20:].gather(1,q.topk(12,dim=1).indices)
 keep.scatter_(1,more,True)
 wt.scatter_(1,more,(w-20.)/12.)
 return keep|y,wt.masked_fill(y,1.)
def locate(p,s):
 return R/'training'/('calib8_'+s)/('b%03d.npz'%p)
@torch.inference_mode()
def build(name,unit,extra,limit):
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.425)
 assert name.isalnum();f=locate(0,name).parent;f.mkdir(exist_ok=True)
 net=Sensors(extra=extra,unit=unit)
 spec=dict(script=digest(Path(__file__)),sensors=digest(R/'core/sensors8.py'),plan=digest(PLAN8),features=digest(EXAMPLES8),
    extra=extra,unit=unit,base=digest(D/'hearB.pt'),units=digest(D/(unit+'.pt')) if unit else None,
    third=digest(CG/'gridC.pt') if extra else None)
 meta=json.dumps(spec,sort_keys=True)
 tic=time.monotonic();targets=0;conform=0
 for b,(r,ru,x,u,truth,centers) in enumerate(prepare()):
  if limit and b>=limit:break
  out=locate(b,name)
  if out.exists():assert str(np.load(out)['spec'].item())==meta;continue
  net.register(r,ru)
  v=[];a=[];t=[]
  for j in range(0,len(x),12):
   h=nn.utils.rnn.pad_sequence(x[j:j+12],batch_first=True).float().cuda()
   y=nn.utils.rnn.pad_sequence(u[j:j+12],batch_first=True).cuda()
   mask=spanmask(torch.tensor(list(map(len,u[j:j+12])),device='cuda'),h.size(1))
   f0,s0,t0=net.batch(h,mask,y)
   v.append(f0.cpu());a.append(s0.cpu());t.append(t0.cpu())
  ft=torch.cat(v);s=torch.cat(a);at=torch.cat(t)
  assert torch.isfinite(ft).all() and len(ft)==len(truth)
  yn=torch.zeros_like(s,dtype=torch.bool)
  for j,ls in enumerate(truth):
   yn[j,ls]=True
   if centers[j] is not None:
    w,k=centers[j];targets+=1;conform+=int(abs(int(at[j,w])-k)<=4)
  keep,wt=subset(b,s,yn)
  ii,jj=keep.nonzero().T
  tmp=out.with_suffix('.partial')
  with open(tmp,'wb') as stream:np.savez_compressed(stream,spec=meta,ft=ft[keep].half().numpy(),score=s[keep].numpy(),times=at[keep].short().numpy(),
                   truth=yn[keep].numpy(),weights=wt[keep].numpy(),row=ii.short().numpy(),col=jj.short().numpy(),shape=s.shape)
  tmp.replace(out)
  if b%5==0 or b==215:print('[TAPE]',b,list(ft.shape),targets,conform,round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
 print('[CALIBRATED]',b,targets,conform,spec)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--unit',default='');p.add_argument('--ab',action='store_true');p.add_argument('--limit',type=int)
 a=p.parse_args();build(a.name,a.unit,not a.ab,a.limit)

