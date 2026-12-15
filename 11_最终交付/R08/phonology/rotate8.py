"""Counterfactual swaps of internal time blocks and matched perturbations.
Use train-side crops only. Neither a demonstration nor a query is a new independent test.
"""
from shifts8 import PLAN,GRID,PAPER,DATA,observed,feature,digest,load,HERE,R,HSHA,commit
from cv8 import SEED,short,win,solve,corr
import sys,json,time,math
import torch,numpy as np
from torch.nn import functional as F
GG=R/'rival/grid8'
sys.path.insert(0,str(GG))
from gridnet8 import Grid
MODES=['position','pitch','energy']
def norm(x):
 return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
def axis(a,X,ys,i,j):
 # Jointly withhold both groups, the target spelling and both complete scripts.
 use=np.ones(len(a),bool)
 for k in (1,2,3):
  use&=~np.isin(a[:,k],a[[i,j],k])
 assert use.sum()>=40
 x=X[use]
 pos=x.T@solve(x@x.T,np.ones(len(x)))
 u=x-x.mean(0)
 y=ys[use];y=y-y.mean(0)
 w=u.T@solve(u@u.T,y)
 v=norm(np.vstack([pos,w.T]))
 pred=X[[i,j]]@v.T
 return v,pred,int(use.sum())
def cut(h,p):
 # Partition by neighboring alignment midpoints. No text enters the matcher.
 i,j,k,l=map(int,p[:4])
 left=(i+j+1)//2;mid=(j+k+1)//2;right=(k+l+1)//2
 assert left<=j<mid<=k<right
 def sample(x):return x[torch.linspace(0,len(x)-1,8).round().long()]
 return torch.cat([sample(h[left:mid]),sample(h[mid:right])])
def tests(x,d,rg):
 a,b=x[:8],x[8:];original=x[None]
 options=[original];strength=[]
 for w in d:
  # Matched total perturbation size and paired frame offsets, different direction.
  u=torch.tensor(w,dtype=x.dtype)
  q=torch.tensor(norm(rg.normal(size=(16,len(w)))),dtype=x.dtype)
  proj=(a-b)@u
  delta=torch.cat([u[None],q])[:,None,:]*proj[None,:,None]*.5
  variants=torch.cat([a-delta,b+delta],axis=1)
  assert torch.allclose(variants[:,:8]+variants[:,8:],(a+b)[None],atol=2.e-5)
  assert float(((variants[0,:8]-variants[0,8:])@u).abs().max())<1e-4
  sizes=torch.linalg.vector_norm((variants-original).flatten(1),dim=1)
  assert (sizes-sizes.mean()).abs().max()<1e-4
  strength.append(float(sizes.mean()/x.norm()))
  options.append(variants)
 trial=torch.cat(options)
 # Reverse only the order of the two blocks. Local trajectory within each block is preserved.
 return torch.stack([trial,torch.cat([trial[:,8:],trial[:,:8]],1)],dim=1),strength
@torch.inference_mode()
def run(net,x,p,w):
 keys=net.key(w.flatten(0,1))
 s=net.evidence(x,keys)
 a,b,c,d=map(int,p[[1,2,4,5]])
 assert 0<=a<b<len(x) and 0<=c<d<len(x) and (a>d or c>b)
 u=s[a:b+1].amax(0);v=s[c:d+1].amax(0);peak=s.argmax(0)
 where=((peak>=a)&(peak<=b))
 value=torch.stack([u,v,s.amax(0),where.float()],1)
 assert torch.isfinite(value).all()
 return value.reshape(len(w),2,4).numpy()
class Stats:
 def __init__(self,group):
  labels,ii=np.unique(group,return_inverse=True)
  self.k=len(labels);self.n=len(group);self.ii=ii
  self.ncounts=np.bincount(ii,minlength=self.k)
  if self.k>=10 and self.n>=40:
   rng=np.random.default_rng(SEED)
   draws=rng.integers(0,self.k,size=(2000,self.k))
   self.weight=np.zeros((2000,self.k))
   np.add.at(self.weight,(np.arange(2000)[:,None],draws),1.)
  else:self.weight=None
 def aggregate(self,x):
  assert x.shape==(self.n,2)
  y=x.mean(1)
  val=np.bincount(self.ii,weights=y,minlength=self.k)
  r=dict(mean=short(x.mean()),letter_average=short(np.mean(val/self.ncounts)),median_pair=short(np.median(y)))
  if self.weight is not None:
   v=self.weight@val/(self.weight@self.ncounts)
   r['letters_ci']=[short(z) for z in np.quantile(v,[.025,.975])]
  return r
def assess(z,group,full=False):
 q=Stats(group)
 # [pair, direction, intervention, support orientation, measure]
 near=z[...,0];ctrl=z[...,1];top=z[...,2];peak=z[...,3]
 gap=near[:,:,:,0]-near[:,:,:,1]
 control=near[:,:,:,0]-ctrl[:,:,:,0]
 raw=gap[:,:,0]
 out=dict(n=len(z),letters=q.k,two_ways=int(raw.size),wins=int((raw>0).sum()),ties=int((raw==0).sum()),
        original_advantage=q.aggregate(raw),original_better=q.aggregate(win(raw)),
        original_versus_other=q.aggregate(win(control[:,:,0])),
        peak_inside=q.aggregate(peak[:,:,0,0]),swapped_inside=q.aggregate(peak[:,:,0,1]),
        global_change=q.aggregate(top[:,:,0,0]-top[:,:,0,1]))
 if not full:return out
 effects={}
 for j,name in enumerate(MODES):
  pos=1+j*17
  detail={}
  for arr,target in [(gap,'orientation_gap'),(control,'local_margin'),(near[:,:,:,0],'target_score')]:
   base=arr[:,:,0];after=arr[:,:,pos];random=arr[:,:,pos+1:pos+17]
   rm=random.mean(-1)
   detail[target]=dict(original=q.aggregate(base),erased=q.aggregate(after),lost=q.aggregate(base-after),
                   random_lost=q.aggregate(base-rm),excess_loss=q.aggregate(rm-after),
                   mean_abs_change=q.aggregate(np.abs(base-after)),
                   random_abs=q.aggregate(np.abs(base[:,:,None]-random).mean(2)))
  effects[name]=detail
 out['effects']=effects
 return out
@torch.inference_mode()
def main():
 t=time.monotonic()
 scope=json.loads((HERE/'shifts8.json').read_text())
 assert PLAN==scope['version']==digest(HERE/'counter8.md') and scope['extract']==digest(PAPER)
 p=load(PAPER);idx=p['indices'].numpy()
 z=observed();a=z['info'][idx];data={k:v[idx] for k,v in z.items()}
 x,y=feature(data,np.arange(len(a)),0)
 labels=np.column_stack([y['pitch'],y['energy']])
 assert digest(GG/'gridB.pt')==GRID
 assert digest(GG/'gridnet8.py')=='377d5440713a7b733929f88298c6152419ea2fc774867eabb37585dbcb3281a4'
 state=load(GG/'gridB.pt');assert state['spec']['encoder']==HSHA
 net=Grid().eval();net.load_state_dict(state['net'])
 assert next(net.parameters()).device.type=='cpu'
 assert not torch.cuda.is_initialized() and torch.get_num_threads()<=2
 h=[v.float() for v in p['clips']];pts=p['points']
 allr=[];effects=[];rng=np.random.default_rng(SEED);valid=[];norms=[];tr=[]
 for l,(i,j) in enumerate(p['edges']):
  assert a[i,1]!=a[j,1] and a[i,2]==a[j,2] and a[i,3]!=a[j,3]
  w,proj,n=axis(a,x['hearB'],labels,i,j)
  tr.append(n);valid.append(proj)
  row=[]
  for donor,query in [(i,j),(j,i)]:
   d=cut(h[donor],pts[donor])
   trials,length=tests(d,w,rng);norms.append(length)
   row.append(run(net,h[query],pts[query],trials))
  allr.append(row)
  if l%50==0:print('[STEP]',l,len(p['edges']),round(time.monotonic()-t,2))
 E=np.asarray(p['edges']);score=np.asarray(allr).astype('d');q=np.asarray(valid)
 pair=a[E[:,0],2]
 out=dict(pre=PLAN,script=digest(__file__),used=digest(HERE/'shifts8.json'),grid=GRID,source=HSHA,
    people=len(set(a[E.flatten(),1])),letters=len(set(pair)),cases=len(p['edges']),probe_train=[min(tr),max(tr)],
    order_readout=short(win(q[:,:,0]).mean()),pitch_r=corr(q[:,:,1].flatten(),labels[E,0].flatten()),
    energy_r=corr(q[:,:,2].flatten(),labels[E,1].flatten()),summary=assess(score,pair,True),ablation={},subsets={})
 for i,name in enumerate(MODES):
  out['ablation'][name]=dict(shift_norm_mean=short(np.mean(np.array(norms)[:,i])),max=short(np.max(np.array(norms)[:,i])))
 for i,name in enumerate(['pitch','energy']):
  v=labels[E,i]
  for bound in ([0.,.5] if name=='pitch' else [0.]):
   for reverse in [False,True]:
    choose=(v.prod(1)<0)==reverse
    choose&=np.min(np.abs(v),axis=1)>bound
    key=name+('_opposite' if reverse else '_same')+str(bound)
    if int(choose.sum())<5:continue
    row=assess(score[choose],pair[choose])
    row['people']=len(set(a[E[choose].flatten(),1]))
    out['subsets'][key]=row
    print('[GROUP]',key,row['n'],row['letters'],row['wins'],row['original_better']['mean'],row['original_advantage']['mean'])
 print('[MAIN]',out['summary']['wins'],out['summary']['two_ways'],out['summary']['original_advantage'])
 for name,row in out['summary']['effects'].items():
  print('[DROP]',name,[row[x]['excess_loss']['mean'] for x in row])
 commit('rotate8.json',out)
 print('[DONE]',round(time.monotonic()-t,1))
if __name__=='__main__':main()

