"""Test whether a text-trained CTC projection threw away dialectally relevant information.
Same pair list, localization loss, steps, candidate sampling and hard negatives as the gridB control.
"""
from unitcache8 import *
G=R/'rival/grid8'
sys.path.insert(0,str(G))
from gridtrain8 import Grid,episode
from dialoggrid8 import Mixed
import argparse,resource
def width(mode):
 return {'early':384,'all':640,'joined':1024,'late':384,'ctc':384}[mode]
def inputs(x,mode):
 if mode=='early':return x[...,:384]/24.
 if mode=='all':return x[...,:640]/24.
 if mode=='late':return x[...,256:640]/24.
 if mode=='joined':return torch.cat([x[...,:640]/24.,x[...,640:]],-1)
 return x
class Corpus(Mixed):
 def __init__(self,mode,base='hearB'):
  super().__init__(base)
  self.mode=mode
  if mode=='ctc':return
  u=load(QUERY,mmap=True);v=load(SUPPORT,mmap=True)
  assert u['ids']==v['ids']==load(D/'hearB.pt')['ids_sha'] and u['pca']==v['pca']==digest(PCA)
  assert len(u['x'])==len(self.x) and len(v['refs'])==len(self.refs)
  if mode=='joined':
   # Store two independent tensors, no global conversion of the 3.7M frames to float32.
   self.auxx=self.x;self.auxrefs=self.refs
  del self.x;del self.refs
  torch.cuda.empty_cache()
  self.x=u['x'].cuda();self.refs=v['refs'].cuda()
 def batch(self,seed,n,hard):
  if self.mode!='joined':
   a,b,*t=super().batch(seed,n,hard)
   return (inputs(a,self.mode),inputs(b,self.mode),*t)
  r=torch.cuda.get_rng_state()
  a,b,*t=super().batch(seed,n,hard)
  torch.cuda.set_rng_state(r)
  self.x,self.auxx=self.auxx,self.x;self.refs,self.auxrefs=self.auxrefs,self.refs
  c,d,*v=super().batch(seed,n,hard)
  self.x,self.auxx=self.auxx,self.x;self.refs,self.auxrefs=self.auxrefs,self.refs
  return (inputs(torch.cat([a,c],-1),self.mode),inputs(torch.cat([b,d],-1),self.mode),*t)
def train(opts):
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
 torch.cuda.set_per_process_memory_fraction(.432)
 name=opts.name;assert name.isalnum()
 tic=time.monotonic();torch.manual_seed(opts.seed)
 ds=Corpus(opts.mode)
 spec=dict(mode=opts.mode,pca=digest(PCA),layer=width(opts.mode),base=digest(D/'hearB.pt'),
           seed=opts.seed,batch=opts.batch,steps=opts.steps,code=digest(Path(__file__)),
           grid=[digest(G/(s+'.py')) for s in ['gridtrain8','gridnet8','dialoggrid8']])
 net=Grid(dim=spec['layer']).cuda()
 params=list(net.parameters())
 opt=torch.optim.AdamW(params,lr=.001,fused=True,weight_decay=.05)
 f=D/(name+'.resume');start=0
 if f.is_file():
  z=load(f);assert z['spec']==spec;net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);start=z['step'];del z
 print('[BEGIN]',name,start,spec,sum(p.numel() for p in params),torch.cuda.memory_allocated()//1048576)
 acc=[]
 for j in range(start,opts.steps):
  s=opts.seed*1131357+j;torch.manual_seed(s)
  batch=ds.batch(s,opts.batch,True)
  with torch.autocast('cuda',dtype=torch.bfloat16):loss,stats=episode(net,batch)
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=.00125*min(1.,(j+1)/110)*(.06+.94*.5*(1+math.cos(math.pi*j/opts.steps)))
  torch.nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True);opt.step()
  acc.append(torch.stack(stats))
  if j==0 or (j+1)%200==0 or j+1==opts.steps:
   vals=[round(v,4) for v in torch.stack(acc).mean(0).tolist()];acc=[]
   print('[UNIT]',j+1,vals,round(time.monotonic()-tic,2),'s',torch.cuda.max_memory_allocated()//1048576)
  if (j+1)%500==0 or j+1 in [100,opts.steps//2,opts.steps,opts.pause]:
   u=dict(net=net.state_dict(),spec=spec,step=j+1)
   save(dict(**u,opt=opt.state_dict()),f)
   if j+1 in [500,opts.steps//2,opts.steps,opts.pause]:save(u,D/f'{name}-{j+1}.pt')
   if j+1==opts.steps:save(u,D/(name+'.pt'))
   if j+1==opts.pause:break
 print('[END]',name,j+1,round(time.monotonic()-tic,2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('name');p.add_argument('mode')
 for x,n in [('seed',8079),('batch',144),('steps',4000),('pause',-1)]:p.add_argument('--'+x,type=int,default=n)
 train(p.parse_args())

