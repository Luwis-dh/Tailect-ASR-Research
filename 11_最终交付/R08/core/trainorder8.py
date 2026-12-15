"""Matched training for an order-aware detector. Same seed, data and learning rate as unitjoined."""
from unittrain8 import *
from order8 import Order
def train(opts):
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
 torch.cuda.set_per_process_memory_fraction(.432)
 name=opts.name;assert name.isalnum()
 tic=time.monotonic();torch.manual_seed(opts.seed)
 ds=Corpus(opts.mode)
 spec=dict(mode=opts.mode,pca=digest(PCA),order=digest(R/'core/order8.py'),sampler=digest(R/'core/unittrain8.py'),layer=width(opts.mode),base=digest(D/'hearB.pt'),
           seed=opts.seed,batch=opts.batch,steps=opts.steps,code=digest(Path(__file__)),
           grid=[digest(G/(s+'.py')) for s in ['gridtrain8','gridnet8','dialoggrid8']])
 net=Order(dim=spec['layer']).cuda()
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
   print('[ORDER]',j+1,vals,round(time.monotonic()-tic,2),'s',torch.cuda.max_memory_allocated()//1048576)
  if (j+1)%500==0 or j+1 in [100,opts.steps//2,opts.steps,opts.pause]:
   u=dict(net=net.state_dict(),spec=spec,step=j+1)
   save(dict(**u,opt=opt.state_dict()),f)
   if j+1 in [500,opts.steps//2,opts.steps,opts.pause]:save(u,D/f'{name}-{j+1}.pt')
   if j+1==opts.steps:save(u,D/(name+'.pt'))
   if j+1==opts.pause:break
 print('[END]',name,j+1,round(time.monotonic()-tic,2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('name');p.add_argument('mode',choices=['joined','ctc'])
 for x,n in [('seed',8079),('batch',144),('steps',4000),('pause',-1)]:p.add_argument('--'+x,type=int,default=n)
 train(p.parse_args())
