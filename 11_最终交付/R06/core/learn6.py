"""Teacher-forced ASR training on cached frozen V5.1 encoder tapes; no text head or CTC search at inference."""
from data6 import *
from fusion import *
import math
from collections import defaultdict
PRE=[151644,8948,198,151645,198,151644,872,198,151669]
POST=[151670,151645,198,151644,77091,198,11528,350,5372,2143,151704]
def batch(t,xx,tails,net,noise=0):
 lengths=list(map(len,xx))
 seq=[PRE+[151676]*n+POST+v[:-1] for n,v in zip(lengths,tails)]
 width=max(map(len,seq))
 ids=torch.tensor([[151643]*(width-len(v))+v for v in seq],device='cuda')
 mask=(ids!=151643).long()
 x=torch.cat(xx).cuda(non_blocking=True)
 a=x[:,2048:]
 if net is not None:
  z,h=net(x)
  if noise:z=z+torch.randn_like(z)*noise
  a=a+z.to(a.dtype)
 emb=t.get_input_embeddings()(ids)
 emb=emb.masked_scatter((ids==151676).unsqueeze(-1),a)
 labels=torch.tensor([[-100]*(width-len(v))+v for v in tails],device='cuda')
 pos,_=t.get_rope_index(mask)
 outs=t.model(inputs_embeds=emb,attention_mask=mask,position_ids=pos,use_cache=False)
 sel=labels!=-100
 scores=t.lm_head(outs[0][sel]).float()
 return scores,labels[sel],(z if net is not None else a)
def train(run,steps):
 torch.set_num_threads(2);torch.manual_seed(602)
 e=old();w=e.w;t=w.model.thinker
 t.eval().requires_grad_(False)
 g,x=data();tok=w.processor.tokenizer
 targets=[tok.encode(r['text'],add_special_tokens=False)+[151645] for r in g]
 assert all(not set(y[:-1])&{151645,151643,151676} for y in targets)
 model=Bridge().cuda()
 state=torch.load(D/'ctc7.pt',map_location='cpu',weights_only=True)
 if run!='raw':model.load_state_dict(state['net'])
 print('start',len(g),run,steps)
 mode=run.split('-')[0]
 if mode=='read':model.down.requires_grad_(False);model.stem.requires_grad_(False)
 groups=defaultdict(list)
 for i,r in enumerate(g):groups[r['kind']].append(i)
 def draw(j):
  rng=random.Random(662012+j)
  keys=['word','native','withword','general','phone','yubao']
  p=[.34,.12,.27,.1,.10,.07] if mode!='broad' else [.12,.12,.4,.16,.14,.06]
  if mode=='only':p=[1,0,0,0,0,0]
  ids=[rng.choice(groups[k]) for k in rng.choices(keys,p,k=90)]
  lens=lambda i:len(x[i])+len(targets[i])+19
  anchor=lens(ids[0])
  ids.sort(key=lambda i:abs(lens(i)-anchor)*rng.uniform(.55,1.25))
  ix=[];n=0;mx=0
  for i in ids:
   mx=max(mx,lens(i));n+=len(targets[i])
   if n>360 or (len(ix)+1)*mx>2100 or len(ix)>=30:break
   ix.append(i)
  return ix
 par=[dict(params=model.up.parameters(),lr=.0015,base=.0015),dict(params=[p for n,p in model.named_parameters() if not n.startswith('up') and p.requires_grad],lr=.00018,base=.00018)]
 opt=torch.optim.AdamW(par,fused=True)
 path=D/(run+'.resume')
 start=0
 if path.exists():
  h=torch.load(path,map_location='cpu',weights_only=True)
  model.load_state_dict(h['net']);opt.load_state_dict(h['opt']);start=h['step']
 tic=time.time();acc=np.zeros(4)
 for j in range(start,steps):
  ix=draw(j);torch.manual_seed(6000+j)
  schedule=(.15+.85*(1+math.cos(math.pi*j/steps))/2)*min(1,(j+1)/24)
  for pg in opt.param_groups:pg['lr']=pg['base']*schedule
  model.train()
  xx=[x[i] for i in ix];yy=[targets[i] for i in ix]
  with torch.autocast('cuda',dtype=torch.bfloat16):
   logit,labs,z=batch(t,xx,yy,model)
  per=F.cross_entropy(logit,labs,reduction='none')
  weights=per.new_tensor([min(2.4,math.sqrt(13/len(targets[i]))) for i in ix for k in targets[i]])
  ce=(per*weights).sum()/weights.sum()
  reg=z.float().square().mean()/.0004
  loss=ce+reg*.16
  opt.zero_grad(set_to_none=True);loss.backward()
  grad=nn.utils.clip_grad_norm_(model.parameters(),1.)
  opt.step()
  acc+=[float(ce.detach()),float(reg.detach()),len(ix),len(labs)]
  if j==0 or (j+1)%40==0:
   print('[STEP]',j+1,(acc/(1 if j==0 else (39 if j==39 and start==0 else 40))).round(5),round(float(grad),4),round(time.time()-tic,1),torch.cuda.max_memory_allocated()//2**20)
   acc*=0
   if not torch.isfinite(loss):raise ValueError('training divergence')
  if j+1 in [80,200,400,640,900,1200,steps]:
   state=dict(net=model.state_dict(),step=j+1,mode=run)
   save(state,D/f'{run}{j+1}.pt')
   save(dict(**state,opt=opt.state_dict()),path)
  del logit,per,loss,ce,z
 print('[DONE]')
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]))
