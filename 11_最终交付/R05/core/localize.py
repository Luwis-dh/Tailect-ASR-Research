from detector import *
class Tower(nn.Module):
 def __init__(self):
  super().__init__()
  self.inp=nn.Sequential(nn.LayerNorm(1536),nn.Dropout(.12),nn.Linear(1536,256),nn.GELU(),nn.LayerNorm(256))
  self.conv=nn.Sequential(nn.Conv1d(256,256,3,padding=1),nn.GELU(),nn.Dropout(.1),nn.Conv1d(256,256,3,padding=2,dilation=2))
  self.q=nn.Sequential(nn.LayerNorm(256),nn.Flatten(),nn.Linear(2048,384),nn.GELU(),nn.LayerNorm(384),nn.Linear(384,160))
  self.v=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,160))
 def query(self,x):
  y=self.inp(x)
  return F.normalize(self.q(y).float())
 def sentence(self,x):
  y=self.inp(x)
  return F.normalize(self.v(y+self.conv(y.transpose(1,2)).transpose(1,2)).float())
def episodes(g,vocab,steps,B=112):
 rng=np.random.default_rng(151)
 q=np.array([min(len(v),40)**.4 for v in g]);q/=q.sum()
 anchors=[next((k for k,x in enumerate(v) if x[4]),0) for v in g]
 sizes=np.array(list(map(len,g)));prefix=np.cumsum(sizes)-sizes
 samples=np.concatenate(g)
 for step in range(steps):
  ids=np.unique(np.r_[rng.choice(len(g),B-16,replace=False,p=q),rng.choice(vocab,16,replace=False)])
  cnt=sizes[ids]
  i=rng.integers(cnt)
  for k,j in enumerate(ids):
   if samples[prefix[j]+anchors[j],4]:i[k]=anchors[j]
  j=(i+1+rng.integers(cnt-1))%cnt
  a,b=samples[prefix[ids]+i],samples[prefix[ids]+j]
  lo=np.maximum(a[:,0]+rng.integers(-2,2,len(a)),a[:,2])
  hi=np.minimum(a[:,1]+rng.integers(-1,3,len(a)),a[:,3])
  query=np.linspace(lo,hi,8).T.round()
  mid=(b[:,0]+b[:,1])//2
  loc=mid+rng.integers(-5,6,len(b))
  grid=loc[:,None]+np.arange(-12,13)[None]
  ok=(grid>=b[:,2:3])&(grid<=b[:,3:4])
  yield [torch.as_tensor(t,dtype=torch.long,device='cuda') for t in (query,grid.clip(b[:,2:3],b[:,3:4]),ok,np.abs(grid-mid[:,None])<=2)]
def learn_local():
 torch.manual_seed(151);torch.set_num_threads(2)
 t=time.time()
 x,g,vocab=pool(1)
 net=Tower().cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=.001,fused=True)
 steps=2200
 for j,(qix,vix,mask,mid) in enumerate(episodes(g,vocab,steps)):
  opt.param_groups[0]['lr']=.001*(.08+.92*(1+math.cos(math.pi*j/steps))/2)*min(1,(j+1)/40)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   q=net.query(x[qix].float())
   v=net.sentence(x[vix].float()*mask[:,:,None])
   allscores=(v@q.T).float()/.045
  allscores.masked_fill_(~mask[:,:,None].bool(),-1000)
  z=allscores.amax(1)
  y=torch.arange(len(q),device='cuda')
  local=allscores[y,:,y].masked_fill(~mid.bool(),-1000).amax(1)
  loss=.5*(F.cross_entropy(z,y)+F.cross_entropy(z.T,y))+.5*(z.diag()-local).mean()
  opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
  if (j+1)%400==0 or j+1==steps:
   print('[LOCAL]',j+1,float(loss.detach()),float((z.argmax(1)==y).float().mean()),round(time.time()-t,2))
   save(dict(model=net.state_dict(),step=j+1),D/f'local{j+1}.pt')
 print('[DONE]')
def tower(step=2200):
 m=Tower()
 m.load_state_dict(torch.load(D/f'local{step}.pt',map_location='cpu',weights_only=True)['model'])
 return m.eval().cuda()
def makebank(net,q,ranges,aug):
 ix=torch.tensor([[i,a,b-1] for i,(a,b) in enumerate(ranges)],device='cuda')
 u=net.query(spanvec(pad_sequence(q,batch_first=True),ix).float())
 if not aug:return u[None]
 ix=torch.tensor([[i,0,len(x)-1] for i,x in enumerate(aug)],device='cuda')
 v=net.query(spanvec(pad_sequence(aug,batch_first=True),ix).float())
 return torch.cat([u[None],v.view(len(q),-1,u.size(1)).transpose(1,0)])
def detect(net,q,y):
 out=[];loc=[];base=[]
 for i in range(0,len(y),64):
  g=y[i:i+64]
  v=net.sentence(pad_sequence(g,batch_first=True).float())
  scores=(v@q.flatten(0,1).T).view(len(g),v.size(1),len(q),q.size(1))
  scores.masked_fill_((torch.arange(v.size(1),device='cuda')[None]>=torch.tensor(list(map(len,g)),device='cuda')[:,None])[:,:,None,None],-1.)
  raw=scores[:,:,0]
  mix=.35*raw+.65*scores[:,:,1:].mean(2) if len(q)>1 else raw
  s,j=mix.max(1)
  base.append(raw.amax(1));out.append(s);loc.append(torch.stack([(j-4).clamp_min(0),j+4],2))
 return torch.cat(base),torch.cat(out),torch.cat(loc)
@torch.inference_mode()
def test(split,steps):
 m,_=loadnet()
 qs,ranges,words,alias=qsinfo(split)
 bg=data('bg')
 y=prep(m,bg+data(split+'.inputs'))
 q=prep(m,qs)
 aug=prep(m,data(alias+'.altbridge')) if (CACHE/(alias+'.altbridge.pt')).exists() else []
 for step in steps:
  net=tower(step)
  bank=makebank(net,q,ranges,aug)
  a,s,l=detect(net,bank,y)
  for name,z in [('one',a),('many',s)]:
   name+=str(step)
   n=len(bg)
   dump(name,z[n:],split)
   dump(name+'z',(z[n:]-z[:n].mean(0))/z[:n].std(0).clamp_min(.02),split)
   np.save(D/(split+'.'+name+'.loc.npy'),l[n:].cpu().numpy())
 print('[DONE]',split)
if __name__=='__main__':
 torch.set_float32_matmul_precision('high')
 if 'train' in sys.argv:learn_local()
 else:
  for s in sys.argv[1:]:test(s,[800,2200] if s=='dev' else [2200])
