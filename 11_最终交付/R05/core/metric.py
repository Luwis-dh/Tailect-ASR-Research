from fast import *
from collections import defaultdict
class Metric(nn.Module):
 def __init__(self,size=1536):
  super().__init__()
  self.frame=nn.Sequential(nn.LayerNorm(size),nn.Dropout(.12),nn.Linear(size,256),nn.GELU(),nn.LayerNorm(256))
  self.seg=nn.Sequential(nn.Linear(2048,512),nn.GELU(),nn.LayerNorm(512),nn.Dropout(.1),nn.Linear(512,192))
 def forward(self,x):
  v=self.frame(x)
  return F.normalize(self.seg(v.flatten(1)).float())
def merge(y,x,k=1):
 if k==-1:return y
 return torch.cat([y,F.layer_norm(x[:,k].float(),(1024,)).half()],1)
def pool(k):
 xs,ids,ts=training()
 pos=defaultdict(list);peaks=[];yy=[]
 a=items('train')
 for j in range(0,len(xs),1024):
  z,r=data('peaks'+str(j))
  yy.extend(z);peaks.extend(r)
 start=0
 values=[]
 for idx,(i,t,p,y,x) in enumerate(zip(ids,ts,peaks,yy,xs)):
  if not p:continue
  v=merge(y,x,k)
  off=start;start+=len(x)
  values.append(v)
  if '/vocabulary/' in a[i][0]:
   if 2<=len(t)<=4:
    l,r=bounds(read(a[i][0]),len(x))
    pos[t].append([off+l,off+r-1,off,start-1,1])
   continue
  for n in [2,3,4]:
   for j in range(len(t)-n+1):
    if any(z[0]<-2.5 for z in p[j:j+n]):continue
    l=int((p[j-1][1]+p[j][1])*.5)+1 if j else max(0,int(p[0][1])-2)
    r=int((p[j+n-1][1]+p[j+n][1])*.5) if j+n<len(t) else min(len(x)-1,int(p[-1][1])+2)
    if 3<=r-l+1<=6*n+2:
     pos[t[j:j+n]].append([off+l,off+r,off,start-1,0])
 x=torch.cat(values).cuda()
 g=[np.array(v) for w,v in pos.items() if len(v)>=2]
 vocab=[i for i,a in enumerate(g) if a[:,4].any()]
 print('[DATA]',x.shape,len(g),len(vocab))
 return x,g,vocab
def pairs(g,vocab,batches=1400,B=160):
 rng=np.random.default_rng(55)
 q=np.array([min(len(v),32)**.35 for v in g]);q/=q.sum()
 anchors=[next((k for k,x in enumerate(v) if x[4]),0) for v in g]
 sizes=np.array(list(map(len,g)));prefix=np.cumsum(sizes)-sizes
 samples=np.concatenate(g)
 for step in range(batches):
  ids=rng.choice(len(g),B-20,replace=False,p=q)
  more=rng.choice(vocab,20,replace=False)
  ids=np.unique(np.r_[ids,more]);cnt=sizes[ids]
  i=rng.integers(cnt)
  for k,j in enumerate(ids):
   if samples[prefix[j]+anchors[j],4]:i[k]=anchors[j]
  j=(i+1+rng.integers(cnt-1))%cnt
  z=samples[np.r_[prefix[ids]+i,prefix[ids]+j]]
  a=np.maximum(z[:,0]+rng.integers(-2,2,len(z)),z[:,2])
  b=np.minimum(z[:,1]+rng.integers(-1,3,len(z)),z[:,3])
  yield torch.tensor(np.linspace(np.minimum(a,b),np.maximum(a,b),8).T.round(),dtype=torch.long,device='cuda')
def learn(k):
 torch.manual_seed(55)
 t0=time.time()
 x,g,vocab=pool(k)
 m=Metric(x.shape[-1]).cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.001,fused=True)
 M=1400
 for j,ix in enumerate(pairs(g,vocab,M)):
  opt.param_groups[0]['lr']=.0012*(.1+.9*(1+math.cos(j/M*math.pi))/2)*min(1,(j+1)/50)
  with torch.autocast('cuda',dtype=torch.bfloat16):z=m(x[ix].float())
  s=z@z.T/.065
  s.fill_diagonal_(-1e6)
  t=(torch.arange(len(z),device='cuda')+len(z)//2)%len(z)
  loss=F.cross_entropy(s,t)
  opt.zero_grad(set_to_none=True);loss.backward()
  nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
  if (j+1)%200==0:
   print('[METRIC]',k,j+1,float(loss),float((s.argmax(1)==t).float().mean()),round(time.time()-t0,1),torch.cuda.max_memory_allocated()//2**20)
   save(dict(k=k,step=j+1,model=m.state_dict()),D/f'metric{k}_{j+1}.pt')
def loadmetric(k,step):
 m=Metric(512 if k==-1 else 1536)
 m.load_state_dict(torch.load(D/f'metric{k}_{step}.pt',map_location='cpu',weights_only=True)['model'])
 return m.eval().cuda().half()
@torch.inference_mode()
def metric_eval(split,k,steps):
 qs,xs,ranges=dataset(split)
 m,chars=loadnet()
 def pre(g):
  return [merge(x,v.cuda(),k+1 if k>=0 else -1) for x,v in zip(transform(m,g),g)]
 q=pre(qs);y=pre(xs)
 for step in steps:
  net=loadmetric(k,step)
  mat,l=runsearch(q,y,ranges,net,factor=.025)
  name='m'+str(k)+'_'+str(step)
  dump(name,mat,split)
  dump(name+'z',zs(mat),split)
  np.save(D/(split+'.'+name+'.loc.npy'),l.cpu().numpy())
if __name__=='__main__':
 k=int(sys.argv[1]);torch.set_num_threads(2)
 if sys.argv[2]=='train':learn(k)
 else:metric_eval(sys.argv[2],k,list(map(int,sys.argv[3:])))
 print('[DONE]')
