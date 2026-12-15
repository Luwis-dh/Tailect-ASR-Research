from crop import *
def seqs():
 groups=json.load(open(D/'segments.json'))
 m,chars=loadnet()
 xx,ids,ts=training()
 feature=[];offset=[0]
 for j in range(0,len(xx),1024):
  ctc=data('peaks'+str(j))[0]
  v=torch.cat(xx[j:j+1024])[:,1].contiguous().cuda()
  v=torch.cat([torch.cat(ctc).cuda(),F.layer_norm(v.float(),(1024,)).half()],1)
  feature.append(v)
 off=np.r_[0,np.cumsum(list(map(len,xx)))]
 spans=[]
 for g in groups:
  a=[]
  for i,l,r,f in g:a.append([off[i]+l,off[i]+r-1,off[i],off[i+1]-1])
  spans.append(a+[a[-1]]*(4-len(a)))
 print('[NATURAL]',len(spans))
 @torch.no_grad()
 def extra():
  n=off[-1];tr=[]
  for j in range(0,len(groups),800):
   xs=data('cut'+str(j))
   yy=transform(m,xs,False)
   z=torch.cat(xs)[:,1].contiguous().cuda()
   feature.append(torch.cat([torch.cat(yy),F.layer_norm(z.float(),(1024,)).half()],1))
   for k,x in enumerate(xs):
    i,l,r,f=groups[j+k//2][k%2]
    if f:start,end=l,r-1
    else:
     g=np.random.default_rng(171000+(j+k//2)*2+k%2)
     g.uniform(0,1.1,size=2)
     pad=g.integers(400,10500,size=2)
     start=int(pad[0]*13/16000);end=len(x)-1-int(pad[1]*13/16000)
    tr.append([n+start,n+end,n,n+len(x)-1]);n+=len(x)
  return torch.tensor(tr,device='cuda').view(-1,2,4)
 tr=extra()
 return torch.cat(feature),torch.tensor(spans,device='cuda'),tr,torch.tensor(list(map(len,groups)),device='cuda')
def trainpair():
 t=time.time();torch.manual_seed(171)
 torch.set_num_threads(2)
 x,full,cut,n=seqs()
 net=Metric().cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=.0006,fused=True)
 print('[DATA]',x.shape,cut.shape,round(time.time()-t,2))
 B=192;steps=1700
 def sample(v):
  a,b,l,r=v.T
  a=torch.maximum(a+torch.randint(-1,2,a.shape,device='cuda'),l)
  b=torch.minimum(b+torch.randint(-1,2,b.shape,device='cuda'),r)
  u=torch.linspace(0,1,8,device='cuda')
  ix=(a[:,None]*(1-u)+b[:,None]*u).round().long()
  y=x[ix].float()
  return y
 for j in range(steps):
  g=torch.randperm(len(full),device='cuda')[:B]
  k=torch.randint(0,2,(B,),device='cuda')
  p=(k+1+torch.floor(torch.rand(B,device='cuda')*(n[g]-1)).long())%n[g]
  v=torch.cat([cut[g,k],full[g,k],full[g,p]])
  opt.param_groups[0]['lr']=.001*(.06+.94*(1+math.cos(math.pi*j/steps))/2)*min(1,(j+1)/45)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   q,h,y=net(sample(v)).chunk(3)
  labels=torch.arange(B,device='cuda')
  def loss(a,b):
   s=a@b.T/.055
   return (F.cross_entropy(s,labels)+F.cross_entropy(s.T,labels))/2
  total=loss(q,y)+.65*loss(q,h)+.55*loss(h,y)
  opt.zero_grad(set_to_none=True);total.backward();nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
  if (j+1)%400==0 or j+1==steps:
   print('[PAIRED]',j+1,float(total.detach()),round(time.time()-t,2))
   save(net.state_dict(),D/f'pair{j+1}.pt')
 print('[DONE]')
def pairnet(step=1700):
 m=Metric();m.load_state_dict(torch.load(D/f'pair{step}.pt',map_location='cpu',weights_only=True))
 return m.eval().cuda().half()
@torch.inference_mode()
def evaluate_pair(split):
 torch.set_num_threads(2)
 m,chars=loadnet()
 qs,ranges,words,alias=qsinfo(split)
 bg=data('bg');n=len(bg)
 y=prep(m,bg+data(split+'.inputs'))
 aug=data(alias+'.altbridge')
 for k in ([400,1700] if split=='dev' else [1700]):
  net=pairnet(k)
  q=buildq(net,m,qs,ranges,aug)
  z=netproject(net,torch.cat(y)).split(list(map(len,y)))
  raw,v,l=spansearch(q,z,net)
  for s,name in [(raw,'isolated'),(v,'paired')]:
   name+=str(k)
   dump(name,s[n:],split);dump(name+'z',(s[n:]-s[:n].mean(0))/s[:n].std(0).clamp_min(.02),split)
   np.save(D/(split+'.'+name+'.loc.npy'),l[n:].cpu().numpy())
 print('[DONE]',split)
if __name__=='__main__':
 if 'train' in sys.argv:trainpair()
 else:
  for s in sys.argv[1:]:evaluate_pair(s)
