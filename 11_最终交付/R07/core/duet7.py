"""Audio-only lexical transfer, trained on repeated spans in the original 15195 recordings."""
from align7 import *
import math
class Duet(nn.Module):
 def __init__(self):
  super().__init__()
  self.pre=nn.Sequential(nn.Linear(384,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.10))
  self.enc=nn.Sequential(nn.Linear(256*3,384),nn.LayerNorm(384),nn.SiLU(),nn.Dropout(.10),nn.Linear(384,192))
  self.raw=nn.Linear(384,192)
 def forward(self,x):
  # seven distinct times, two overlapping halves plus center
  h=self.pre(x)
  u=torch.cat([h[...,:3,:].mean(-2),h[...,2:5,:].mean(-2),h[...,4:,:].mean(-2)],-1)
  return F.normalize(self.enc(u)+self.raw(x.mean(-2)),dim=-1)
 def scan(self,h):
  a=self.pre(h)
  def mean(x,w):return F.avg_pool1d(x.transpose(1,2),w,1,w//2,count_include_pad=False).transpose(1,2)
  v=mean(a,3);n=v.size(1)
  ids=torch.arange(n,device=h.device)
  u=torch.cat([v[:,(ids-2).clamp_min(0)],v,v[:,(ids+2).clamp_max(n-1)]],-1)
  return F.normalize(self.enc(u)+self.raw(mean(h,7)),dim=-1)
def frame7(h):
 return h[torch.linspace(0,len(h)-1,7,device=h.device).round().long()]
def triplets(occ,off,g,solo):
 data=[];words=[]
 for w,items in occ.items():
  if w in solo or not 2<=len(w)<=3:continue
  values=[(int(off[i])+a-1,int(off[i])+b+1,int(off[i]),int(off[i+1])-1) for i,a,b in items]
  if len(values)>=2:
   words.append(w);data.append(values[:100])
 starts={w:i for i,w in enumerate(words)}
 real={}
 for i,z in enumerate(g):
  if z['kind']!='word' or z['ref'] not in starts:continue
  a,b=q.wordrange(engine.read_audio(z['audio']));end=int(off[i+1])-1
  real[starts[z['ref']]]=(min(end,int(off[i])+int(a*13/16000)),min(end,int(off[i])+round(b*13/16000)-1),int(off[i]),end)
 return words,data,real
def sample(h,ann,mode):
 a,b,l,r=torch.tensor(ann,device=h.device).T
 if mode=='support':
  t=torch.linspace(0,1,7,device=h.device)
  idx=(a[:,None]+(b-a)[:,None]*t).round().long()
 else:
  center=(a+b)//2
  if mode=='span':center+=torch.randint(-1,2,center.shape,device=h.device)
  idx=center[:,None]+torch.arange(-3,4,device=h.device)
 return h[torch.minimum(torch.maximum(idx,l[:,None]),r[:,None])].float()
def fit():
 torch.manual_seed(703)
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
 g=learnset();h,off=hidden('learn');h=h.cuda();al=load(C/'align.pt')
 words,data,real=triplets(al['occ'],off.tolist(),g,set(json.load(open(O/'solo.json'))))
 print('vocab',len(words),len(real),len(data))
 # each mini-batch samples distinct terms. A small portion uses genuinely isolated supports.
 model=Duet().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,fused=True,weight_decay=.03)
 n=2000;t0=time.time();start=0
 if (R/'duet.resume').exists():
  ck=load(R/'duet.resume');start=ck['step'];model.load_state_dict(ck['net']);opt.load_state_dict(ck['opt'])
 for j in range(start,n):
  rng=random.Random(j+703313);torch.manual_seed(j+703313)
  a=rng.sample(list(real),24 if j%3==0 else 0)
  ks=list(dict.fromkeys(a+rng.sample(range(len(words)),360)))[:320]
  support=[];target=[]
  for k in ks:
   z,y=rng.sample(data[k],2);support.append(real[k] if k in a else z);target.append(y)
  x=sample(h,support,'support');y=sample(h,target,'span')
  with torch.autocast('cuda',dtype=torch.bfloat16):
   u,v=model(torch.cat([x,y])).chunk(2);logits=u@v.T
  labels=torch.arange(len(ks),device='cuda');z=logits.float()*24
  loss=(F.cross_entropy(z,labels)+F.cross_entropy(z.T,labels))*.5
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=.0014*min(1,(j+1)/45)*(.1+.9*.5*(1+math.cos(math.pi*j/n)))
  nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
  if j in [0,99,499,999,1499,n-1]:
   print('step',j+1,float(loss.detach()),float((z.argmax(1)==labels).float().mean()),time.time()-t0)
   save(dict(step=j+1,net=model.state_dict(),opt=opt.state_dict()),R/'duet.resume')
   save(dict(net=model.state_dict()),R/f'duet{j+1}.pt')
def refbank():
 g=learnset();b=bank();h,off=hidden('learn')
 samples=[];ids=[]
 for w in b['words']:
  i=next(i for i,z in enumerate(g) if z['ref']==w and z['kind']=='word')
  a,b0=q.wordrange(engine.read_audio(g[i]['audio']))
  v=h[off[i]:off[i+1]][int(a*13/16000):max(int(a*13/16000)+1,round(b0*13/16000))]
  samples.append(frame7(v));ids.append(g[i]['id'])
 return torch.stack(samples).float().cuda(),ids
@torch.no_grad()
def ev():
 torch.set_num_threads(2);s,ids=refbank()
 for n in (100,500,1000,1500,2000):
  net=Duet().cuda();net.load_state_dict(load(R/f'duet{n}.pt')['net']);net.eval()
  key=net(s)
  for part in ['dev','lock','diag']:
   h,off=hidden(part);stack=h.cuda().float().split(torch.diff(off).tolist());ans=[]
   for j in range(0,len(stack),64):
    v=stack[j:j+64];x=q.pad_sequence(v,batch_first=True)
    mask=torch.arange(x.size(1),device='cuda')[None,:]<torch.tensor(list(map(len,v)),device='cuda')[:,None]
    out=net.scan(x)[mask]@key.T;ans.append(out.cpu())
   np.save(C/(part+'_duet'+str(n)+'.npy'),torch.cat(ans).numpy())
if __name__=='__main__':fit();ev()
