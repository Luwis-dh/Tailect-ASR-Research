from qbe import *
from torch import nn
class Enc(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.mix=nn.Parameter(torch.tensor([0.,1.,0.]))
  self.net=nn.Sequential(nn.Linear(1024,512),nn.GELU(),nn.LayerNorm(512),nn.Dropout(.12))
  self.mid=nn.Conv1d(512,512,3,padding=1)
  self.norm=nn.LayerNorm(512)
  self.head=nn.Sequential(nn.Dropout(.17),nn.Linear(512,n))
 def front(self,x):
  z=F.layer_norm(x.float(),(1024,))
  x=(z*self.mix.softmax(0)[None,None,:,None]).sum(2)
  return self.net(x)
 def forward(self,x):
  y=self.front(x)
  return self.norm(y+F.gelu(self.mid(y.transpose(1,2)).transpose(1,2)))
def loadnet(epoch=7):
 d=torch.load(D/f'ctc{epoch}.pt',map_location='cpu',weights_only=True)
 m=Enc(len(d['chars']))
 m.load_state_dict(d['model'])
 return m.eval().cuda(),d['chars']
def training():
 ids=list(map(int,open(D/'train.ids')))
 a=items('train')
 ban=open(P/'banned.txt').read().split()
 assert not any(w in a[i][1] for i in ids for w in ban)
 xs=[]
 for j in range(0,len(ids),1024):xs.extend(data('train'+str(j)))
 assert len(ids)==len(xs)
 return xs,ids,[a[i][1] for i in ids]
def ctc():
 xs,ids,targets=training()
 chars='~'+''.join(sorted(set(''.join(targets))))
 lut={c:i for i,c in enumerate(chars)}
 labels=[torch.tensor([lut[c] for c in t]) for t in targets]
 torch.manual_seed(45)
 m=Enc(len(chars)).cuda()
 opt=torch.optim.AdamW(m.parameters(),fused=True)
 start=0
 if (D/'resume.pt').exists():
  d=torch.load(D/'resume.pt',weights_only=True)
  assert d['chars']==chars
  m.load_state_dict(d['model']);opt.load_state_dict(d['opt']);start=d['epoch']
 print('[START]',len(xs),len(chars))
 for ep in range(start,7):
  t0=time.time()
  rng=random.Random(45+ep);torch.manual_seed(45+ep)
  order=sorted(range(len(xs)),key=lambda i:len(xs[i])*rng.uniform(.85,1.15))
  groups=[]
  while order:
   n=min(150,4600//len(xs[order[-1]]))
   groups.append(order[-n:]);del order[-n:]
  rng.shuffle(groups)
  loss=0
  for j,g in enumerate(groups):
   x=pad_sequence([xs[i] for i in g],batch_first=True).cuda()
   y=torch.cat([labels[i] for i in g]).cuda()
   xl=torch.tensor([len(xs[i]) for i in g]);yl=torch.tensor([len(labels[i]) for i in g])
   opt.param_groups[0]['lr']=[.0017,.0014,.0011,.00085,.00055,.00035,.00018][ep]*min(1,(ep*100+j+1)/45)
   with torch.autocast('cuda',dtype=torch.bfloat16):z=m.head(m(x))
   err=F.ctc_loss(z.float().log_softmax(-1).transpose(0,1),y,xl,yl,zero_infinity=True)
   opt.zero_grad(set_to_none=True);err.backward()
   nn.utils.clip_grad_norm_(m.parameters(),4.);opt.step();loss+=err.detach()
  state=dict(epoch=ep+1,chars=chars,model=m.state_dict())
  save(state,D/f'ctc{ep+1}.pt')
  save(dict(**state,opt=opt.state_dict()),D/'resume.pt')
  print('[METRIC]',ep+1,round(float(loss)/len(groups),3),m.mix.detach().softmax(0).tolist(),round(time.time()-t0,2),torch.cuda.max_memory_allocated()//2**20)
 print('[DONE]')
@torch.inference_mode()
def transform(m,xs,raw=True):
 out=[]
 for j in range(0,len(xs),48):
  g=xs[j:j+48]
  z=pad_sequence(g,batch_first=True).cuda()
  if raw:z=z[:,:,[1,2,3]]
  y=m(z)
  out.extend(t[:len(x)].half().clone() for t,x in zip(y,g))
 return out
def align(logp,ids):
 # Numpy Viterbi for frame peaks, blank interleaved between characters.
 T=len(logp);n=len(ids)
 lab=np.zeros(2*n+1,dtype=np.int64);lab[1::2]=ids
 jump=np.r_[False,False,(lab[2:]!=0)&(lab[2:]!=lab[:-2])]
 score=np.full(len(lab),-1e9,dtype=np.float32);score[0]=0
 back=np.zeros((T,len(lab)),dtype=np.int8)
 for j,p in enumerate(logp):
  b=np.roll(score,1);b[0]=-1e9
  c=np.roll(score,2);c[~jump]=-1e9
  back[j]=(b>score).astype(np.int8)
  score=np.maximum(score,b);back[j,c>score]=2
  score=np.maximum(score,c)+p[lab]
 k=len(lab)-1-int(score[-2]>score[-1])
 if score[k]<-1e8:return []
 seq=[]
 for j in range(T-1,-1,-1):
  if k%2:seq.append((k//2,j,logp[j,lab[k]]))
  k-=back[j,k]
 peaks=[(-1e9,-1)]*n
 for i,t,p in seq:peaks[i]=max(peaks[i],(float(p),int(t)))
 return peaks
@torch.inference_mode()
def prepare():
 xs,ids,targets=training()
 m,chars=loadnet();lut={c:i for i,c in enumerate(chars)}
 from concurrent.futures import ProcessPoolExecutor
 start=time.time()
 for j in range(0,len(xs),1024):
  path=CACHE/f'peaks{j}.pt'
  if path.exists():continue
  yy=transform(m,xs[j:j+1024],False)
  pairs=[]
  for k in range(0,len(yy),48):
   g=yy[k:k+48]
   lp=m.head(pad_sequence(g,batch_first=True).float()).log_softmax(-1)
   for l,v in enumerate(g):
    t=targets[j+k+l]
    pairs.append((lp[l,:len(v),[lut[c] for c in '~'+t]].cpu().numpy(),np.arange(1,len(t)+1)))
  peaks=[align(p,seq) for p,seq in pairs]
  save(([y.cpu() for y in yy],peaks),path)
  print('[ALIGN]',j,round(time.time()-start,1))
 print('[DONE]')
if __name__=='__main__':
 torch.set_float32_matmul_precision('high')
 if 'train' in sys.argv:ctc()
 if 'align' in sys.argv:prepare()
