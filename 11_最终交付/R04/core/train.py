from feat import *
import torch.nn as nn,torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
class Net(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.front=nn.Sequential(nn.LayerNorm(1024),nn.Dropout(.15),nn.Linear(1024,512),nn.GELU(),nn.LayerNorm(512))
  self.conv=nn.Conv1d(512,512,3,padding=1)
  self.end=nn.Sequential(nn.LayerNorm(512),nn.Dropout(.2),nn.Linear(512,n))
 def forward(self,x):
  y=self.front(x)
  return self.end(y+F.gelu(self.conv(y.transpose(1,2)).transpose(1,2))).float()
def load(p):
 a=torch.load(D/p,map_location='cpu',weights_only=True)
 net=Net(len(a['chars']))
 net.load_state_dict(a['model'])
 return net.cuda().eval(),a['chars']
@torch.no_grad()
def decode(net,chars,x):
 a=net(x.float().cuda()[None])[0].softmax(-1)
 s,idx=a.max(-1)
 return collapse(chars,idx.tolist(),s.tolist())
def collapse(chars,idx,s):
 return [(chars[j],i,round(s[i],3)) for i,j in enumerate(idx) if j and (not i or idx[i-1]!=j)]
def train():
 torch.manual_seed(44)
 data=items('train')
 ids=list(map(int,open('runs/R02_audit/train.ids')))
 chars='~'+''.join(sorted(set(''.join(data[i][1] for i in ids))))
 lut={c:i for i,c in enumerate(chars)}
 print('[START]',len(ids),len(chars))
 v=items('validation')
 dev=list(map(int,open('runs/R03_partition/dev1.ids')))
 if not (D/'dev.pt').exists():
  w=old().w
  val={}
  for j in range(0,len(dev),32):
   g=dev[j:j+32]
   val.update(zip(g,[x.cpu() for x in features(w,[read(v[i][0]) for i in g])]))
  torch.save(val,D/'dev.pt')
  del w
 else:val=torch.load(D/'dev.pt',weights_only=True)
 feats={}
 for p in sorted(CACHE.glob('*.pt')):feats.update(torch.load(p,weights_only=True,mmap=True))
 assert set(feats)==set(ids)
 ids=[i for i in ids if len(feats[i])>=len(data[i][1])>0]
 label={i:torch.tensor([lut[c] for c in data[i][1]]) for i in ids}
 ids+=4*[i for i in ids if 'yubao' in data[i][2]]
 net=Net(len(chars)).cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
 start=0
 if (D/'resume.pt').exists():
  c=torch.load(D/'resume.pt',weights_only=True)
  net.load_state_dict(c['model']);opt.load_state_dict(c['opt']);start=c['epoch']
 for ep in range(start,7):
  now=time.time()
  torch.manual_seed(44+ep)
  rng=random.Random(44+ep)
  order=sorted(ids,key=lambda i:len(feats[i])*rng.uniform(.86,1.14))
  groups=[]
  while order:
   n=min(160,max(12,5500//len(feats[order[-1]])))
   groups.append(order[-n:]); del order[-n:]
  rng.shuffle(groups)
  net.train()
  total=0
  for step,g in enumerate(groups):
   x=pad_sequence([feats[i] for i in g],batch_first=True).cuda().float()
   y=torch.cat([label[i] for i in g]).cuda()
   xl=torch.tensor([len(feats[i]) for i in g]);yl=torch.tensor([len(label[i]) for i in g])
   opt.param_groups[0]['lr']=[.0015,.001,.0008,.0006,.0004,.00025,.00012][ep]*min(1,(ep*100+step+1)/80)
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):log=net(x)
   loss=F.ctc_loss(log.log_softmax(-1).transpose(0,1),y,xl,yl,zero_infinity=True)
   loss.backward()
   nn.utils.clip_grad_norm_(net.parameters(),3.)
   opt.step()
   total+=loss.detach()
   if step%400==0:print('[PROGRESS]',ep,step,len(groups),float(total)/(step+1),round(time.time()-now,1))
  net.eval()
  state=dict(epoch=ep+1,model=net.state_dict(),chars=chars)
  torch.save(state,D/f'ep{ep+1}.pt')
  torch.save(dict(**state,opt=opt.state_dict()),D/'resume.tmp')
  os.replace(D/'resume.tmp',D/'resume.pt')
  pred={i:''.join(z[0] for z in decode(net,chars,x)) for i,x in val.items()}
  json.dump(pred,open(D/f'dev{ep+1}.json','w'),ensure_ascii=False)
  print('[METRIC]',ep+1,round(float(total)/len(groups),3),sum(t==v[i][1] for i,t in pred.items()),sum(t==v[i][1] and 'yubao' in v[i][2] for i,t in pred.items()),round(time.time()-now,2),torch.cuda.max_memory_allocated()//2**20)
 print('[DONE]')
if __name__=='__main__':train()
