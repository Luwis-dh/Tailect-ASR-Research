from train import *
from vote import dictionary
class Spot(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.m=nn.Sequential(nn.LayerNorm(1024),nn.Dropout(.2),nn.Linear(1024,384),nn.GELU(),nn.LayerNorm(384),nn.Dropout(.15),nn.Linear(384,n))
 def forward(self,x):return self.m(x).float()
def loadspot():
 d=torch.load(D/'spot.pt',map_location='cpu',weights_only=True)
 m=Spot(len(d['words']))
 m.load_state_dict(d['model'])
 return m.cuda().eval(),d['words']
def trainspot():
 torch.manual_seed(85)
 data=items('train')
 ids=list(map(int,open('runs/R02_audit/train.ids')))
 feats={}
 for p in sorted(CACHE.glob('*.pt')):feats.update(torch.load(p,weights_only=True,mmap=True))
 assert set(feats)==set(ids)
 words=sorted(dictionary()|set('青饼 青麻糍 青饺 天台黄茶 烧晚饭 麦饼 女儿 生活费 普通话 糯米 稀饭 饺子 昨天 明天'.split()))
 lut={w:i for i,w in enumerate(words)}
 def label(t):return set(lut[t[j:j+k]] for k in range(2,7) for j in range(len(t)-k+1) if t[j:j+k] in lut)
 labs={i:label(data[i][1]) for i in ids}
 extra=[i for i in ids if labs[i]]
 print('[START]',len(words),len(extra))
 v=items('validation')
 dev=torch.load(D/'dev.pt',weights_only=True)
 m=Spot(len(words)).cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.002,fused=True)
 for ep in range(6):
  now=time.time()
  rng=random.Random(85+ep)
  order=sorted(extra+rng.sample(ids,23000)+[i for i in extra if 'yubao' in data[i][2]]*3,key=lambda i:len(feats[i])*rng.uniform(.8,1.2))
  batches=[]
  while order:
   n=min(200,max(16,7800//len(feats[order[-1]])))
   batches.append(order[-n:]);del order[-n:]
  rng.shuffle(batches)
  m.train()
  total=0
  for j,g in enumerate(batches):
   x=pad_sequence([feats[i] for i in g],batch_first=True).cuda().float()
   n=torch.tensor([len(feats[i]) for i in g],device='cuda')
   y=np.zeros((len(g),len(words)),dtype=np.float32)
   for k,i in enumerate(g):y[k,list(labs[i])]=1
   y=torch.from_numpy(y).cuda()
   opt.param_groups[0]['lr']=[.002,.0015,.001,.0007,.0004,.0002][ep]
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):z=m(x)
   log=z.masked_fill((torch.arange(z.shape[1],device='cuda')[None]>=n[:,None])[...,None],-100).amax(1)
   loss=(F.binary_cross_entropy_with_logits(log,y,reduction='none')*(y*7+1)).sum()/len(g)
   loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
   total+=loss.detach()
  m.eval()
  torch.save(dict(words=words,model=m.state_dict(),epoch=ep+1),D/'spot.tmp')
  os.replace(D/'spot.tmp',D/'spot.pt')
  with torch.no_grad():
   zz={i:m(x[None].cuda().float())[0].amax(0).sigmoid().cpu() for i,x in dev.items() if i!=637 and 'yubao' not in v[i][2]}
   ref={(i,k) for i in zz for k in label(v[i][1])}
   print('[METRIC]',ep,round(float(total)/len(batches),3),len(ref),round(time.time()-now,1))
   for th in (.5,.85,.97):
    hits={(i,k) for i,x in zz.items() for k in (x>=th).nonzero().flatten().tolist()}
    print(th,len(hits),len(hits&ref))
 print('[DONE]')
if __name__=='__main__':trainspot()
