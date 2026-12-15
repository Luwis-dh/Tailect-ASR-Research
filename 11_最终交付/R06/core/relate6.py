"""Learn a shared acoustic metric from isolated versus embedded training pairs.
No string embeddings, no dictionary-ID features, no exposure to validation audio.
Uses the V5.1 cache. Not deployed in the frozen candidate.
"""
from episode import *
from torch.nn.utils.rnn import pad_sequence
import collections
def pool(x):
 # Combine word-level and frame-level clues. Windows ~0.5 seconds apart from stream boundaries.
 return F.avg_pool1d(x.transpose(1,2),7,stride=1,padding=3,count_include_pad=False).transpose(1,2)
class Relate(nn.Module):
 def __init__(self,n=384):
  super().__init__()
  self.net=nn.Sequential(nn.Linear(n,n),nn.LayerNorm(n),nn.GELU(),nn.Dropout(.11),nn.Linear(n,192))
  self.adapter=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,192,bias=False))
  self.rate=nn.Parameter(torch.tensor(0.))
 def forward(self,x):
  return F.normalize(self.net(x)+self.adapter(x),dim=-1)
def bare():
 t=Bridge();t.load_state_dict(torch.load(D/'ctc7.pt',map_location='cpu',weights_only=True)['net'])
 return t.cuda().eval().requires_grad_(False)
@torch.no_grad()
def extract(t,x):
 out=[]
 for j in range(0,len(x),180):
  xx=x[j:j+180]
  with torch.autocast('cuda',dtype=torch.bfloat16):v=t.hidden(torch.cat(xx).cuda())
  out.extend(v.float().split([len(z) for z in xx]))
 return out
def examples(g,h):
 q={z['ref']:i for i,z in enumerate(g) if z['kind']=='word' and len(z['ref'])>1}
 solo=sorted(json.load(open(D/'solo.json')))
 assert set(solo)<=set(q)
 candidate=[i for i,z in enumerate(g) if z['kind']!='word' and len(z['ref'])>=3]
 aligned=collections.defaultdict(list)
 for i in candidate:
  for w in q:
   if w in g[i]['ref']:aligned[w].append(i)
 train=sorted(aligned)
 assert not set(train)&set(solo)
 def support(w):
  i=q[w];a,b=wordrange(engine.read_audio(g[i]['audio']))
  v=h[i][int(a*13/16000):max(int(a*13/16000)+1,round(b*13/16000))]
  if not len(v):v=h[i]
  return v.mean(0)
 s=torch.stack([support(w) for w in train+solo])
 print('aligned',len(train),sum(map(len,aligned.values())),len(solo))
 return train,solo,aligned,s
def pad(h):
 t=pad_sequence(h,batch_first=True)
 m=torch.arange(t.size(1),device='cuda')[None,:]<torch.tensor([len(v) for v in h],device='cuda')[:,None]
 return pool(t),m
def trainnet(train,aligned,g,h,s):
 torch.manual_seed(63201)
 m=Relate().cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.03,fused=True)
 # The 64 held words do not provide positive OR negative keys.
 key=s[:len(train)]
 names={w:i for i,w in enumerate(train)}
 refs={i:{names[w] for w in train if w in g[i]['ref']} for i in {i for x in aligned.values() for i in x}}
 tic=time.time()
 path=D/'relate.resume'
 start=0
 if path.exists():
  cp=torch.load(path,weights_only=True,map_location='cpu')
  start=cp['step'];m.load_state_dict(cp['net']);opt.load_state_dict(cp['opt'])
 for j in range(start,900):
  rng=random.Random(63201+j);torch.manual_seed(63201+j)
  letters=rng.sample(train,60)
  ix=[rng.choice(aligned[w]) for w in letters]
  values,mask=pad([h[i] for i in ix])
  targets=torch.tensor([names[w] for w in letters],device='cuda')
  labels=torch.tensor([[int(k in refs[i]) for k in range(len(train))] for i in ix],device='cuda')
  # Multiple-instance alignment. At least one local section must support the word.
  logits=(m(values)@m(key).T).masked_fill(~mask[:,:,None],-2).amax(1)*24
  valid=(labels==0).scatter_(1,targets[:,None],True)
  loss1=F.cross_entropy(logits.masked_fill(~valid,-100),targets)
  logits2=logits[:,targets];correct=(labels[:,targets]>0)
  loss2=(logits2.logsumexp(0)-logits2.diag()).mean()
  loss=loss1+.5*loss2
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=.001*(.1+.9*(1+math.cos(math.pi*j/900))*.5)
  nn.utils.clip_grad_norm_(m.parameters(),3.);opt.step()
  if j in (0,49,199,499,899):
   print('[REL]',j+1,round(float(loss.detach()),4),round((logits.argmax(1)==targets).float().mean().item(),4),round(time.time()-tic,2))
   save(dict(step=j+1,net=m.state_dict(),opt=opt.state_dict()),path)
   save(dict(step=j+1,net=m.state_dict()),D/f'relate{j+1}.pt')
 return m.eval()
@torch.no_grad()
def represent(e,t,part):
 g=rows(P/(part+'.gold.jsonl'));inputs=rows(P/(part+'.inputs.jsonl'))
 assert [a['id'] for a in g]==[a['id'] for a in inputs]
 out=[]
 for j in range(0,len(g),24):
  x=encode(e.w,[engine.read_audio(z['audio']) for z in inputs[j:j+24]])
  out.extend(extract(t,x))
 return g,out
def report(words,g,v):
 # No transcript input. Literal lexical diagnostic only, no polysemy adjudication.
 y=np.array([[w in z['ref'] for w in words] for z in g])
 ranks=v.argsort(1)[:,::-1].argsort(1)[y]+1
 one=np.argsort(-v,axis=0)
 recall=y[one,np.arange(len(words))].astype(int)
 c=recall.cumsum(0)
 ap=(c/(np.arange(len(g))[:,None]+1)*recall).sum(0)/np.maximum(1,c[-1])
 return dict(n=int(y.sum()),words=int((c[-1]>0).sum()),top1=int((ranks==1).sum()),top5=int((ranks<=5).sum()),med=float(np.median(ranks)),retrieve3=int((c[2]>0).sum()),MAP=round(float(np.mean(ap[c[-1]>0])),5))
@torch.no_grad()
def test(e,t,m,s,solo,part):
 g,h=represent(e,t,part);a,mask=pad(h)
 out={}
 for label,net in [('ctc',lambda x:F.normalize(x,dim=-1)),('early',None),('trained',m)]:
  if net is None:
   net=Relate().cuda();net.load_state_dict(torch.load(D/'relate50.pt',weights_only=True)['net']);net.eval()
  v=(net(a)@net(s[-len(solo):]).T).masked_fill(~mask[:,:,None],-2).amax(1).cpu().numpy()
  out[label]=report(solo,g,v);print(part,label,out[label])
  np.save(D/f'{part}.{label}.npy',v)
 (D/f'{part}.relate.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
 g,x=data();t=bare();h=extract(t,x)
 train,solo,aligned,s=examples(g,h)
 m=trainnet(train,aligned,g,h,s)
 e=old()
 for part in ['dev','lock','transfer']:test(e,t,m,s,solo,part)
 print('[DONE]')
