from base6 import *
from lexical import *
from learn6 import batch
from episode import wordrange
import math
@torch.no_grad()
def init(net,g,x,word):
 r=random.Random(628)
 idx=r.sample([i for i,v in enumerate(g) if v['kind'] in ('phone','general','withword')],400)
 bg=torch.cat([x[i] for i in idx]).cuda().float()
 net.mu.copy_(bg[:,:2048].mean(0));net.sd.copy_(bg[:,:2048].std(0).clamp_min(.001))
 spans=[]
 for i in word:
  a,b=wordrange(engine.read_audio(g[i]['audio']))
  a=max(0,int(13*a/16000));b=min(len(x[i]),round(13*b/16000))
  if b-a<3:a=0;b=len(x[i])
  spans.append((a,b))
 keys=[]
 for i,(a,b) in zip(word,spans):
  xx=net.proj(x[i][a:b].cuda())
  keys.append(F.normalize(F.adaptive_avg_pool1d(xx.T,3).T))
 net.keys.copy_(torch.cat(keys))
 neg=torch.cat([net.similarity(z) for z in bg.split(1024)])
 pos=[]
 for i,(a,b) in zip(word,spans):
  v=net.similarity(x[i][a:b].cuda())[:,len(pos)]
  pos.append(v.median())
 pos=torch.stack(pos)
 hi=neg.quantile(.9995,dim=0)
 # On a generic frame require a margin over the high false-response tail.
 net.cut.copy_(hi+.14)
 print('keys',len(word),float(pos.mean()),float(hi.mean()),float(net(bg[:1000])[1].mean()),float((pos>net.cut).float().mean()))
def learn(e,g,x):
 torch.set_num_threads(2);torch.manual_seed(628)
 word=[i for i,v in enumerate(g) if v['kind']=='word']
 keys=[g[i]['id'] for i in word]
 net=Lexical(len(word)).cuda()
 init(net,g,x,word)
 t=e.w.model.thinker;t.requires_grad_(False)
 tok=e.w.processor.tokenizer
 labels=[tok.encode(r['text'],add_special_tokens=False)+[151645] for r in g]
 sentences=[i for i in range(len(g)) if g[i]['kind']!='word']
 more=[i for i in sentences if g[i]['kind'] in ('yubao','native','withword')]
 opt=torch.optim.AdamW([{'params':[net.value],'scale':12.},{'params':[p for k,p in net.named_parameters() if k!='value'],'scale':1.}],fused=True)
 steps=400
 tic=time.time();start=0
 path=D/'lex.resume'
 if path.exists():
  cp=torch.load(path,map_location='cpu',weights_only=True)
  net.load_state_dict(cp['net']);opt.load_state_dict(cp['opt']);start=cp['step']
 for j in range(start,steps):
  rng=random.Random(6280+j);torch.manual_seed(6280+j)
  if j%2==0:ix=rng.sample(word,28)
  else:
   cand=rng.sample(more if j%4==1 else sentences,220)
   ix=sorted(cand,key=lambda i:abs(len(x[i])-len(x[cand[0]])))[:min(26,1790//(len(x[cand[0]])+40))]
  with torch.autocast('cuda',dtype=torch.bfloat16):
   logits,labs,z=batch(t,[x[i] for i in ix],[labels[i] for i in ix],net)
  ce=F.cross_entropy(logits,labs)
  reg=z.float().square().mean()/.0004
  loss=ce+reg*(.14 if j%2==0 else 2.5)
  for pg in opt.param_groups:pg['lr']=.0018*pg['scale']*(.15+.85*(1+math.cos(math.pi*j/steps))/2)*min(1.,(j+1)/16)
  opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  if j%80 in (0,1) or j+1==steps:print('[STEP]',j+1,float(ce.detach()),float(reg.detach()),round(time.time()-tic,1),torch.cuda.max_memory_allocated()//2**20)
  if j+1 in [80,200,400]:
   state=dict(net=net.state_dict(),step=j+1,ids=keys,base='mid50')
   save(state,D/f'lex{j+1}.pt')
   save(dict(**state,opt=opt.state_dict()),path)
  del logits,ce,loss
if __name__=='__main__':
 from bench import evaluate
 e=mid()
 learn(e,*midcache(e))
 b=WordDialect(e,D/'lex400.pt').install()
 for part in ['memory','short','dev']:evaluate(e,'lex400',part,b)
 print('[DONE]')
