"""Learn to point from a generation step to a same-word reference in another recording.
Decoder uses only the causal prefix. No forced text in ordinary recognition.
"""
from duet7 import *
from collections import Counter
LAY=[8,15,21]
class Pointer(nn.Module):
 def __init__(self):
  super().__init__()
  self.pre=nn.ModuleList([nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,192)) for k in LAY])
  self.body=nn.Sequential(nn.LayerNorm(576),nn.GELU(),nn.Dropout(.17),nn.Linear(576,384),nn.LayerNorm(384),nn.GELU(),nn.Linear(384,192))
  self.skip=nn.Linear(576,192,bias=False)
 def forward(self,h):
  x=torch.cat([m(v.float()) for m,v in zip(self.pre,h)],-1)
  return F.normalize(self.body(x)+self.skip(x),dim=-1)
def dual():
 m=Duet().cuda()
 m.load_state_dict(load(R/'duet2000.pt')['net'])
 return m.eval().requires_grad_(False)
def examples(g,sta,al):
 text=sta['chars'];keys=defaultdict(list);clips={};p=0;miss=0;solo=set(json.load(open(O/'solo.json')))
 for i,(v,z) in enumerate(zip(sta['tokens'],g)):
  s=z['ref'];u=''.join(norm(text[k]) for k in v[:-1])
  if z['kind']=='word':
   if s not in solo:clips[s]=i
   p+=len(v);continue
  if u!=s or al['pos'][i] is None:
   miss+=1;p+=len(v);continue
  j=0
  for k in v[:-1]:
   w=norm(text[k])
   if w and all(ord(c)>=0x4e00 for c in w):
    for l in [2,3]:
     t=s[j:j+l]
     if len(t)==l and t in al['occ']:keys[t].append((p,i,len(w)==l))
   p+=1;j+=len(w)
  p+=1
 assert not solo.intersection(keys)
 print('keys',len(keys),sum(map(len,keys.values())),miss)
 return keys,clips
def targets(g,off,sta,al):
 keys,clips=examples(g,sta,al);records=[];spans=[];terms=[];real=[];c=Counter()
 for w,toks in keys.items():
  vs=[(off[i]+a-1,off[i]+b+1,off[i],off[i+1]-1,i) for i,a,b in al['occ'][w]]
  r=None
  if w in clips:
   i=clips[w];a,b=q.wordrange(engine.read_audio(g[i]['audio']));end=off[i+1]-1
   r=(min(end,off[i]+int(13*a/16000)),min(end,off[i]+round(b*13/16000)-1),off[i],end,i)
  terms.append(w)
  if r is not None:real.append(len(terms)-1)
  records.append(toks);spans.append((vs,r))
 return records,spans,terms,real
def fit():
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high');torch.manual_seed(702)
 g=learnset();h,off=hidden('learn');h=h.cuda();states=load(C/'learn.states');al=load(C/'align.pt')
 records,spans,terms,real=targets(g,off.tolist(),states,al);print('isolated',len(real))
 common=[k for k,v in enumerate(records) if any(x[-1] for x in v)]
 print('whole tokens',len(common))
 model=Pointer().cuda();d=dual();opt=torch.optim.AdamW(model.parameters(),lr=.0006,fused=True)
 states=states['states'][:,:3].contiguous().cuda()
 start=0;N=2000;tic=time.time()
 if (R/'ptr.resume').exists():
  ck=load(R/'ptr.resume');start=ck['step'];model.load_state_dict(ck['net']);opt.load_state_dict(ck['opt'])
 for j in range(start,N):
  rng=random.Random(873001+j);torch.manual_seed(873001+j)
  a=rng.sample(real,30 if j%3==0 else 0)
  ks=list(dict.fromkeys(a+rng.sample(common,80)+rng.sample(range(len(terms)),440)))[:384]
  ids=[];ann=[]
  for k in ks:
   pos,i,full=rng.choice(records[k]);v,r=spans[k]
   z=r if k in a else rng.choice(v)
   if z[-1]==i:z=next(u for u in v if u[-1]!=i)
   ids.append(pos);ann.append(z[:4])
  q0=sample(h,ann,'support')
  view=states[ids]
  with torch.autocast('cuda',dtype=torch.bfloat16):
   ref=d(q0)
   u=model(view.unbind(1));s=(u@ref.T).float()*24
  y=torch.arange(len(ks),device='cuda')
  ce=F.cross_entropy(s,y)+.5*F.cross_entropy(s.T,y)
  opt.zero_grad(set_to_none=True);ce.backward();nn.utils.clip_grad_norm_(model.parameters(),1.5)
  opt.param_groups[0]['lr']=.00065*min(1,(j+1)/40)*(.1+.9*.5*(1+math.cos(math.pi*j/N)))
  opt.step()
  if j in [0,99,499,999,1499,N-1]:
   print('ptr',j+1,float(ce.detach()),float((s.argmax(1)==y).float().mean()),time.time()-tic)
   save(dict(step=j+1,net=model.state_dict(),opt=opt.state_dict()),R/'ptr.resume')
   save(dict(net=model.state_dict()),R/f'ptr{j+1}.pt')
@torch.no_grad()
def scores():
 s,ids=refbank();keys=dual()(s)
 for p in ['dev','lock','diag']:
  st=load(C/(p+'.states'));lens=list(map(len,st['tokens']));offset=np.cumsum([0]+lens)
  for it in [100,500,1000,1500,2000]:
   model=Pointer().cuda()
   model.load_state_dict(load(R/f'ptr{it}.pt')['net']);model.eval()
   mat=torch.cat([model(x[:,:3].cuda().unbind(1))@keys.T for x in st['states'].split(1024)])
   np.savez(C/(p+'_ptr'+str(it)+'.npz'),val=mat.cpu().numpy(),ofs=offset)
  b=load(C/(p+'_trace.pt'))
  print('consistency check',p,float((st['top'][-1]==0).float().mean()))
if __name__=='__main__':fit();scores()
