"""R08 frozen encoder readout. No text is fed to the encoder. Historical panels for diagnosis only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,os,time,json,hashlib
from collections import Counter,defaultdict
import numpy as np
import torch
import torch.nn.functional as F
R=Path(__file__).resolve().parents[1]
O=R.parent/'R06'
S=R.parent/'R07'
A=S/'auto'
C=Path(os.environ.get("MEM8","/dev/shm/r08"))
sys.path.insert(0,str(A))
import engine,nets
from fusion import Bridge
def rows(p):
 return [json.loads(line) for line in open(p,encoding='utf8') if line.strip()]
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(v,p):
 tmp=p.with_name(p.name+'.partial')
 torch.save(v,tmp);tmp.replace(p)
def load(p,d='cpu',mmap=False):return torch.load(p,weights_only=True,map_location=d,mmap=mmap)
def panel(part):
 if part=='learn':
  z=[t for t in rows(O/'learn.jsonl') if t['id'] not in (93063,98279,82597)]
  assert len(z)==15195 and len({t['id'] for t in z})==15195
  return z
 if part in ('coldref','coldoldref'):return rows(S/'panel'/f'{part[:-3]}.refs.jsonl')
 if part in 'dev lock reserve transfer general memory short entries'.split():return rows(O/'panel'/f'{part}.inputs.jsonl')
 if part in 'cold coldold foil fresh diag field stress'.split():return rows(S/'panel'/f'{part}.inputs.jsonl')
 if part.startswith('train') or part.startswith('aux'):return rows(R/'sets'/f'{part}.jsonl')
 raise ValueError(part)
def chunks(part,skip=0,stop=None):
 g=panel(part)
 for j in range(0,len(g),512):
  if j<skip or stop is not None and j>=stop:continue
  yield j,g[j:j+512],C/f'{part}{j}.pt'
def cache(part):
 a=[]
 for j,g,p in chunks(part):
  u=load(p,mmap=True)
  assert [z['id'] for z in g]==u['ids']
  a.extend(u['x'])
 return a
@torch.inference_mode()
def encode(w,xs):
 p=w.processor
 z=p.feature_extractor(xs,sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt',truncation=False)
 mask=z.attention_mask.cuda()
 n=mask.sum(1).long();lens=((n%100+7)//8+n//100*13).tolist()
 t=w.model.thinker;a=[]
 hooks=[t.audio_tower.layers[i-1].register_forward_hook(lambda _,args,out:a.append(out[0])) for i in [8,12,16,22]]
 try:y=t.get_audio_features(z.input_features.cuda().bfloat16(),mask)
 finally:
  for h in hooks:h.remove()
 u=torch.cat(a+[y],dim=-1)
 assert u.size(1)==6144 and u.size(0)==sum(lens)
 return u.cpu().split(lens)
def ctc(device='cuda'):
 z=load(A/'ctc7.pt');net=Bridge().eval();net.load_state_dict(z['net'])
 return net.to(device),z
def viterbi(em,y):
 T,L=em.shape;valid=np.zeros(L,bool);valid[3::2]=y[1:]!=y[:-1]
 cost=np.full((3,L+2),-1e8,np.float32);f=np.full(L,-1e8,np.float32);f[0]=0
 bp=np.empty((T,L),np.uint8)
 for i in range(T):
  cost[0,:L]=f;cost[1,1:L+1]=f;cost[2,2:]=f;cost[2,:L][~valid]=-1e8
  bp[i]=cost[:,:L].argmax(0)
  f=cost[:,:L].max(0)+em[i]
 pos=L-1-int(f[-2]>f[-1]);a=[-1]*len(y)
 for t in range(T-1,-1,-1):
  if pos%2==1:a[pos//2]=t
  pos-=int(bp[t,pos])
 return a if min(a)>=0 else None
def align(part):
 # Re-derive the R07 training time anchors. No recognition transcript in this routine.
 assert part=='learn' or part.startswith('train')
 h,ofs=hidden(part);v=load(A/'ctc7.pt');idx={c:k for k,c in enumerate(v['chars'])}
 w,b=v['head']['weight'],v['head']['bias'];data=[];occ=defaultdict(list);t=time.time()
 for i,z in enumerate(panel(part)):
  s=z['ref'];a=h[ofs[i]:ofs[i+1]].float();y=np.array([idx.get(c,0) for c in s],np.int64)
  if len(y)==0 or 0 in y:data.append(None);continue
  l=np.zeros(len(s)*2+1,np.int64);l[1::2]=y
  p=viterbi(F.linear(a,w[l],b[l]).numpy(),y);data.append(p)
  if not p or z.get('kind')=='word':continue
  for n in [2,3,4]:
   for j in range(len(p)-n+1):
    u=s[j:j+n]
    if min(map(ord,u))<0x4e00 or not 1<=p[j+n-1]-p[j]<=n*6:continue
    occ[u].append((i,p[j],p[j+n-1]))
 occ={w:u for w,u in occ.items() if len(set(i for i,a,b in u))>=2}
 print('[ALIGN]',part,len(data),sum(bool(x) for x in data),len(occ),sum(map(len,occ.values())),round(time.time()-t,2))
 save(dict(pos=data,occ=occ),C/('align.pt' if part=='learn' else part+'_align.pt'))
def hidden(part):
 d=np.load(C/(part+'_ctc.npz'));return torch.from_numpy(d['h']),d['offsets'].tolist()
@torch.inference_mode()
def run(parts):
 torch.set_num_threads(2);e=engine.Engine(A/'model');net,v=ctc()
 pool=ThreadPoolExecutor(4);C.mkdir(exist_ok=True,parents=True)
 for part in parts:
  t=time.time();hs=[];lens=[];ids=[];tot=0
  for j,group,p in chunks(part):
   a=[row['id'] for row in group];ids+=a
   if p.exists():
    pack=load(p,mmap=True)
    assert pack['ids']==a and pack['layers']==[8,12,16,22,-1]
    xs=pack['x']
   else:
    xs=[]
    for k in range(0,len(group),24):
     waves=list(pool.map(engine.read_audio,[z['audio'] for z in group[k:k+24]]))
     xs.extend(encode(e.w,waves))
    need=sum(len(x)*12288 for x in xs)
    if os.statvfs(C).f_bavail*os.statvfs(C).f_frsize < need+(2<<30):raise RuntimeError('shm reserve')
    save(dict(ids=a,x=xs,layers=[8,12,16,22,-1]),p)
   tot+=p.stat().st_size
   for k in range(0,len(xs),64):
    xx=torch.cat([x[:,2048:] for x in xs[k:k+64]]).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):h=net.hidden(xx)
    hs.append(h.cpu().half())
   lens.extend(map(len,xs))
   print('[PROGRESS]',part,j,len(xs),round(time.time()-t,1),'sec',tot//1048576,'MiB','gpu',torch.cuda.max_memory_allocated()//1048576)
  p=C/(part+'_ctc.npz');tmp=C/(part+'_ctc.tmp.npz')
  np.savez(tmp,h=torch.cat(hs).numpy(),offsets=np.cumsum([0]+lens),ids=np.array(list(map(str,ids))))
  tmp.replace(p)
  print('[DONE]',part,len(ids),sum(lens),tot,p.stat().st_size)
 pool.shutdown()
if __name__=='__main__':
 if sys.argv[1]=='align':
  torch.set_num_threads(2)
  for part in sys.argv[2:]:align(part)
 else:run(sys.argv[1:])

