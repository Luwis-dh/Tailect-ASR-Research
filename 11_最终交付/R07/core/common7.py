"""R07 private training and comparison paths."""
from pathlib import Path
import torch,numpy as np,json,sys,time,random,os,hashlib,re
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent
O=R.parent/'R06'
C=Path('/dev/shm/r07')
G=R.parents[1]/'Tiantai_ASR_R03/guard51'
sys.path.insert(0,str(O/'word_asr'))
import cue_asr as q
from cue_asr import engine
from torch import nn
from torch.nn import functional as F
def rows(path):return [json.loads(s) for s in open(path)]
def save(x,p):
 tmp=p.with_suffix('.partial')
 torch.save(x,tmp);tmp.replace(p)
def orig():
 e=engine.Engine(G/'model')
 e.cfg['pauses']=False
 return e
def load(p,device='cpu'):
 return torch.load(p,weights_only=True,map_location=device)
def learnset():
 v=[z for z in rows(O/'learn.jsonl') if z['id'] not in {93063,98279,82597}]
 assert len(v)==15195
 return v
def panel(part):
 if part=='learn':return learnset()
 base=O if part in 'dev lock transfer general reserve short memory entries'.split() else R
 return rows(base/'panel'/(part+'.inputs.jsonl'))
def feature(part):
 v=panel(part);a=[]
 for j in range(0,len(v),512):
  ck=torch.load(C/(part+str(j)+'.pt'),weights_only=True,mmap=True)
  assert ck['ids']==[r['id'] for r in v[j:j+512]]
  a.extend(ck['x'])
 return v,a
def bank():return load(O/'tutor64.pt','cuda')
def norm(s):return ''.join(c.lower() for c in re.sub(r'\[[^\]]*\]|<[^>]*>','',s) if c.isalnum())
@torch.no_grad()
def cacher(parts):
 torch.set_num_threads(2)
 e=orig();m=q.loadstudent(e);b=bank()
 pool=ThreadPoolExecutor(5)
 for part in parts:
  t=time.time();va=panel(part);features=[]
  for j in range(0,len(va),512):
   out=C/f'{part}{j}.pt';g=va[j:j+512]
   if not out.exists():
    x=[]
    for kk in range(0,len(g),24):
     waves=list(pool.map(engine.read_audio,[v['audio'] for v in g[kk:kk+24]]))
     x.extend(q.encode(e.w,waves))
    save(dict(ids=[z['id'] for z in g],x=x),out)
   else:x=load(out)['x']
   if part!='learn':
    for l in range(0,len(x),32):
     xs=x[l:l+32]
     with torch.autocast('cuda',dtype=torch.bfloat16):h=m.ctc.hidden(torch.cat(xs).cuda())
     y,mask=q.pad(h.float().split(list(map(len,xs))))
     features.append((m.metric(y[mask])@b['bank'][0].T).cpu())
   print('[CACHE]',part,j,len(x),round(time.time()-t,1),torch.cuda.max_memory_allocated()//1048576)
  if features:
   lengths=[len(v) for v in feature(part)[1]]
   np.savez(C/(part+'.npz'),scores=torch.cat(features).numpy(),offsets=np.cumsum([0]+lengths),ids=np.array([str(v['id']) for v in va]),words=np.array(b['words']),keys=(b['bank'][0]@b['bank'][0].T).cpu().numpy(),cut=b['bank'][1].cpu().numpy(),sd=b['bank'][2].cpu().numpy())
  print('[DONE]',part)
if __name__=='__main__':cacher(sys.argv[1:])
