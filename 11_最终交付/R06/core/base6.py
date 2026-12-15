from data6 import *
sys.path.insert(0,str(D/'rival'))
import fuse6
def mid():
 return fuse6.build('mid50')
def midcache(e):
 g,x=data()
 pool=ThreadPoolExecutor(5)
 tic=time.time();feats=[]
 for j in range(0,len(g),512):
  p=C/f'mid{j}.pt'
  if not p.exists():
   group=g[j:j+512];out=[]
   for k in range(0,len(group),32):
    out.extend(encode(e.w,list(pool.map(engine.read_audio,[r['audio'] for r in group[k:k+32]]))))
   save(out,p);print('[MID]',j,round(time.time()-tic,1))
  feats.extend(torch.load(p,map_location='cpu',mmap=True,weights_only=True))
 assert len(feats)==len(g)
 return g,feats
if __name__=='__main__':
 from bench import evaluate
 e=mid()
 for part in ('short','memory'):evaluate(e,'mid50',part)
 midcache(e)
