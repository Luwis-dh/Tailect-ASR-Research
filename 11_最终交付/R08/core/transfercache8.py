"""Re-encode the unused training strings and prepare acoustic-only calibration."""
from transfer8 import *
from unit8 import Project
from unitcache8 import SUPPORT,QUERY,storage,trim
from ear8 import Encoder,encode8
@torch.inference_mode()
def extract(p,net,xs):
 # Both views receive the same scaled raw features.
 q=encode8(net.w,xs)
 u=p(torch.cat(q)).split([len(z) for z in q])
 cols=nn.utils.rnn.pad_sequence(q,batch_first=True)
 m=spanmask(torch.tensor(list(map(len,q)),device='cuda'),cols.size(1))
 with torch.autocast('cuda',dtype=torch.bfloat16):h=net.hear(cols.bfloat16()/16.,m)
 return (torch.stack([trim(t[:len(v)],x) for t,v,x in zip(h,q,xs)]).half().cpu(),
        torch.stack([trim(t,x) for t,x in zip(u,xs)]).cpu())
@torch.inference_mode()
def run():
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.34)
 tic=time.monotonic()
 plan=load(PLAN8);a=anchors('hearB')
 p=Project();e=Encoder()
 assert a['digest']==plan['spec']['base'] and p.sha==plan['spec']['pca']
 state,g,ix=getfit('hearB')
 assert state['ids_sha']==p.keys and not EXAMPLES8.exists()
 short=sorted({i for b in plan['banks'] for i,(kind,j) in b['items'] if kind=='isolated'})
 assert all(g[i]['kind']=='word' for i in short)
 other=plan['ordinary'];n=len(other)
 @lru_cache(maxsize=50)
 def src(f):return engine.read_audio(f)
 def wave(i):
  if i>=n:return src(g[short[i-n]]['audio'])
  item=other[i];k=item[0]
  return synthesize(item,100000+i,a['pos'][k],g[k],src)[0]
 vals=[];u=[]
 with ThreadPoolExecutor(4) as pool:
  for j in range(0,n+len(short),896):
   xs=list(pool.map(wave,range(j,min(n+len(short),j+896))))
   for t in range(0,len(xs),48):
    h,z=extract(p,e,xs[t:t+48]);vals.append(h);u.append(z)
   print('[NEW]',j,len(xs),round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
 output=dict(short=short,n=n,state=plan['spec'],plan=digest(PLAN8),h=torch.cat(vals),u=torch.cat(u),program=digest(Path(__file__)))
 storage(len(output['h'])*16*(384*2+640))
 save(output,EXAMPLES8)
 print('[END]',n,len(short),digest(EXAMPLES8),round(time.monotonic()-tic,2))
if __name__=='__main__':run()

