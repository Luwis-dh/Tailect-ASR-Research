"""Teacher-free from-prompt episodes on real acoustic excerpts.
Each enrollment is cut from one training utterance then independently re-encoded.
A second person saying that sequence in a different script supplies a positive.
"""
from crop8 import *
from terms8 import resample
from functools import lru_cache
def mkplan(name,n,seed):
 g,_=fitdata(name);v=anchors(name)
 rng=random.Random(seed)
 stock=defaultdict(list)
 for w,locs in v['pairs'].items():
  if not 2<=len(w)<=5:continue
  ids=[(i,j) for i,j in locs if g[i]['group'] is not None and 0<v['pos'][i][j+len(w)-1]-v['pos'][i][j]<min(len(w)*6,18)]
  if len({g[i]['group'] for i,j in ids})<2 or len({g[i]['ref'] for i,j in ids})<2:continue
  rng.shuffle(ids)
  for i,j in ids[:5]:
   opposite=[(k,t) for k,t in ids if g[i]['group']!=g[k]['group'] and g[i]['ref']!=g[k]['ref']]
   if not opposite:continue
   k,t=opposite[0]
   assert g[k]['ref'][t:t+len(w)]==w
   stock[len(w)].append((i,j,k,t,w,0))
   if len(opposite)>3 and rng.random()<.50:
    l,u=opposite[1];stock[len(w)].append((l,u,i,j,w,1))
   break
 extras=[];main=[]
 for num,ratio in [(2,.42),(3,.33),(4,.19),(5,.06)]:
  rng.shuffle(stock[num]);limit=round(ratio*n);main+=stock[num][:limit];extras+=stock[num][limit:]
 rng.shuffle(extras);plan=main+extras[:n-len(main)]
 rng.shuffle(plan)
 print('[PLAN]',name,len(plan),len({t[4] for t in plan}),'words',Counter(len(t[4]) for t in plan),'eligible',dict((k,len(z)) for k,z in stock.items()))
 return g,v['pos'],plan
def synthesize(row,idx,pos,rec,source):
 # 50% direct clips, 50% controlled boundary/pause/speed perturbation. Never labeled natural validation.
 i,j,k,t,w,repeat=row
 rng=random.Random(822203790+idx)
 x=source(rec['audio'])
 a,b=bounds8(pos,j,j+len(w),len(x)*13/16000)
 aug=rng.random()<.5
 if aug:
  a+=rng.uniform(-1.5,.5);b+=rng.uniform(-.5,1.5)
 l=max(0,int(a*16000/13));r=min(len(x),max(l+3200,round(b*16000/13)))
 clip=x[l:r].copy()
 if aug:
  import soxr
  if rng.random()<.67:
   ratio=rng.uniform(.89,1.11)
   clip=soxr.resample(clip,16000,round(16000*ratio))
  clip=np.pad(clip,(rng.randint(280,4500),rng.randint(550,5000)))
 if len(clip)<3200:clip=np.pad(clip,(0,3200-len(clip)))
 assert np.isfinite(clip).all()
 return clip,(l,r,aug)
@torch.inference_mode()
def extract_ref(e,model,waves):
 x=encode(e.w,waves);lengths=list(map(len,x))
 u=q8(torch.cat(x).cuda()).split(lengths)
 xx,m=padint(u)
 with torch.autocast('cuda',dtype=torch.bfloat16):h=model(xx,m)
 refs=[]
 for z,n,y in zip(h,lengths,waves):
  a,b=span(y,z[:n])
  refs.append(resample(z[a:b],16))
 return torch.stack(refs).half().cpu()
def outpath(name,n,seed):return C/f'support.{name}.{n}.{seed}.pt'
def record(name,n,seed):
 torch.set_num_threads(2);tic=time.time()
 g,p,plan=mkplan(name,n,seed)
 out=outpath(name,n,seed)
 base_sha=digest(D/(name+'.pt'))
 e=engine.Engine(Q);net,_,_=getctc(name)
 pool=ThreadPoolExecutor(4)
 @lru_cache(maxsize=50)
 def source(path):return engine.read_audio(path)
 s=[];history=[]
 for j in range(0,len(plan),2048):
  rows=plan[j:j+2048];f=C/(out.name+str(j))
  if f.exists():
   z=load(f,mmap=True);assert z['plan']==rows and z['digest']==base_sha
  else:
   def get(i):
    row=plan[i];return synthesize(row,i,p[row[0]],g[row[0]],source)
   wave,info=zip(*pool.map(get,range(j,j+len(rows))))
   pieces=[extract_ref(e,net,list(wave[k:k+56])) for k in range(0,len(wave),56)]
   z=dict(plan=rows,refs=torch.cat(pieces),info=info,digest=base_sha)
   save(z,f)
  s.append(z['refs']);history.extend(z['info'])
  print('[PROGRESS]',j,len(rows),round(time.time()-tic,2),'MiB',torch.cuda.max_memory_allocated()//1048576)
 pool.shutdown()
 save(dict(plan=plan,refs=torch.cat(s),info=history,seed=seed,digest=base_sha),out)
 print('[OUTPUT]',len(plan),sum(z[2] for z in history),'aug',out.stat().st_size,round(time.time()-tic,1))
if __name__=='__main__':record(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

