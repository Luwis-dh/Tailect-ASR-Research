"""Re-encode training examples before the CTC bottleneck. Clean scopes only."""
from unit8 import *
from dialogue8 import out
from cropset8 import outpath,synthesize,anchors,resample
from ear8 import encode8,acoustic_model
from functools import lru_cache
QUERY=C/'unit8-queries.pt'; SUPPORT=C/'unit8-refs.pt'
def storage(n):
 free=os.statvfs(C).f_frsize*os.statvfs(C).f_bavail
 if free<n+(3<<30):raise RuntimeError("keep 3GiB temporary reserve")
@torch.inference_mode()
def traininputs(p):
 tic=time.perf_counter()
 state,g,ix=getfit('hearB')
 assert state['ids_sha']==p.keys
 if QUERY.is_file():
  u=load(QUERY,mmap=True)
  assert u['ids']==p.keys and u['pca']==p.sha
  print('[FOUND]',len(u['x']))
  return
 pieces=[];lens=[];order=[]
 for group,index in ix:
  keep=set(index)
  for j,records,f in qchunks(group):
   z=load(f,mmap=True);assert z['ids']==[s['id'] for s in records]
   a=p(z['x'].cuda()).cpu()
   for offset,v in enumerate(a.split(z['lengths'])):
    if j+offset not in keep:continue
    pieces.append(v);lens.append(len(v));order.append(z['ids'][offset])
 assert order==[s['id'] for s in g]
 x=torch.cat(pieces)
 storage(x.numel())
 save(dict(x=x,lens=lens,pca=p.sha,ids=state['ids_sha']),QUERY)
 print('[TAPE]',x.size(),round(time.perf_counter()-tic,2),digest(QUERY))
def trim(x,y):
 a,b=span(y,x)
 return resample(x[a:b],16)
@torch.inference_mode()
def batch(p,w,waves):
 q=encode8(w,waves)
 a=p(torch.cat(q)).split([len(x) for x in q])
 return torch.stack([trim(z,v) for z,v in zip(a,waves)]).cpu()
@torch.inference_mode()
def enrollment(p):
 if SUPPORT.is_file():
  u=load(SUPPORT,mmap=True)
  assert u['ids']==p.keys and u['pca']==p.sha
  return
 tic=time.perf_counter()
 state,g,ix=getfit('hearB')
 assert state['ids_sha']==p.keys
 s=load(outpath('hearB',90000,817),mmap=True)
 a=anchors('hearB')['pos'];d=load(out('hearB'),mmap=True)
 assert d['checksum']==s['digest']==digest(D/'hearB.pt')
 w=acoustic_model()
 @lru_cache(maxsize=56)
 def sound(f):return engine.read_audio(f)
 def piece(i):
  row=s['plan'][i]
  y,meta=synthesize(row,i,a[row[0]],g[row[0]],sound)
  assert meta==s['info'][i]
  return y
 def short(i):
  j=d['supports'][i]
  return sound(g[j]['audio'])
 accum=[];path=C/'u8parts';path.mkdir(exist_ok=True)
 with ThreadPoolExecutor(4) as pool:
  for label,n,fn in [('crop',len(s['plan']),piece),('short',len(d['supports']),short)]:
   for i in range(0,n,4096):
    file=path/(label+str(i)+'.pt')
    if file.exists():
     z=load(file,mmap=True);assert z['sha']==p.sha and z['base']==s['digest']
    else:
     waves=list(pool.map(fn,range(i,min(i+4096,n))))
     b=torch.cat([batch(p,w,waves[j:j+56]) for j in range(0,len(waves),56)])
     z=dict(sha=p.sha,x=b,base=s['digest']);storage(b.numel())
     save(z,file)
    accum.append(z['x'])
    print('[CUT]',label,i,len(z['x']),round(time.perf_counter()-tic,2),torch.cuda.max_memory_allocated()//1048576)
 refs=torch.cat(accum);assert refs.shape==(94331,16,640)
 storage(refs.numel())
 save(dict(refs=refs,pca=p.sha,ids=p.keys,base=s['digest']),SUPPORT)
 q=load(SUPPORT,mmap=True);assert torch.equal(q['refs'],refs)
 # Only retire our redundant, reproducible temporary shards after bytewise equality.
 for label,n in [('crop',len(s['plan'])),('short',len(d['supports']))]:
  for i in range(0,n,4096):
   f=path/(label+str(i)+'.pt')
   assert path.resolve()==(Path('/dev/shm/r08/u8parts').resolve()) and f.resolve().parent==path.resolve() and not f.is_symlink()
   f.unlink()
 print('[DONE]',refs.size(),digest(SUPPORT),round(time.perf_counter()-tic,2))
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.4)
 p=Project()
 traininputs(p);enrollment(p)

