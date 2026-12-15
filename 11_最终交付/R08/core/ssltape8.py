"""Re-encode original training audio and weak examples in an independent speech representation.
Temporary tensors are always private and recoverable. No existing checkpoints are replaced.
"""
from sslfit8 import *
import fine8
from syllable8 import *
from cropset8 import anchors,load,synthesize,outpath
from dialogue8 import out
from functools import lru_cache
import os,shutil,hashlib
CACHE=Path('/tmp/tailect-r08-ssl')
def cache_guard():
 assert not CACHE.is_symlink() and CACHE.resolve()==Path('/tmp/tailect-r08-ssl')
 CACHE.mkdir(exist_ok=True,mode=0o700)
 s=CACHE.stat()
 assert s.st_uid==os.getuid() and s.st_mode&0o077==0
 if shutil.disk_usage(CACHE).free<(5<<30):raise OSError('keep temporary reserve')
def path8(p):return CACHE/(p+'.pt')
def version(p):
 return dict(fine=sha(fine8.__file__),white=sha(PROJ),code=sha(__file__),base=sha(D/'hearB.pt'),wrapper=sha(R/'core/syllable8.py'),stage=p,model=REV)
def active(p):
 z=load(path8(p),mmap=True)
 assert z['spec']==version(p)
 return z
@torch.inference_mode()
def extract(p,ssl,start,stop):
 cache_guard()
 torch.set_num_threads(2)
 timer=time.monotonic();spec=version(p)
 if path8(p).is_file():
  q=active(p);print('[REUSE]',q['x'].shape);return
 assert p in ('question','demo')
 g,x=fitdata('hearB')
 ss=load(outpath('hearB',90000,817),mmap=True)
 d=load(out('hearB'),mmap=True)
 assert ss['digest']==d['checksum']==spec['base']
 pos=anchors('hearB')['pos'] if p=='demo' else None
 @lru_cache(maxsize=32)
 def audio(k):return engine.read_audio(g[k]['audio'])
 def wave(i):
  if p=='question':return audio(i)
  if i>=len(ss['plan']):return audio(d['supports'][i-len(ss['plan'])])
  row=ss['plan'][i]
  y,detail=synthesize(row,i,pos[row[0]],g[row[0]],lambda f:engine.read_audio(f))
  assert detail==ss['info'][i]
  return y
 total=len(g) if p=='question' else len(ss['plan'])+len(d['supports'])
 assert total==(55801 if p=='question' else 94331)
 stride=2048 if p=='question' else 8192
 bundles=[]
 with ThreadPoolExecutor(4) as pool:
  for num,i in enumerate(range(0,total,stride)):
   cache_guard()
   dest=path8(p+str(i))
   if dest.exists():
    z=load(dest,mmap=True);assert z['spec']==spec and z['i']==i
   else:
    if num<start or num>=stop:
     print('[PARTIAL]',p,num);return
    waves=list(pool.map(wave,range(i,min(total,i+stride))))
    sizes=[len(x[i+k]) if p=='question' else ssl.signal(s) for k,s in enumerate(waves)]
    result=[None]*len(waves);hi=[None]*len(waves)
    for ids in range8(waves,30,74):
     features,high=fine8.encode_both(ssl,[waves[k] for k in ids],[sizes[k] for k in ids])
     assert len(features)==len(ids)==len(high)
     for k,t,h in zip(ids,features,high,strict=True):
      result[k]=t if p=='question' else ssl.single(t,waves[k])
      hi[k]=h if p=='question' else fine8.crop(h,waves[k])
    if p=='question':merged=torch.cat(result)
    else:merged=torch.stack(result)
    assert merged.dtype==torch.int8 and merged.size(-1)==EIG*len(TAPS)
    hf=torch.cat(hi) if p=='question' else torch.stack(hi)
    assert hf.dtype==torch.int8 and hf.size(-1)==fine8.DIM
    z=dict(spec=spec,i=i,x=merged.cpu(),hi=hf.cpu(),hn=list(map(len,hi)))
    save(z,dest)
   bundles.append(z['x'])
   print('[TAPE]',p,num,i,z['x'].shape,round(time.monotonic()-timer,2),torch.cuda.max_memory_allocated()//1048576)
 v=torch.cat(bundles)
 if p=='question':assert len(v)==sum(map(len,x))
 else:assert v.shape[:2]==(94331,16)
 save(dict(spec=spec,x=v),path8(p))
 assert torch.equal(active(p)['x'],v)
 # Keep all chunks as a resumable second copy in the ephemeral cache.
 print('[READY]',p,v.shape,sha(path8(p)),round(time.monotonic()-timer,2))
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.35)
 net=Syllable()
 for p in sys.argv[1].split(','):extract(p,net,int(sys.argv[2]) if len(sys.argv)>2 else 0,int(sys.argv[3]) if len(sys.argv)>3 else 999)

