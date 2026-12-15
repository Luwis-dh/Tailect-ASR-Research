"""Resume a public, checksum-pinned model download when the monolithic transfer is slow."""
from fetchssl8 import Path,FILES,check,REPO,REV,os,time,sys
from urllib.request import Request,urlopen
from concurrent.futures import ThreadPoolExecutor
def fetch(dst,threads):
 f=dst/'pytorch_model.bin'
 if check(f):return
 n,s=FILES[f.name]
 d=dst/'ranges';d.mkdir(exist_ok=True)
 piece=4194304;ids=range(0,n,piece)
 tick=time.monotonic()
 def get(b):
  q=min(b+piece,n);file=d/str(b)
  if file.exists():
   if file.stat().st_size==q-b:return file
   raise ValueError(file)
  for trial in range(4):
   if f.is_file() and check(f):return
   url='https://huggingface.co/'+REPO+'/resolve/'+(REV if trial%2 else 'main')+'/pytorch_model.bin?download=true'
   try:
    request=Request(url,headers={'Range':f'bytes={b}-{q-1}'})
    with urlopen(request,timeout=45) as r:
     assert r.status==206 and r.headers.get('Content-Range')==f'bytes {b}-{q-1}/{n}'
     data=r.read(q-b+1)
     assert len(data)==q-b
    temp=file.with_suffix('.partial');temp.write_bytes(data);temp.replace(file)
    print('[RANGE]',b,q,round(time.monotonic()-tick,1),flush=True)
    return file
   except Exception as exc:print('[RESUME]',b,trial,type(exc).__name__,getattr(exc,'code',''),flush=True)
  raise RuntimeError(b)
 with ThreadPoolExecutor(threads) as pool:
  parts=list(pool.map(get,ids))
 if check(f):return
 tmp=d/'pytorch_model.bin.part'
 with open(tmp,'wb') as stream:
  for p in parts:stream.write(p.read_bytes())
 assert check(tmp)
 if not f.exists():tmp.replace(f)
 assert check(f)
 print('[PINNED]',n,s,round(time.monotonic()-tick,1),flush=True)
if __name__=='__main__':fetch(Path(sys.argv[1]),int(sys.argv[2]))

