"""Download a public language model for offline context checks. Send no utterance or user data."""
from pathlib import Path
from urllib.request import urlopen,Request
import time,hashlib,os,shutil
D=Path(__file__).resolve().parents[1]
STORED=D/'external/q25'
TMP=Path('/tmp/tailect-r08-text')
HOME=STORED if STORED.is_dir() and (STORED/'model.safetensors').is_file() else TMP
REV='dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
REPO='Qwen/Qwen2.5-1.5B-Instruct'
FILES={
 'LICENSE':(11343,'832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e'),
 'config.json':(660,'98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670'),
 'generation_config.json':(242,'e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6'),
 'merges.txt':(1671839,'599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
 'tokenizer.json':(7031645,'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'),
 'tokenizer_config.json':(7305,'5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583'),
 'vocab.json':(2776833,'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
 'model.safetensors':(3087467144,REV)}
def verified(p,name):
 size,sig=FILES[name]
 if not p.is_file() or p.stat().st_size!=size:return False
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==sig
def check(home=HOME):
 assert all(verified(home/k,k) for k in FILES)
def fetch():
 os.umask(0o077);tic=time.monotonic()
 assert not HOME.is_symlink()
 HOME.mkdir(mode=0o700,parents=True,exist_ok=True)
 assert HOME.stat().st_uid==os.getuid() and HOME.stat().st_mode&0o077==0
 for name,(size,sig) in FILES.items():
  f=HOME/name
  if f.exists():assert verified(f,name);continue
  tmp=HOME/(name+'.partial')
  for trial in range(8):
   if verified(tmp,name):break
   off=tmp.stat().st_size if tmp.exists() else 0
   assert off<size and shutil.disk_usage(HOME).free>size-off+(4<<30)
   url=['https://www.modelscope.cn/models/'+REPO+'/resolve/master/'+name,
    'https://www.modelscope.cn/api/v1/models/'+REPO+'/repo?Revision=master&FilePath='+name][trial%2]
   headers={'Accept-Encoding':'identity'}
   if off:headers['Range']='bytes='+str(off)+'-'
   try:
    with urlopen(Request(url,headers=headers),timeout=60) as r:
     assert r.status in [200,206]
     if r.status==206:assert r.headers['Content-Range'].startswith('bytes '+str(off)+'-')
     if r.status==200:off=0
     with open(tmp,'ab' if off else 'wb') as dst:
      while data:=r.read(1<<20):
       assert dst.tell()+len(data)<=size
       dst.write(data)
       if dst.tell()%(256<<20)==0:print('[GET]',dst.tell(),round(time.monotonic()-tic,2))
   except Exception as e:print('[RETRY]',trial,type(e).__name__)
  assert verified(tmp,name)
  tmp.replace(f);print('[FILE]',name,size,sig,round(time.monotonic()-tic,2))
 check()
if __name__=='__main__':fetch()

