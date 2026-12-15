"""Download a second public language model for offline context checks. Send no utterance or user data."""
from pathlib import Path
from urllib.request import urlopen,Request
import time,hashlib,os,shutil
D=Path(__file__).resolve().parents[1]
STORED=D/'external/q34'
TMP=Path('/tmp/tailect-r08-text4')
HOME=STORED if STORED.is_dir() and (STORED/'model.safetensors.index.json').is_file() else TMP
REV='d6c42883a895dfef5b0080ed2116a1bcd764f558406b98923d675978a1abf29c'
REPO='Qwen/Qwen3-4B-Instruct-2507'
FILES={
 'LICENSE':(11343,'832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e'),
 'config.json':(727,'5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba'),
 'generation_config.json':(238,'835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48'),
 'merges.txt':(1671839,'599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
 'tokenizer.json':(11422654,'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'),
 'tokenizer_config.json':(9377,'a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3'),
 'vocab.json':(2776833,'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
 'model.safetensors.index.json':(32819,REV),
 'model-00001-of-00003.safetensors':(3957900840,'75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6'),
 'model-00002-of-00003.safetensors':(3987450520,'0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1'),
 'model-00003-of-00003.safetensors':(99630640,'7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d')}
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
   assert off<size and shutil.disk_usage(HOME).free>size-off+(7<<30)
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
