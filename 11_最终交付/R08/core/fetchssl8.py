"""Optional research encoder, MIT. Verify fixed official SHA-256 before any model use.
No project data, auth token or recordings travel to the model repository.
"""
from pathlib import Path
from urllib.request import urlopen
import hashlib,sys,os,shutil,time
REPO='TencentGameMate/chinese-hubert-base'
REV='fce0375452b1dd6c080ac3248d423d4d037bc831'
FILES={
 'config.json':(1380,'f6bd1bdef239518d022edcef31243acf344a2afa33d5428e16f221cac09cbcd0'),
 'preprocessor_config.json':(212,'dcd684124d06722947939d41ea6ae58dbf10968c60a11a29f23ddc602c64a29b'),
 'README.md':(1190,'971ccb8e419d76ee1facfaefe55e1a112ec3c5cd5a1d4aa192debe51f2ec24f8'),
 'pytorch_model.bin':(377552987,'2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8')}
HOME=Path(__file__).resolve().parents[1]/'external/chubert'
def check(f):
 n,s=FILES[f.name.split('.part')[0]]
 if not f.is_file() or f.stat().st_size!=n:return False
 with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()==s
def acquire(dst):
 dst.mkdir(exist_ok=True,parents=True)
 assert shutil.disk_usage(dst).free>3*(1<<30)
 for name,(n,s) in FILES.items():
  f=dst/name;tmp=dst/(name+'.part')
  if f.exists():assert check(f);continue
  tick=time.monotonic()
  for host,version in [('huggingface.co',REV),('huggingface.co','main'),('hf-mirror.com',REV),('hf-mirror.com','main')]:
   u='https://'+host+'/'+REPO+'/resolve/'+version+'/'+name
   try:
    with urlopen(u,timeout=54) as remote:
     if remote.status!=200:raise ValueError(remote.status)
     with open(tmp,'wb') as out:
      while True:
       b=remote.read(1024*1024)
       if not b:break
       out.write(b)
       if out.tell()>n:raise ValueError('oversized')
       if out.tell()%(32<<20)==0:print(name,out.tell(),round(time.monotonic()-tick,1),flush=True)
    if check(tmp):
     tmp.replace(f);print('[PINNED]',name,n,s,flush=True);break
    print('[REJECT]',name,tmp.stat().st_size,flush=True)
   except Exception as e:print('[UNAVAILABLE]',name,host,type(e).__name__,getattr(e,'code',''),flush=True)
  assert check(f)
if __name__=='__main__':
 os.umask(0o077)
 acquire(Path(sys.argv[1]) if len(sys.argv)>1 else HOME)

