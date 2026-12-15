"""Pinned FP16 speech-only encoder bundle from the MIT repository.
Never fetch any synthesizer, training code, vocoder or speaker. No remote code loading.
"""
from pathlib import Path
from urllib.request import urlopen
import hashlib,time,os,shutil
HOME=Path(__file__).resolve().parents[1]/'external/chubert16'
REPO='AI-ModelScope/GPT-SoVITS'
FILES={
 'config.json':(1449,'c3e5060a1277e0f078cc6be9da4528a605dba6ece93018981fe2c820e5c7b103'),
 'preprocessor_config.json':(212,'dcd684124d06722947939d41ea6ae58dbf10968c60a11a29f23ddc602c64a29b'),
 'pytorch_model.bin':(188811417,'24164f129c66499d1346e2aa55f183250c223161ec2770c0da3d3b08cf432d3c')}
REV=FILES['pytorch_model.bin'][1]
def check(f):
 n,s=FILES[f.name.split('.part')[0]]
 if not f.is_file() or f.stat().st_size!=n:return False
 with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()==s
def run():
 os.umask(0o077);HOME.mkdir(exist_ok=True,parents=True)
 assert shutil.disk_usage(HOME).free>(4<<30)
 t=time.monotonic()
 for n,(size,s) in FILES.items():
  d=HOME/n
  if d.exists():assert check(d);continue
  key='chinese-hubert-base/'+n
  temp=d.with_name(n+'.part')
  for link in ('https://www.modelscope.cn/models/'+REPO+'/resolve/master/'+key,
   'https://www.modelscope.cn/api/v1/models/'+REPO+'/repo?Revision=master&FilePath='+key):
   try:
    with urlopen(link,timeout=60) as src,open(temp,'wb') as out:
     assert src.status==200
     while x:=src.read(1<<20):
      out.write(x)
      assert out.tell()<=size
    assert check(temp);temp.replace(d)
    print('[LOCKED]',n,size,s,round(time.monotonic()-t,1));break
   except Exception as e:print('[RETRY]',n,type(e).__name__,getattr(e,'code',''))
  assert check(d)
if __name__=='__main__':run()

