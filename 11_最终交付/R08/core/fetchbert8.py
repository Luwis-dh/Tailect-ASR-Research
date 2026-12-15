"""Download only fixed public files. No utterances or personal information are sent."""
from pathlib import Path
from urllib.request import urlopen
import os,hashlib,shutil,time
HOME=Path(__file__).resolve().parents[1]/'external/bert'
REPO='google-bert/bert-base-chinese'
SIG={
 'README.md':'80efb5c88f6c09c0f4b2f91380852a374f023e195954f21ff7221928487ce454',
 'config.json':'88af762cfb15fa9ce183c84dcbfdc9d635196ba635dfe81f265fdd21d67f4c4c',
 'model.safetensors':'3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3',
 'tokenizer.json':'55c5edcfb8936895e019b2d8f97dcb547734f25b29f95009155f4c8c15649aae',
 'tokenizer_config.json':'0f6d13e6f4da6f9e24f22ada6bc3be571123d858d7c0c05a8a7cd55a9c23c2e8',
 'vocab.txt':'45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c'}
def digest(f):
 with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def retrieve():
 os.umask(0o077)
 HOME.mkdir(parents=True,exist_ok=True)
 start=time.monotonic()
 assert shutil.disk_usage(HOME).free>4*(1<<30)
 for fn,h in SIG.items():
  target=HOME/fn
  if target.is_file():
   assert digest(target)==h;continue
  for url in ['https://www.modelscope.cn/models/'+REPO+'/resolve/master/'+fn,
    'https://www.modelscope.cn/api/v1/models/'+REPO+'/repo?Revision=master&FilePath='+fn]:
   try:
    temp=target.with_suffix('.partial')
    with urlopen(url,timeout=40) as src, open(temp,'wb') as dst:
     assert src.status==200
     while chunk:=src.read(1<<20):
      dst.write(chunk)
      assert dst.tell()<=411553788
    assert digest(temp)==h
    temp.replace(target)
    print('[VERIFIED]',fn,h,round(time.monotonic()-start,2))
    break
   except Exception as exc:
    print('[RETRY]',fn,type(exc).__name__,getattr(exc,'code',''))
  assert digest(target)==h
if __name__=='__main__':retrieve()

