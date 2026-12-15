"""Reclaim only individually identified R08 feature caches. Never touches a model, source, recording or older project."""
from cache8 import *
import argparse
def clean(scope,label,commit):
 assert C.resolve()==Path('/dev/shm/r08')
 assert label.isalnum() and 1<=len(label)<=24
 parts={'first':['learn','fresh','dev','lock'],'cold':['cold','coldref','coldoldref'],'prime':['learn','augment','fresh','cold','coldref','coldoldref','dev','lock','reserve','foil']}
 records=[]
 if scope=='prime':
  from native8 import qchunks
  fetch=qchunks
 else:fetch=chunks
 for part in parts[scope]:
  for j,g,p in fetch(part):
   assert p.is_file() and p.resolve().parent==C and not p.is_symlink() and p.stat().st_nlink==1
   ck=load(p,mmap=True);assert ck['ids']==[r['id'] for r in g]
   if scope=='prime':assert ck['x'].dtype==torch.int8 and ck['source']=='Qwen3-ASR-1.7B'
   else:assert ck['layers']==[8,12,16,22,-1] and ck['x'][0].shape[1]==6144 and ck['x'][0].dtype==torch.bfloat16
   del ck
   records.append(dict(path=str(p),size=p.stat().st_size,ino=p.stat().st_ino,mtime=p.stat().st_mtime_ns,sha=digest(p)))
 print('[OUTPUT] eligible files',len(records),'bytes',sum(z['size'] for z in records))
 if commit:
  with open(R/'logs'/f'temporary-{label}.json','x') as f:json.dump(records,f,indent=1)
  for z in records:
   p=Path(z['path']);v=p.stat()
   assert p.resolve().parent==C and not p.is_symlink() and (v.st_ino,v.st_size,v.st_mtime_ns)==(z['ino'],z['size'],z['mtime'])
   p.unlink()
  print('[DONE]',len(records),'regenerable caches')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('scope');p.add_argument('label');p.add_argument('--commit',action='store_true')
 a=p.parse_args();clean(a.scope,a.label,a.commit)

