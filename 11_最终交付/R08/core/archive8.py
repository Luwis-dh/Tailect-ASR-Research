"""Produce a private-server reproducibility index without copying logs or phrases.
Lists checkpoints, launch specifications and source bundles. Does not open any challenge input.
All paths will be relative to R08. Does not infer that an archive was used just from its date.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
from hashlib import sha256
import json,re,os,sys,zipfile
R=Path(__file__).resolve().parents[1]
WORD=r'[a-zA-Z0-9_\-\.]+' 
def digest(f):
 with f.open('rb') as h:
  z=sha256()
  for block in iter(lambda:h.read(1<<21),b''):z.update(block)
 return z.hexdigest()
def info(f):
 rel=str(f.relative_to(R))
 assert rel.isascii() and '..' not in f.relative_to(R).parts and f.resolve().is_relative_to(R)
 return dict(path=rel,size=f.stat().st_size,sha256=digest(f))
def launch(f):
 z=f.read_text(errors='replace').splitlines()
 if not z:return None
 p=z[0].split(' ',2)
 if len(p)!=3 or p[:2]!=['[START]',f.stem]:return None
 finished=f.with_suffix('.rc')
 if not finished.exists():return None
 rc=int(finished.read_text())
 assert rc>=0 and f'[EXIT] {rc}' in z
 assert re.fullmatch(WORD,f.stem)
 cmd=p[2]
 assert re.fullmatch(r'[a-zA-Z0-9./_\- ,:{}"=+\[\]]+',cmd),f.stem
 assert not re.search(r'(?i)(ssh|token=|password|https?://|\.wav|\.mp[34]|@|\.flac|/root)',cmd)
 assert re.match('^(?:(?:cpu|bash) )?R08/[a-zA-Z0-9_./-]+[.](?:py|sh)( |$)',cmd),f.stem
 times=[datetime.strptime(t,'%Y-%m-%d %H:%M:%S %z') for t in z if re.fullmatch(r'20\d\d-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4}',t)]
 assert len(times)>=2,f.stem
 def snapshot(i):return [int(x) for x in re.findall(r'[0-9]+',i)]
 gpu=[snapshot(line) for line in z if re.fullmatch(r'\d+ MiB, \d+ %',line)]
 failure=[q.group(1) for s in z if (q:=re.match('^([A-Za-z.]+(?:Error|Exception))',s))]
 return dict(job=f.stem,launch=cmd,first=times[0].isoformat(),last=times[-1].isoformat(),
    wall_including_queue_s=int((times[-1]-times[0]).total_seconds()),rc=rc,
    failures=failure if rc else [],device_bookends=[gpu[0],gpu[-1]] if len(gpu)>=2 else None,log=info(f))
def weights():
 parts=['models','voice/checkpoints','rival/grid8','rival/gridc','external/chubert16']
 for p in parts:
  for f in sorted((R/p).rglob('*')):
   if not f.is_file():continue
   if f.suffix in ('.pt','.safetensors','.bin','.resume') or (p=='models' and f.suffix=='.json'):yield info(f)
def packs():
 for f in sorted((R/'src').glob('r08src*.zip')):
  if not re.fullmatch('r08src[0-9]+[.]zip',f.name):continue
  with zipfile.ZipFile(f,'r') as z:
   b={}
   for k in z.namelist():
    if not re.fullmatch('R08/[a-zA-Z0-9_./-]+[.](?:py|sh|json)',k):continue
    if k.count('/')>4 or not k.startswith(('R08/core/','R08/models/decision8.json')) and not k in ['R08/compare8.py','R08/register8.py','R08/recipe.json']:continue
    b[k[4:]]=sha256(z.read(k)).hexdigest()
   if b:yield dict(**info(f),members=b)
def create(tag):
 assert tag.isalnum()
 os.umask(0o077)
 done=[v for f in (R/'logs').glob('*.log') if (v:=launch(f))]
 order=sorted(done,key=lambda m:(m['first'],m['job']))
 jobs=dict(launches=order,weights=list(weights()),packages=list(packs()),source=info(Path(__file__).resolve()))
 f=R/'logs'/(tag+'.json')
 with f.open('x') as h:json.dump(jobs,h,sort_keys=True,allow_nan=False,indent=1)
 print('[CATALOG]',len(done),Counter(a['rc'] for a in done),len(jobs['weights']),len(jobs['packages']),f.stat().st_size,digest(f))
if __name__=='__main__':create(sys.argv[1])

