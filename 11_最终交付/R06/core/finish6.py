"""Verify sealed artifacts and summarize R06 resources. No model files modified."""
from pathlib import Path
from datetime import datetime
import os,json,subprocess,sys,hashlib,shutil,csv,zipfile
D=Path('R06')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for buf in iter(lambda:f.read(4<<20),b''):h.update(buf)
 return h.hexdigest()
def audit():
 assert Path.cwd().resolve()==Path(__file__).resolve().parents[1]
 now=datetime.now().isoformat(timespec='seconds')
 checkpoints={}
 for d in [D,D/'enroll']:
  for p in d.rglob('*.pt') if d.name=='enroll' else list(d.glob('*.pt'))+list(d.glob('*.resume')):
   if p.is_file():checkpoints[str(p)]=dict(size=p.stat().st_size,sha=sha(p))
 files={}
 for f in ['freezeA','stageA2','freezeB','freezeC','freezeD','cue','optional','word_asr','release']:
  path=D/(f+'.sha256')
  lines=path.read_text().splitlines()
  if f not in ('release','optional','word_asr'):lines=lines[1:]
  for item in lines:
   h,p=item.split(None,1)
   a=D/'release'/p if f=='release' else Path(p)
   if str(a)=='R06/panel/pack.py':a=a.with_name('pack.before.py')
   assert sha(a)==h,(a,h)
  files[f]=dict(verified=len(lines),sha=sha(path))
 assert sha(D/'release/dialect.pt')==sha(D/'lex400.pt')
 assert sha(D/'dev.order.jsonl')==sha(D/'dev.R06.jsonl')
 exits={str(p.relative_to(D)):p.read_text().strip() for p in list(D.glob('*.rc'))+list((D/'enroll').glob('*.rc'))}
 assert all(v=='0' for v in exits.values()),exits
 stats={}
 for p in D.glob('*.jsonl'):
  if p.name.split('.')[0] in ('dev','lock','transfer','general','memory','short','reserve','entries','cue'):
   key=D/'panel'/(('reserve' if p.name.startswith('cue.') else p.name.split('.')[0])+'.inputs.jsonl')
   rows=lambda path:[json.loads(z)['id'] for z in open(path)]
   assert rows(p)==rows(key) and len(set(rows(p)))==len(rows(p)),p
   stats[p.name]=[len(rows(p)),sha(p)]
 assert all(k+'.rc' in exits for k in 'ctc lex boot reference build verify teaching finder reserving combined reload performance census cuejob extraSpeed cuetest wordrelease'.split())
 get=lambda *args:subprocess.check_output(args).decode().strip()
 result=dict(time=now,instance=get('hostname'),gpu=get('nvidia-smi','--query-gpu=name,memory.total,memory.used','--format=csv,noheader'),disk_free=shutil.disk_usage('.').free,cache=sum(f.stat().st_size for f in Path('/dev/shm/r06').glob('*.pt')),exits=exits,files=files,predictions=stats,checkpoints=checkpoints)
 result['initial_diagnostic']={'cuetest':(D/'cuetest.initial.exit').read_text().strip(),'reason':'NumPy int64 required explicit conversion to Python int for JSON','resolved':exits['cuetest.rc']=='0'}
 result['scripts']={p.name:sha(p) for p in D.glob('*.py')}
 result['reports']={p.name:sha(p) for p in D.glob('*.json') if p.name!='audit6.json'}
 z=D/'audit6.json'
 z.write_text(json.dumps(result,indent=2))
 print(now,len(stats),len(checkpoints),len(exits),sha(z),flush=True)
 # Only public model source and runtime settings. Leave all large and project-private weights on AutoDL.
 with zipfile.ZipFile(D/'deploy-src.zip','w',zipfile.ZIP_DEFLATED) as dst:
  for row in (D/'release.sha256').read_text().splitlines():
   path=Path(row.split(None,1)[1])
   if path.parts[0]=='model' or path.suffix=='.pt':continue
   dst.write(D/'release'/path,'release/'+str(path))
  for name in ['finder6.py','release.sha256']:dst.write(D/name,name)
  for name in ['optional/pilot.py','optional.sha256']:dst.write(D/name,name)
  for p in (D/'word_asr').rglob('*'):
   if p.is_file() and p.suffix not in ('.pt','.pyc'):dst.write(p,str(p.relative_to(D)))
  dst.write(D/'word_asr.sha256','word_asr.sha256')
 with zipfile.ZipFile(D/'runs6.zip','w',zipfile.ZIP_DEFLATED) as dst:
  for p in sorted(list(D.glob('*.log'))+list(D.glob('*.rc'))+[D/'cuetest.initial.exit']):
   dst.write(p,p.name)
if __name__=='__main__':audit()
