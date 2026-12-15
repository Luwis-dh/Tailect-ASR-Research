import os,hashlib,subprocess,json,time,sys,platform
from pathlib import Path
D=Path('R05')
assert D.resolve()==Path('/root/autodl-tmp/tt_asr_R01/R05')
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as src:
  for b in iter(lambda:src.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def inventory(fs):return {str(p):dict(size=p.stat().st_size,hash=sha(p)) for p in sorted(fs) if p.is_file()}
def verify(f):
 out=[]
 for line in f.read_text().splitlines():
  if len(line)<67:continue
  s,p=line.split(maxsplit=1)
  if sha(Path(p))!=s:out.append(p)
 return out
meta=dict(time=time.strftime('%F %T %Z'),version=sys.version,host=platform.node(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu','--format=csv']).decode(),io=len(list((D/'io').iterdir())))
meta['checks']={p.name:verify(p) for p in D.glob('*.sha256')}
jobs={}
for f in sorted(D.glob('*.rc')):
 p=f.with_suffix('.log')
 lines=p.read_text(errors='replace').splitlines()
 jobs[f.stem]=dict(status=f.read_text().strip(),last=[s[:200] for s in lines if s.startswith(('[','DONE','service','COMPARE','check','POOL','offset','true','lag','wide'))][-8:],log=sha(p))
meta['jobs']=jobs
fs=set()
for mask in ['*.py*','*.pt','*.sha256','*.ids','*.json','alt/*.py','alt/environment.pt','alt/lock.bank_avg.npz','panel/*.py','panel/*.jsonl','mine/*.py','mine/*.jsonl','*/*.pt','*.npy']:
 fs.update(D.glob(mask))
meta['files']=inventory(fs)
meta['older']=inventory([Path('R04')/x for x in 'safe.py listen.py ep7.pt spot.pt reference.pt sounds.pt'.split()]+[Path('../Tiantai_ASR_R03')/x for x in 'engine.py policy.json'.split()])
(D/'close5.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
print(meta['time'],meta['gpu'],meta['io'],meta['checks'],len(fs),{k:v['status'] for k,v in jobs.items() if v['status']!='0'})
print(sha(D/'close5.json'))
