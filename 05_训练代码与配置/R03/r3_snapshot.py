"""Small localizable state. Never include texts, note fields, recordings or credentials."""
import json,re,sys,time,os,hashlib
from pathlib import Path as P
def read(path):
 try:return json.loads(path.read_text())
 except (FileNotFoundError,ValueError):return None
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
root=P('state')
def metrics(path):
 with path.open() as f:
  for line in f:
   try:
    x=json.loads(line);yield {k:x[k] for k in ['ts','step','total','status','event','grad_norm','val_body_loss','val_loss','loss','sps','lr','tokens','micro','checkpoint','audio_s','peak_alloc_MiB','eta','train_seconds','best_proxy'] if k in x and x[k]!=None}
   except ValueError:pass
def main(tag):
 assert re.fullmatch('[A-Za-z0-9_]{1,40}',tag)
 d=dict(ts=time.time(),jobs={},checks={},runs={},phase=read(root/'phase.json'),device=list(map(json.loads,(root/'device.jsonl').read_text().strip().splitlines()[-4:])))
 for f in sorted(root.glob('R03_*.pid')):
  pid=int(f.read_text());rc=f.with_suffix('.rc');log=P('logs')/(f.stem+'.log')
  d['jobs'][f.stem]={'pid':pid,'alive':P('/proc',str(pid)).is_dir(),'exit':int(rc.read_text()) if rc.exists() else None,'updated':log.stat().st_mtime,'size':log.stat().st_size}
 for pat in ['r3_*.py','r3_*.sh','R03*.json','*.ids','runs/R03_*/checkpoints/*/checksums.json','runs/R03_*/summary.json']:
  for f in P('.').glob(pat):
   if f.is_file():d['checks'][str(f)]=sha(f)
 for r in P('runs').glob('R03_*'):
  if not r.is_dir():continue
  z={}
  for k in ('latest','best_proxy','progress','status'):
   v=read(r/(k+'.json'))
   if v:z[k]=v
  f=r/'metrics.jsonl'
  if f.exists():
   m=list(metrics(f))
   if m:
    z['last']=m[-1]
    z['trace']=[x for x in m if x.get('event')!='update' or x.get('step',0)%80==0][-100:]
  if r.name=='R03_signal':z['signal']=read(r/'summary.json')
  d['runs'][r.name]=z
 f=root/f'R03_{tag}.json'
 f.write_text(json.dumps(d,separators=(',',':'),ensure_ascii=False))
 print('[SNAP]',f,f.stat().st_size,sha(f))
if __name__=='__main__':main(sys.argv[1])
