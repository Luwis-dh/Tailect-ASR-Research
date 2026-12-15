"""Small, non-sensitive status bundle, produced in the project root."""
import json,sys,hashlib,os,subprocess,time
from pathlib import Path as P
from urllib.request import urlopen
def read(p):return json.loads(P(p).read_text())
def stream(p):
 with P(p).open() as f:
  for line in f:
   try:yield json.loads(line)
   except ValueError:continue
def digest(p):
 with P(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
a=P('runs/R02_J2')
tag=sys.argv[1]
assert tag.isalnum()
info=dict(timestamp=time.time(),phase=read('state/phase.json'),jobs={},runs={},files={})
for p in P('state').glob('R02_*.pid'):
 name=p.stem;pid=int(p.read_text());rc=p.with_suffix('.rc')
 info['jobs'][name]=dict(pid=pid,exit=int(rc.read_text()) if rc.exists() else None,alive=P(f'/proc/{pid}').exists())
for p in a.glob('*.json'):
 info['runs'][p.name]=read(p)
m=list(stream(a/'metrics.jsonl'))
info['metrics']=[x for x in m if x.get('event')!='update' or x['step']%10==0]
info['latest']=m[-1]
info['gpu']=list(stream('state/device.jsonl'))[-250:]
for pat in ['*.py','*.sh','R02*.json','runs/R02_audit/*.ids','runs/R02_probe/ids.json','runs/R02_J2/checkpoints/*/checksums.json']:
 for p in P('.').glob(pat):
  info['files'][str(p)]=digest(p)
info['checkpoints']={str(p.parent):read(p) for p in a.glob('checkpoints/*/checksums.json')}
for f in ['state/packages.txt','state/events.jsonl']:
 if P(f).exists():info[f]=P(f).read_text()
path=P('state/R02_'+tag+'.json')
path.write_text(json.dumps(info,ensure_ascii=False,separators=(',',':')))
print('[SNAPSHOT]',path,path.stat().st_size,digest(path))
