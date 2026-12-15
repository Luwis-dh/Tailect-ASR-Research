"""Persistent artifact ledger. No raw transcripts, paths to source audio, or credentials."""
from pathlib import Path as P
import hashlib,json,time,os
root=P('/root/autodl-tmp/Tiantai_ASR_R02')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=1))
def iterate():
 for p in sorted(root.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts:
   assert p.resolve().is_relative_to(root)
   yield p
now=time.time();files={};checks=[]
for p in iterate():
 h=sha(p);n=p.stat().st_size
 if n>=90000000 or 'model'==p.parent.name or p.parent==root:
  files[str(p)]=[n,h]
 checks.append((h,str(p.relative_to(root)),n))
sums=root/'SHA256SUMS'
if not sums.exists():
 with sums.open('x') as f:
  for h,k,n in checks:f.write(h+'  '+k+'\n')
else:
 assert sums.read_text()==''.join(h+'  '+k+'\n' for h,k,n in checks)
files[str(sums)]=[sums.stat().st_size,sha(sums)]
for p in sorted([*P('runs').glob('R02_*/checkpoints/*/*'),*P('state').glob('*.whl'),*P('logs').glob('R02_*.log'),*P('runs').glob('R02_*/metrics.jsonl'),*P('runs').glob('R02_*/config.json'),*P('runs').glob('R02_*/lineage.json'),*P('runs').glob('R02_audit/*.ids'),*P('runs').glob('R02_*/latest.json'),*P('runs').glob('R02_*/best_proxy.json'),*P('runs').glob('R02_*/score/summary.json')]):
 if p.is_file():
  h=sha(p)
  if p.name in ['adapter.safetensors','state.pt']:
   assert json.loads((p.parent/'checksums.json').read_text())[p.name]==h
  files[str(p.absolute())]=[p.stat().st_size,h]
info=dict(start=now,end=time.time(),release_bytes=sum(row[2] for row in checks),release_files=len(checks),files=files)
path=P('state/R02_ledger.json')
dump(path,info)
print('[VERIFIED]',len(files),len(checks),info['release_bytes'],sha(sums),sha(path))