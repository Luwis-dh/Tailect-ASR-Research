"""Reproducibility package. Include training indices, numeric curves, receipts and checksums.
Intentionally exclude text lexicons, private predictions, audio, account details and arbitrary logs."""
import os,sys,json,hashlib,re,time,tarfile,io
from pathlib import Path as P
def sha(x):return hashlib.sha256(x).hexdigest()
def main(tag):
 assert __debug__ and re.fullmatch('[A-Za-z0-9_]{1,32}',tag)
 root=P.cwd()
 assert root==P('/root/autodl-tmp/tt_asr_R01')
 os.umask(0o077)
 out=P('state/R03_repro_'+tag+'.tar.gz')
 assert not out.exists()
 files={}
 def add(p,d=None):
  if not p.exists():return
  assert not p.is_symlink() and p.resolve().is_relative_to(root) and p.stat().st_size<8_000_000
  files[str(p)]=p.read_bytes() if d is None else d
 for r in sorted(P('runs').glob('R03_*')):
  n=r.name
  if re.fullmatch(r'R03_(?:[EFG]|EP|EC)\d+',n) and (r/'latest.json').exists():
   for fn in ['config','latest','best_proxy','boundary_last_session']:add(r/(fn+'.json'))
   seq=r/'schedule.json'
   if seq.is_file():
    doc=json.loads(seq.read_text())
    assert all(len(x)==6 and isinstance(x[0],str) and re.fullmatch('[a-zA-Z0-9_/]+',x[0]) and all(type(j) is int for j in x[1]) and all(type(j) in (float,int) and 0<=j<=30000 for j in x[2]) and all(isinstance(j,int)for j in x[3:]) for x in doc)
    if n=='R03_E0' or sha(seq.read_bytes())!=sha(P('runs/R03_E0/schedule.json').read_bytes()):add(seq)
   if n.startswith('R03_EC'):
    for fn in ['objective','paired']:add(r/(fn+'.json'))
    for f in r.glob('objective_*.json'):add(f)
   if n=='R03_E5':
    add(r/'loss_shares.json')
    for f in r.glob('shares_*.json'):add(f)
   if n.startswith('R03_EP'):
    for fn in ['design','targets']:add(r/(fn+'.json'))
   for f in r.glob('checkpoints/step-*/checksums.json'):add(f)
   path=r/'metrics.jsonl'
   data=[]
   for line in path.read_bytes().splitlines():
    try:d=json.loads(line)
    except ValueError:continue
    z={k:v for k,v in d.items() if type(v) in (int,float,bool) or k in ['event','checkpoint','status','val_body_loss','val_loss']}
    data.append(json.dumps(z,ensure_ascii=False,separators=(',',':')))
   add(path,('\n'.join(data)+'\n').encode())
  if n in ['R03_W1','R03_L1']:
   for fn in ['verified','progress','curves']:add(r/(fn+'.json'))
  if n in ['R03_signal','R03_E2_pre2','R03_F0_pre2']:
   for fn in ['summary']:add(r/(fn+'.json'))
  if n in ['R03_reg_dev2','R03_reg_lock']:
   for fn in ['input_receipt','draw_receipt','observed','masked_receipt','judged','report','exposures','receipts']:add(r/(fn+'.json'))
   add(r/'audited/binding.json')
   add(r/'attempts.jsonl')
 for name in ('R03_dev2.json','R03_frozen.json','R03_F1_shell.sha256'):add(P('state')/name)
 for pattern in ['R03_*.receipt.json','R03_*.rc','R03_*.pid']:
  for p in P('state').glob(pattern):add(p)
 for p in P('.').glob('R03_chain*.json'):add(p)
 index={'tag':tag,'at':time.time(),'files':{k:{'bytes':len(b),'sha256':sha(b)}for k,b in files.items()}}
 index['scripts']={p.name:sha(p.read_bytes())for pat in ('r3_*.py','r3_*.sh') for p in P('.').glob(pat)}
 files['index.json']=json.dumps(index,sort_keys=True,indent=1).encode()
 tmp=out.with_suffix('.part')
 with tarfile.open(tmp,'x:gz') as t:
  for name,b in files.items():
   f=tarfile.TarInfo(name);f.mode=0o600;f.size=len(b)
   t.addfile(f,io.BytesIO(b))
 with tarfile.open(tmp) as t:
  for f in t:
   assert t.extractfile(f).read()==files[f.name]
 tmp.replace(out)
 print('[ARCHIVE]',out,len(files),out.stat().st_size,sha(out.read_bytes()))
if __name__=='__main__':main(sys.argv[1])
