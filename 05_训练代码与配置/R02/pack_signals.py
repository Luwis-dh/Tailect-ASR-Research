"""Copy light, non-text signals into a tarball; never include decoded utterances."""
import io,json,hashlib,re,tarfile
from pathlib import Path as P
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
dest=P('state/R02_acceptance_logs.tar.gz')
files={}
with tarfile.open(dest,'w:gz') as tar:
 def add(p,b=None):
  if b is None:b=p.read_bytes()
  h=tarfile.TarInfo(str(p));h.size=len(b);h.mode=0o600
  tar.addfile(h,io.BytesIO(b))
 for f in ('state/R02_*.pid','state/R02_*.rc','runs/R02_all/binding.json','runs/R02_all/ids.json','runs/R02_latency/binding.json','runs/R02_latency/ids.json','runs/R02_{}/latest.json'.format('J2'),'runs/R02_C1/latest.json'):
  for p in sorted(P().glob(f)):add(p)
 for p in sorted(P('logs').glob('R02_*.log')):
  lines=[]
  for z in p.read_text(errors='replace').splitlines():
   if re.match(r'^\[(METRIC|DECODE|ISOLATION|BACKEND|QUICK|REPLAY|SIZES|EVIDENCE|WARM|VERIFIED|DONE|RESUME|RESUMABLE)\]',z) and not re.search('[\u4e00-\u9fff]|/root/|password|secret|\.wav|hyp|ref',z,re.I):
    lines.append(z)
  add(p.with_suffix('.signals'),('\n'.join(lines)+'\n').encode())
 for parent in ('R02_all','R02_latency','R02_post','R02_pressure_final','R02_audit'):
  for p in sorted((P('runs')/parent).rglob('*')):
   if p.is_file():
    files[str(p)]=[p.stat().st_size,sha(p)]
 b=json.dumps(files,indent=1)
 add(P('inputs.json'),b.encode())
 P('state/R02_inputs.json').write_text(b)
print(dest,dest.stat().st_size,sha(dest))
