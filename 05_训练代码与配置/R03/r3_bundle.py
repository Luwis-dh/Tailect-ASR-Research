"""Build an isolated deployment runtime on the verified persistent disk."""
import venv,sys,hashlib,os,shutil,subprocess,json,importlib.metadata as md
from pathlib import Path as P
from packaging.requirements import Requirement
R=P('/root/autodl-tmp/Tiantai_ASR_R03')
assert os.uname().nodename=='autodl-container-d9d74196c3-fc583f1c'
assert sys.version_info[:2]==(3,12)
os.umask(0o077)
assert R.parent.is_dir() and not R.is_symlink() and R.parent.resolve()==R.parent
assert shutil.disk_usage(R.parent).free>23*2**30
if not R.exists():
 R.mkdir(); (R/'.R03').write_text('R03 runtime')
assert (R/'.R03').read_text()=='R03 runtime' and not R.is_symlink()
assert not (R/'MODEL.json').exists()
p=R/'runtime'
if not (p/'pyvenv.cfg').exists():
 venv.EnvBuilder(with_pip=False,symlinks=False).create(p)
site=p/'lib/python3.12/site-packages'
site.mkdir(parents=True,exist_ok=True)
seen={}
def visit(k):
 d=md.distribution(k);name=d.name
 if name in seen:return
 seen[name]=d.version
 for spec in d.requires or []:
  r=Requirement(spec)
  if not r.marker or r.marker.evaluate({'extra':''}):visit(r.name)
 root=P(d.locate_file('')).resolve()
 assert root.name=='site-packages'
 assert d.files,name
 for f in d.files:
  path=P(f)
  if path.is_absolute() or '..' in path.parts or '__pycache__' in path.parts or path.suffix in ('.pyc','.pyo') or path.name in ('direct_url.json',):continue
  src=P(d.locate_file(f))
  if not src.is_file():continue
  assert src.resolve().is_relative_to(root)
  dest=site/path
  if not dest.exists() or dest.stat().st_size!=src.stat().st_size:
   dest.parent.mkdir(parents=True,exist_ok=True)
   shutil.copy2(src,dest)
 print('[PKG]',name,d.version,flush=True)
for k in ('torch','torchvision','transformers','numpy','librosa','soundfile','soxr','flash-attn','accelerate','nagisa'):
 visit(k)
(R/'requirements.lock').write_text('\n'.join(k+'=='+v for k,v in sorted(seen.items()))+'\n')
shutil.copytree(R.parent/'Qwen3-ASR/qwen_asr',R/'qwen_asr',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
shutil.copy2(R.parent/'Qwen3-ASR/LICENSE',R/'QWEN_LICENSE')
env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONPATH=str(R),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
subprocess.run([p/'bin/python','-c',"""import torch,flash_attn,soundfile,soxr,transformers,qwen_asr,sys
from pathlib import Path
for m in (torch,flash_attn,soundfile,soxr,transformers,qwen_asr):
 print(m.__name__,m.__file__); assert Path(m.__file__).resolve().is_relative_to(Path.cwd())
assert not any('/tt_asr_R01/' in i for i in sys.path)
"""],env=env,cwd=R,check=True)
print('[RUNTIME OK]',len(seen))
# A venv may contain an internal lib64 -> lib alias. Nothing may point outside the delivery.
for f in R.rglob('*'):
 if f.is_symlink():assert f.resolve(strict=True).is_relative_to(R)
assert subprocess.run(['cmp','-s',str(R/'requirements.lock'),str(R.parent/'Tiantai_ASR_R02/requirements.lock')]).returncode==0
print('[ISOLATED]',len(seen),hashlib.sha256((R/'requirements.lock').read_bytes()).hexdigest(),flush=True)
