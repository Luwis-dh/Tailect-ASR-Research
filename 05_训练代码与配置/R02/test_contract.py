"""No corpus or real freeze files required. Invoke from anywhere."""
from pathlib import Path
import tempfile,os,json,subprocess,sys
import contract
p=Path(__file__).resolve().parent
def rejects():
 try:contract.check()
 except (ValueError,KeyError,RuntimeError,OSError):return 1
 raise AssertionError('fail-open')
import contextlib
with tempfile.TemporaryDirectory(dir=p) as td, contextlib.chdir(td):
 os.chdir(td);contract.S=Path('stub');count=rejects()
 for text in ('','{}',json.dumps(dict(stage='frozen',step=900,extra=0,files={}))):
  contract.S.write_text(text);count+=rejects()
 contract.REQUIRED={'unit.py'}
 contract.DEP=Path('dummy')
 keys=['unit.py','dummy/MODEL.json','dummy/policy.json','dummy/engine.py','dummy/transcribe.py','dummy/model/config.json','dummy/model/unit.safetensors']
 for k in keys:
  q=Path(k);q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b'abc')
 valid=dict(stage='frozen',step=900,extra=0,files={str(Path(k)):contract.sha(k) for k in keys})
 contract.S.write_text(json.dumps(valid))
 assert contract.check()==valid
 Path(keys[-1]).write_bytes(b'bad');count+=rejects()
 r=subprocess.run([sys.executable,'-B','-O','-c','import sys;sys.path.insert(0,sys.argv[1]); import contract; contract.check()',str(p)],capture_output=True)
 assert r.returncode!=0 and b'test_locked' in r.stderr
 print('[PASS] rejected',count,'+ optimized mode. Positive control passed.')
 os.chdir(p)