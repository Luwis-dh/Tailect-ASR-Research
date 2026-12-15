"""Matched step repeats. Reuse immutable files only on exact model + decoded-file identity."""
from pathlib import Path as P
import os,re,sys,json,time,hashlib,subprocess,shutil
from r3_candidates import factory as fitted,checkpoint
import r3_split as sp
import r3_dev as dev
ac=sp.ac
SEED='9aa4dd6c8bc7508e171fde98ef4e350e4d85b76004c011491d4e7ace048ba634'
def cp(src,dst):
 if dst.exists():assert ac.digest(src)==ac.digest(dst)
 else:
  with src.open('rb') as f,dst.open('xb') as g:shutil.copyfileobj(f,g)
  assert ac.digest(src)==ac.digest(dst)
def seed(out):
 old=P('runs/R03_retain_dev')
 assert ac.digest(old/'summary.json')==SEED
 assert out.parent==P('runs') and out.name.startswith('R03_retain_') and out!=old
 out.mkdir(mode=0o700,exist_ok=True)
 cp(old/'binding.json',out/'binding.json')
 cp(old/'plan_private.json',out/'plan_private.json')
 doc=ac.read(old/'summary.json')
 for label,sha in doc['prediction_sha256'].items():
  assert label in ['v51','vguard','release','base']
  file=label+'_private.json'
  assert ac.digest(old/file)==sha
  cp(old/file,out/file)
  cp(old/(label+'_binding.json'),out/(label+'_binding.json'))
 print('[SEEDED]',out,SEED)
def factory(name,unused=None,extra=None):
 tag,step=name.rsplit('_s',1)
 assert tag in ('R03_E0','R03_E1','R03_F0') and int(step) in (320,640,960,1280)
 return fitted(tag,step)
def decode(tag):
 assert tag in ('R03_E0','R03_E1')
 best=P('runs')/(tag+'_dev_best')
 out=P('runs')/(tag+'_dev_1280')
 model=checkpoint(tag,'1280')[1]
 assert model['step']==1280
 if (best/'summary.json').exists() and ac.read(best/'binding.json')['model']==model:
  assert ac.digest(best/'new.jsonl')==ac.read(best/'summary.json')['hashes']['new']
  sp.predicted(best/'new.jsonl',ac.roster('validation','dev',3600,480),'batch')
  out.mkdir(exist_ok=True)
  for file in ['ids.json','binding.json','new.jsonl','summary.json']:cp(best/file,out/file)
  ac.write(out/'same_as_best.json',dict(model=model,n=487))
  print('[IDENTICAL]',model)
 else:
  subprocess.run([sys.executable,'-Bu','r3_dev.py',tag,'--step','1280'],check=True)
 if tag=='R03_E1':
  files=dict(new=out/'new.jsonl',base=P('runs/R02_mid/base.jsonl'),v51=P('runs/R02_mid/v51.jsonl'),r02=P('runs/R02_lastdev/release.jsonl'),ce=P('runs/R03_E0_dev_1280/new.jsonl'))
  ac.write(out/'same_step.json',dev.compare(files,500))
def w1():
 path=P('runs/R03_E1_dev_1280/new.jsonl')
 root=P('runs/R03_W1');other=P('runs/R02_lastdev/release.jsonl')
 def match():
  for f in root.glob('dev1_*.json'):
   r=ac.read(f)['inputs']
   if r['left_sha']==ac.digest(other) and r['right_sha']==ac.digest(path) and r['head_sha']==ac.digest(root/'witness.safetensors'):return f
 if not match():
  subprocess.run([sys.executable,'-Bu','r3_witness_run.py','eval','--work',str(root),'--left',str(other),'--right',str(path)],check=True)
 f=match();assert f is not None
 print('[WITNESS]',f,ac.digest(f))
 cp(f,root/'last_comparison.json')
if __name__=='__main__':
 assert __debug__
 if sys.argv[1]=='seed':seed(P(sys.argv[2]))
 elif sys.argv[1]=='w1':w1()
 else:decode(sys.argv[1])
