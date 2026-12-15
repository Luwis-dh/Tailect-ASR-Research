"""Content-addressed, append-only decision record. No inference or scoring is done by this script.
Run from the authorised project. Published manifests contain only project-relative file names and hashes.
"""
from intake8 import ROOT,sha_file,GOLD_FREE,DIAG,SEALED,in8,bank8,path8
from pathlib import Path
import os,sys,re,json,time,hashlib,importlib.metadata as pkg
BASE=ROOT.parent
STORAGE=BASE.parent
LOCK=ROOT/'fixed'
V=STORAGE/'Tiantai_ASR_R03'
H=BASE/'R06/release'
A=BASE/'R07/auto'
Q=STORAGE/'Qwen3-ASR-1.7B'
C=ROOT/'core'
P=ROOT/'panel'
SEALS={
 'panel/seal8.sha256':'55c25bbf584e8268876d0b409f34c012946f88a68e90399342330a7e86e3da02',
 'panel/seal_extra8.sha256':'143f1aa24f93cbb717938aebdafa5fa17c04d31472363ab179bceee8f217e11a',
 'panel/seal_quality8.sha256':'c92fd673bf17d19d0439650756b746d0460c87e68dfd6a9caa0f086b5537d4a9',
 'panel/seal_hear8.sha256':'6cd2a265a1a8b26caf02d8260948f810b32f5d65a0515b9b2f075cf24af0771d',
 'panel/seal_wide8.sha256':'850a19a869806b48eeb8438d4f7bb892660e378b3c774cfa4b22b604e3c532f3',
 'spoken/spoken8.sha256':'b5d1877ef1b7f05f4603fd85a86738466039a2a3ff19c15989583e05993349a7',
 'spoken/gloss/gloss8.sha256':'6f3b9fcc5ed7ec555b5ab55fe0abbc3be6ac493b9a3f46b082bba8d3aaa6aa79',
 'meaning/score.sha256':'0154f4e20d77dc1887fa5410ea21881e475b7bb45898ba0aa975f15a58de459b'}
SETS=dict(core=707,cut=569,general=516,playback=53,phone=196,wideA=362,wideB=362,spoken=451,meaning=406,gloss=920)
def immutable(p,v):
 s=json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=1)+'\n'
 assert not p.is_symlink()
 if not p.is_file():
  # A complete manifest appears atomically even if power is lost during the write.
  # A process that lost the race must verify the existing contents.
  tmp=p.with_name('.'+p.name+'.'+str(os.getpid())+'.'+str(time.time_ns())+'.partial')
  with open(tmp,'x',encoding='utf8') as f:
   f.write(s);f.flush();os.fsync(f.fileno())
  try:os.link(tmp,p)
  except FileExistsError:pass
  finally:tmp.unlink()
  handle=os.open(str(p.parent),os.O_RDONLY)
  try:os.fsync(handle)
  finally:os.close(handle)
 assert not p.is_symlink() and p.read_text()==s
 return sha_file(p)
def item(p):
 s=p.stat()
 return {'n':s.st_size,'v':s.st_mtime_ns,'sha256':sha_file(p)}
def versions():
 return {n:pkg.version(n) for n in ['torch','transformers','numpy','soundfile','safetensors','tokenizers','rapidfuzz','scikit-learn']}
def relative(p):
 return str(p.relative_to(STORAGE))
def safe(k):
 if not re.fullmatch('[A-Za-z0-9_./-]+',k) or '..' in k:raise ValueError('resource path')
 p=STORAGE/k
 assert p.resolve().is_relative_to(STORAGE) and p.is_file()
 return p
def history():
 old=LOCK/'history.json'
 if old.exists():
  info=json.load(open(old));validate(info,full=True)
  return info
 files=set([BASE/'adapt.py',BASE/'env.sh'])
 for d in [V,V/'guard51',H,A]:
  files.update(d.glob('*.py'));files.update(d.glob('*.pt'));files.update(d.glob('*.json'))
  files.update((d/'qwen_asr').rglob('*.py'))
 for d in [Q,V/'model',V/'guard51/model',H/'model']:
  files.update(z for z in d.glob('*') if z.suffix in ['.json','.txt','.safetensors'])
 assert (A/'model').resolve()==(V/'guard51/model').resolve()
 h={}
 for f in sorted(files):
  path=relative(f)
  h[path]=item(safe(path))
  if h[path]['n']>300000000:print('[BACKBONE]',path,h[path]['sha256'])
 assert h[relative(V/'guard51/model/model.safetensors')]['sha256']=='13689e0fdc342ea86c2641b6e72db5f9a1f6a92d83b7269d511341c5fbed78c7'
 print('[INVENTORY]',len(h),immutable(old,h))
 return h
def validate(files,full=False):
 for k,v in files.items():
  p=safe(k);s=p.stat()
  if s.st_size!=v['n']:raise ValueError('file length '+k)
  # Files that are cheap to check are always rehashed. Larger assets are fully
  # verified at freeze, again after the run, and whenever their stamp changes.
  if full or s.st_size<=8388608 or v['v']!=s.st_mtime_ns:
   if sha_file(p)!=v['sha256']:raise ValueError('identity '+k)
def covered():
 for f,sig in SEALS.items():
  p=ROOT/f
  assert sha_file(p)==sig
  # Only verify scoring code here. Sealed reference manifests are not opened by this module.
  for s in p.read_text().splitlines():
   h,rel=s.strip().split(maxsplit=1)
   if rel.endswith('.py'):
    q=(p.parent if f=='meaning/score.sha256' else BASE)/rel
    assert sha_file(q)==h
 for k,n in SETS.items():assert len(in8(k))==n,(k,n)
def inspect(plan):
 if 'natural' in plan['panels'] or 'scarce' in plan['panels']:
  assert plan['natural_sha']=='9fa47d91291a7f7cbaa4a73bdb65390fe49ef979dd3e156df0bc8908c9fe7151'
  assert sha_file(ROOT/'natural/natural8.sha256')==plan['natural_sha']
 assert re.fullmatch('[A-Za-z0-9_-]+',plan['label'])
 assert 'criteria' in plan and 'selection' in plan and 'inputs' in plan
 assert len(plan['criteria'])>4 and len(plan['selection'])>1
 assert set(plan['panels'])<=set(GOLD_FREE+('meaning','gloss'))
 used=set()
 for panel,names in plan['panels'].items():
  assert len(set(names))==len(names)
  for key in names:
   assert re.fullmatch('[A-Za-z0-9_-]+',key)
   spec=plan['models'][key]
   assert spec.get('role') is None or spec['role']=='rival' and panel=='gloss'
   if panel in ('phone','natural','scarce'):assert spec['method'] in ('v51','r06','r07','r08','basic','speech')
   used.add(key)
 assert set(plan['models'])==used
 for p in plan['sound_panels']:
  assert p in ('core','cut','playback','general','phone','wideA','wideB','natural','scarce')
 for name,d in plan['sound'].items():
  assert re.fullmatch('[a-zA-Z0-9_]+',name)
  assert d['cut'] is None or isinstance(d['cut'],(int,float))
 assert plan['primary'] in plan['sound'] and plan['sound'][plan['primary']]['cut'] is not None
def decision(plan):
 # Release reads this exact file during daily use and during the blind comparison.
 # Read scalars here without following other training imports or loading a backbone.
 f=ROOT/'models/decision8.json'
 assert not f.is_symlink() and f.resolve().parent==(ROOT/'models').resolve()
 assert 'models/decision8.json' in plan['inputs']
 fields=json.loads(f.read_text(encoding='utf8'))
 assert fields==plan['decision'] and set(fields)=={'style','threshold','show','alert','detector','gate','revision'}
 assert plan['primary']==fields['detector'] and plan['sound'][fields['detector']]['cut']==fields['alert']
 assert re.fullmatch('[a-zA-Z0-9]+',fields['revision'])
 for spec in plan['models'].values():
  if spec['method']=='r08':
   assert bool(spec.get('auxiliary'))==(plan['sound'][plan['primary']]['family']!='sonarSimple')
 assert plan['models']['R08']['method']=='r08' and plan['models']['R08'].get('mode','normal')=='normal'
 assert not plan['models']['R08'].get('role')
 return sha_file(f)
def collect(plan):
 files={ROOT/f for f in SEALS}
 files.update(C.glob('*.py'));files.update(C.glob('*.sh'))
 files.update([ROOT/f for f in ('register8.py','compare8.py')])
 files.update([ROOT/'rival/grid8'/f for f in ('gridapi8.py','gridnet8.py','gridtrain8.py','dialoggrid8.py','gridA.pt','gridB.pt')])
 files.update([ROOT/'fixed/pcm8.json',ROOT/'recipe.json',ROOT/'core/settingsFinal8.json'])
 files.update(ROOT/'panel'/f for f in ('hearscore8.py','widescore8.py','score8.py','quality8.py','side8.py'))
 for panel in set(plan['panels'])|set(plan['sound_panels']):
  files.update([path8(panel),bank8(panel)])
  if panel=='gloss':files.add(bank8(panel,'rival'))
 files.update([ROOT/'sets/cleandev.ids',ROOT/'sets/cleantrain.ids'])
 files.update(ROOT/k for k in plan['inputs'])
 for p in files:
  assert p.is_file() and 'reserve' not in p.name and not p.name.endswith('gold.jsonl')
 return {relative(f):item(f) for f in sorted(files)}
def preflight():
 LOCK.mkdir(exist_ok=True,mode=0o700)
 covered()
 print('[SOFTWARE]',versions())
 print('[COVERAGE]',len(SEALS),sum(SETS.values()))
def check_wave():
 # Spawn a CPU process to avoid loading any historical engine into this interpreter.
 import subprocess
 subprocess.run([sys.executable,'-B','R08/core/pcmcheck8.py'],check=True,
     env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
 data=json.load(open(LOCK/'pcm8.json'))
 assert len(data)==20 and sum(m['counts']['files'] for m in data.values())==5370
 assert all(m['counts']==dict(pcm_identical=m['counts']['files'],files=m['counts']['files']) for m in data.values())
def freeze(path):
 preflight();plan=json.load(open(path));inspect(plan);check_wave()
 from policy8 import produce
 assert produce(json.load(open(C/'settingsFinal8.json')))==plan
 from orchestrate8 import validated
 jobs,tables=validated(plan)
 print('[PLANNED]',len(jobs),len(tables))
 if 'natural_sha' in plan:
  import subprocess
  subprocess.run([sys.executable,'-B','R08/natural/natseal8.py',plan['natural_sha']],check=True,
   env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
 assert not (ROOT/'formal'/plan['label']).exists()
 for t in plan['tables']:
  if t['type']=='meaning':
   q=ROOT/'meaning'/('audit_'+t['name'])
   assert not q.exists() and not q.is_symlink()
  if t['type']=='natural':
   q=ROOT/'natural'/(t['panel']+'_score.json')
   assert not q.exists() and not q.is_symlink()
 lock=LOCK/(plan['label']+'.json');assert not lock.exists()
 assert path.resolve()==(ROOT/'recipe.json').resolve()
 package=dict(plan=plan,prior=SEALS,versions=versions(),decision_sha=decision(plan),recipe_sha=sha_file(path),files={**history(),**collect(plan)})
 print('[FROZEN-POLICY]',package['recipe_sha'],package['decision_sha'])
 assert not (LOCK/(plan['label']+'.sha256')).exists()
 package['time_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
 sig=immutable(lock,package)
 with open(LOCK/(plan['label']+'.sha256'),'x') as fp:fp.write(sig+'  R08/fixed/'+lock.name+'\n')
 print('[FROZEN]',plan['label'],sig,len(package['files']))
 assert verify(sig)==plan
def verify(sig,full=False):
 assert re.fullmatch('[a-f0-9]{64}',sig)
 targets=[p for p in LOCK.glob('*.sha256') if p.read_text().split()[0]==sig]
 assert len(targets)==1
 path=targets[0].with_suffix('.json')
 assert sha_file(path)==sig
 d=json.load(open(path))
 assert d['prior']==SEALS and d['versions']==versions()
 assert (A/'model').resolve()==(V/'guard51/model').resolve()
 plan=d['plan'];inspect(plan);validate(d['files'],full)
 if full:check_wave()
 assert d['decision_sha']==decision(plan)
 assert d['recipe_sha']==sha_file(ROOT/'recipe.json')
 assert json.loads((ROOT/'recipe.json').read_text(encoding='utf8'))==plan
 return plan
if __name__=='__main__':
 os.umask(0o077)
 if sys.argv[1]=='history':preflight();history()
 elif sys.argv[1]=='check':preflight()
 elif sys.argv[1]=='freeze':freeze(Path(sys.argv[2]))
 elif sys.argv[1]=='verify':print('[VERIFIED]',verify(sys.argv[2],full=True)['label'])
 else:raise ValueError('command')

