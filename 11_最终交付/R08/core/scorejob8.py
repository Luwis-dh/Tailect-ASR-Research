"""A single frozen comparison table. Re-entrant by signature and by table, with no phone row output.
Run using the same cwd as freeze8. Sealed scoring modules remain unmodified.
"""
from freeze8 import verify,immutable,ROOT,sha_file
from run8 import with_lock
from pathlib import Path
import os,sys,json,subprocess,traceback,time,re
def checks(plan,signature,panel,method):
 folder=ROOT/'formal'/plan['label']/panel
 assert method in plan['panels'][panel]
 p=folder/(method+'.jsonl')
 v=json.load(open(folder/(method+'.summary.json')))
 k=json.load(open(folder/(method+'.identity')))
 assert k['run']==signature and k['panel']==panel and k['spec']==plan['models'][method] and k['model']==method and not k['limit']
 assert v['outputs']==sha_file(p)
 return p
def scores(plan,sig,panel,method):
 meta=plan['sound'][method]
 family=(plan['sound'][meta['source']] if meta.get('swap') else meta)['family']
 folder=ROOT/'formal'/plan['label']/'hear'/family/panel
 f=folder/(method+'.npz')
 assert panel in plan['sound_panels'] and f.exists()
 d=json.load(open(folder/'completed.json'))
 assert d['signature']==sig and d['hashes'][f.name]==sha_file(f)
 return str(f)
def dependencies(plan,task):
 from orchestrate8 import needs
 base=ROOT/'formal'/plan['label']
 out={}
 for kind,p,key in sorted(set(needs(plan,task))):
  if kind=='text':
   files=[base/p/(key+ext) for ext in ['.identity','.summary.json','.jsonl']]
  else:
   assert kind=='hear'
   files=[base/'hear'/key/p/'completed.json']
  for f in files:
   assert f.is_file() and f.resolve().is_relative_to(base.resolve()) and not f.is_symlink()
   out[str(f.relative_to(ROOT))]=sha_file(f)
 assert out
 return out
def job(plan,sig,task):
 panel=task['panel'];kind=task['type'];name=task['name']
 keys=task.get('keys',[])
 assert name.isascii() and re.fullmatch(r'[A-Za-z0-9_.-]+',name) and '..' not in name
 tables=ROOT/'formal'/plan['label']/'tables'
 tables.mkdir(exist_ok=True,parents=True,mode=0o700)
 with with_lock(tables/(name+'.lock')):
  ready=tables/(name+'.complete')
  if ready.exists():
   result=json.load(open(ready))
   assert result['signature']==sig and result['table']==task
   assert result['inputs']==dependencies(plan,task)
   for f,h in result['files'].items():assert sha_file(ROOT/f)==h
   print('[RETAIN8]',name);return
  output=tables/(name+'.json');outputs=[output]
  extra=tables/(name+'.private.json')
  def handles():
   aliases=task.get('aliases',keys)
   return [a+'='+str(checks(plan,sig,panel,k)) for a,k in zip(aliases,keys,strict=True)]
  if kind in ('main','side','quality'):
   pr={'main':'score8','side':'side8','quality':'quality8'}[kind]
   fn=ROOT/'panel'/(pr+'.py');args=[panel,*handles()]
  elif kind in ('audio','wide'):
   fn=ROOT/'panel'/('hearscore8.py' if kind=='audio' else 'widescore8.py')
   args=[panel] if kind=='audio' else []
   panels=[panel] if kind=='audio' else ['wideA','wideB']
   for k in keys:
    value=plan['sound'][k]['cut']
    args.append(k+'='+','.join(['none' if value is None else str(value)]+[scores(plan,sig,p,k) for p in panels]))
  elif kind=='slip':
   assert panel in ('core','cut')
   fn=ROOT/'core/slip8.py';args=[sig,panel]
  elif kind=='continuity':
   assert panel in ('core','cut','general','phone') and keys==['V51','R06','R07','R08']
   fn=ROOT/'continuity/check8.py';args=[sig,panel]
   if panel!='phone':outputs.append(extra)
  elif kind=='spoken':
   fn=ROOT/'spoken/assess8.py';args=handles()
  elif kind=='gloss':
   fn=ROOT/'spoken/gloss/judge_gloss.py';args=handles()
  elif kind=='meaning':
   fn=ROOT/'meaning/score.py';args=handles();output=name
   outputs=[ROOT/'meaning'/('audit_'+name)/f for f in ['summary.json','items.jsonl']]
  elif kind=='natural':
   assert panel in ('natural','scarce')
   fn=ROOT/'natural/natscore8.py'
   args=[panel,'--seal',plan['natural_sha'],'--text']
   for k in ['V51','R06','R07','R08','Script','Swap']:
    loc='phone' if k in ('V51','R06') else panel
    args.append(k.lower()+'='+str(checks(plan,sig,loc,k)))
   args.append('--sound')
   for a,k in [('r07','r07'),('primary',plan['primary']),('swap',plan['primary']+'_swap')]:
    args.append(a+'='+str(plan['sound'][k]['cut'])+','+scores(plan,sig,panel,k))
   outputs=[ROOT/'natural'/(panel+'_score.json')]
  elif kind=='alias':
   fn=ROOT/'core/aliasjudge8.py';args=[sig,panel]
   assert name==panel+'.alias'
  elif kind=='ledger':
   fn=ROOT/'lexexport/words8.py';args=[sig]
   assert name=='wordbook';outputs.append(tables/'wordbook.audit.json')
  else:raise ValueError('table')
  if kind not in ('alias','natural'):args.extend(['--out',str(output)])
  if task.get('detail'):
   assert panel!='phone' and kind in ('main','audio','gloss')
   outputs.append(extra);args.extend(['--private',str(extra)])
  if panel=='phone':assert kind in ('main','side','audio','continuity') and not task.get('detail')
  # Record ownership BEFORE writing a single byte outside our formal directory.
  # If a stopped scorer left incomplete, unsealed files, retain a copy of each one.
  # Never replace an old result or a completed table.
  external=kind in ('natural','meaning')
  marker=tables/(name+'.origin')
  manifest=dict(signature=sig,table=task,paths=[str(p.relative_to(ROOT)) for p in outputs],inputs=dependencies(plan,task))
  if not marker.is_file():assert all(not p.exists() and not p.is_symlink() for p in outputs)
  immutable(marker,manifest)
  leftovers=[f for f in outputs if f.exists()]
  if leftovers:
   aside=tables/'unfinished'/(name+'-'+str(time.time_ns()))
   aside.mkdir(mode=0o700,parents=True)
   for f in leftovers:
    assert (f.parent==tables or external and f.parent in (ROOT/'natural',ROOT/'meaning'/('audit_'+name)))
    assert f.resolve().is_relative_to(ROOT.resolve()) and f.parent.resolve()==f.parent
    assert f.is_file() and not f.is_symlink()
    f.rename(aside/f.name)
  assert all(not f.exists() and not f.is_symlink() for f in outputs)
  t=time.monotonic()
  # Never return diagnostics that might contain paths, caller text or snippets.
  result=subprocess.run([sys.executable,'-B','-u',str(fn),*args],stdout=subprocess.PIPE,stderr=subprocess.PIPE,
   env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
  if result.returncode:
   if panel not in ('phone','natural','scarce'):
    for s in result.stdout.decode(errors='replace').splitlines():
     if s.startswith('[ERROR]'):print(s[:155])
    for s in result.stderr.decode(errors='replace').splitlines():
     match=re.search('File .*?/([a-zA-Z0-9_]+[.]py).*, line ([0-9]+)',s)
     if match:print('[FAIL8]',*match.groups())
   raise RuntimeError('score command failed')
  files={str(p.relative_to(ROOT)):sha_file(p) for p in outputs}
  assert manifest['inputs']==dependencies(plan,task)
  print('[TABLE8]',name,len(files),round(time.monotonic()-t,3),immutable(ready,dict(signature=sig,table=task,files=files,inputs=manifest['inputs'])))
def execute(sig,name):
 os.umask(0o077)
 plan=verify(sig)
 tasks=[x for x in plan['tables'] if x['name']==name]
 assert len(tasks)==1
 job(plan,sig,tasks[0])
if __name__=='__main__':
 try:execute(*sys.argv[1:])
 except Exception as e:
  print('[ERROR]',type(e).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(e.__traceback__)])
  sys.exit(1)

