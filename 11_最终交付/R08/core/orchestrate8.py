"""Resumable single-GPU queue. Complete jobs release the shared lock between sessions.
No change of thresholds, routing or weights after freezing. CPU scores use only finished journals.
"""
from freeze8 import verify,ROOT,BASE,immutable,sha_file
from pathlib import Path
from run8 import with_lock
import sys,os,subprocess,time,traceback,json
from concurrent.futures import ThreadPoolExecutor
def families(plan,p):
 a=[]
 for k,v in plan['sound'].items():
  if v.get('swap'):continue
  family=v['family']
  if p in plan['family_panels'][family] and family not in a:a.append(family)
 return a
def gpu_tasks(plan):
 for p in plan['order']:
  if p in plan['sound_panels']:
   for f in families(plan,p):yield ('hear',p,f)
  for k in plan['panels'].get(p,[]):yield ('text',p,k)
def needs(plan,z):
 p=z['panel'];kind=z['type']
 if kind=='ledger':
  for part in ('core','cut','playback'):
   yield ('hear',part,plan['sound'][plan['primary']]['family'])
   for key in ('V51','R06','R07','R08'):yield ('text',part,key)
 elif kind in ('audio','wide','slip'):
  ps=['wideA','wideB'] if kind=='wide' else [p]
  for q in ps:
   for k in z['keys']:
    meta=plan['sound'][k]
    if meta.get('swap'):meta=plan['sound'][meta['source']]
    yield ('hear',q,meta['family'])
 elif kind=='natural':
  yield ('hear',p,'legacy')
  yield ('hear',p,plan['sound'][plan['primary']]['family'])
  for key in ['V51','R06']:yield ('text','phone',key)
  for key in ['R07','R08','Swap','Script']:yield ('text',p,key)
 else:
  keys=plan['renamed'][p] if kind=='alias' else z['keys']
  for k in keys:yield ('text',p,k)
def validated(plan):
 tasks=list(gpu_tasks(plan));assert len(tasks)==len(set(tasks))
 todo={t['name']:set(needs(plan,t)) for t in plan['tables']}
 assert len(todo)==len(plan['tables'])
 for k,v in todo.items():assert v and v.issubset(tasks),(k,v.difference(tasks))
 assert set(plan['order'])==set(plan['panels'])|set(plan['sound_panels'])
 assert set(tasks)==set().union(*todo.values()),set(tasks).difference(set().union(*todo.values()))
 return tasks,todo
def command(job,sig):
 mode,p,k=job
 if mode=='text':return ['flock','R06/gpu.lock',sys.executable,'-uB','R08/core/run8.py',p,k,'--sha',sig]
 if mode=='hear':return ['flock','R06/gpu.lock',sys.executable,'-uB','R08/core/heartrial8.py',p,k,sig]
 if mode=='table':return [sys.executable,'-uB','R08/core/scorejob8.py',sig,k]
 raise ValueError('unknown step')
def completed(root,job):
 typ,p,key=job
 if typ=='text':return (root/p/(key+'.jsonl')).exists() and (root/p/(key+'.summary.json')).exists()
 if typ=='hear':return (root/'hear'/key/p/'completed.json').exists()
 return (root/'tables'/(key+'.complete')).exists()
def run(job,sig,root,repeat=False):
 typ,p,k=job
 if not repeat and completed(root,job):return True
 key='.'.join(job);start=time.monotonic()
 print('[NEXT]',time.strftime('%F %T'),key,flush=True)
 env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
 if typ=='table':env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 protected=p in ('phone','natural','scarce')
 for i in range(2 if typ!='table' else 1):
  dest=root/'tasks'/(key+'.log')
  with open(dest,'ab',buffering=0) as f:
   # The journals inside the instance have 0600 permissions. Only progress is echoed.
   proc=subprocess.Popen(command(job,sig),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
   shown=None
   for line in proc.stdout:
    f.write(line)
    if not line.startswith((b'[STEP8]',b'[RUN8]',b'[END8]',b'[SOUND]',b'[ERROR]',b'[TABLE8]',b'[ACOUSTIC8]')):continue
    if protected:
     tag=line.split()[0]
     if tag==b'[ERROR]' or tag==shown:continue
     shown=tag
     print('[RUN]',key,tag.decode(),round(time.monotonic()-start),flush=True)
    else:print('[RUN]',key,line.decode(errors='replace').strip()[:188],flush=True)
   rc=proc.wait()
  if rc==0 and completed(root,job):
   print('[OK]',key,round(time.monotonic()-start,2),flush=True);return True
  print('[STALLED]',key,i,rc,flush=True)
 return False
def cycle(plan,sig,mode):
 assert mode in ('run','remaining','score','verify','gpu')
 tasks,todo=validated(plan)
 root=ROOT/'formal'/plan['label']
 root.mkdir(mode=0o700,parents=True,exist_ok=True)
 (root/'tasks').mkdir(exist_ok=True,mode=0o700)
 lookup={t['name']:('table',t['panel'],t['name']) for t in plan['tables']}
 edges=list(lookup)
 def status():return sum(completed(root,t) for t in tasks),sum(completed(root,t) for t in lookup.values())
 with with_lock(root/'scheduler.lock'):
  print('[SUITE]',len(tasks),len(edges),status(),flush=True)
  done=set();running={};failed=[]
  def advance(pool):
   if mode=='gpu':return
   for name in edges:
    if name in running or not todo[name].issubset(done):continue
    running[name]=pool.submit(run,lookup[name],sig,root,mode=='verify')
  with ThreadPoolExecutor(2) as pool:
   for job in tasks:
    if mode=='score':ok=completed(root,job)
    else:ok=run(job,sig,root,mode=='verify')
    if not ok:failed.append(job);continue
    done.add(job);advance(pool)
   for name,handle in running.items():
    if not handle.result():failed.append(lookup[name])
  print('[FINISH]',status(),'failed',failed,flush=True)
  got=status();assert got[0]==len(tasks) and not failed
  if mode!='gpu':
   assert got[1]==len(edges)
   verify(sig,full=True)
   for name,j in lookup.items():
    seal=json.load(open(root/'tables'/(name+'.complete')))
    assert seal['signature']==sig
    for key,h in seal['files'].items():assert sha_file(ROOT/key)==h
   from integrity8 import audit
   evidence=audit(plan,sig,tasks)
   summary={'signature':sig,'steps':len(tasks),'outputs':len(edges),'evidence':evidence,
            'tables':{n:sha_file(root/'tables'/(n+'.complete')) for n in lookup}}
   print('[CHECKED]',immutable(root/'finished.json',summary),flush=True)
def main():
 os.umask(0o077)
 mode,sig=sys.argv[1:]
 if mode=='dry':
  tasks,tables=validated(json.load(open(sig)));print('[DRY]',len(tasks),len(tables));return
 plan=verify(sig);cycle(plan,sig,mode)
if __name__=='__main__':
 try:main()
 except Exception as e:
  print('[ERROR]',type(e).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(e.__traceback__)])
  sys.exit(1)

