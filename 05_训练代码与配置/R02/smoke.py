"""Smoke test the private deployment with no project PYTHONPATH or training environment."""
import os,sys,json,time,subprocess,tempfile,hashlib
from pathlib import Path as P
root=P('/root/autodl-tmp/Tiantai_ASR_R02')
d=root.parent/'tiantai_ready_1214'
dest=P('runs/R02_smoke')
dest.mkdir(exist_ok=True)
def audio(split,i):
 assert split in ['validation','long_validation']
 return next(json.loads(s)['audio'] for n,s in enumerate((d/(split+'.jsonl')).open(),1) if n==i)
env=dict(os.environ)
for k in ('VIRTUAL_ENV','PYTHONPATH','PYTHONHOME'):env.pop(k,None)
env['PATH']='/usr/bin:/bin'
env['PYTHONNOUSERSITE']='1'
env['PYTHONDONTWRITEBYTECODE']='1'
def run(command):
 return subprocess.run(command,cwd=root,env=env,capture_output=True,text=True,timeout=190)
p=run([root/'runtime/bin/python',root/'test_cpu.py'])
assert p.returncode==0,(p.stderr[-500:],p.stdout[-120:])
safe=[]
for tag,s,i in [('short','validation',2071),('idiom','validation',4245),('two_questions','validation',637),('long','long_validation',1)]:
 result=run(['bash',root/'run.sh',audio(s,i),'--json'])
 if result.returncode not in (0,2) or not result.stdout:
  print('[ERROR]',tag,result.returncode,result.stderr[-600:].replace(str(audio(s,i)),'[private]'))
  raise SystemExit(1)
 r=json.loads(result.stdout);(dest/(tag+'.json')).write_text(result.stdout)
 row=dict(tag=tag,alias=hashlib.sha256((s+'-'+str(i)).encode()).hexdigest()[:16],complete=r['complete'],error=r['error'],elapsed=r['elapsed'],load=r['load_seconds'],chars=len(r['text']),segments=[{k:v for k,v in x.items() if k!='hyp'} for x in r['segments']])
 if tag!='long':row['example']=r['text']
 safe.append(row)
 print('[SMOKE]',tag,r['complete'],r['error'],r['elapsed'],len(r['segments']),len(r['text']))
 if r['error']:raise RuntimeError('worker failure')
(dest/'summary.json').write_text(json.dumps(safe,ensure_ascii=False,indent=1))
print('[DONE]')