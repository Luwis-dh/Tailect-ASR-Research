"""Revise only local inference policy before freeze. Keep deployed weights unchanged."""
from pathlib import Path as P
import json,shutil,subprocess,os,hashlib
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def read(p):return json.loads(P(p).read_text())
root=P('/root/autodl-tmp/Tiantai_ASR_R02')
assert not P('state/frozen.json').exists()
old=read(root/'MODEL.json');assert old['step']==3600 and old['extra']==480
out=P('runs/R02_live');out.mkdir(exist_ok=True)
if not (out/'D02_MODEL.json').exists():shutil.copy2(root/'MODEL.json',out/'D02_MODEL.json')
shutil.copy2('engine.py',root/'engine.py')
old['script']['engine.py']=sha('engine.py')
old['script']['session.py']=sha('session.py')
(root/'MODEL.json').write_text(json.dumps(old,ensure_ascii=False,indent=1))
env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',PATH='/usr/bin:/bin')
def path(i):
 f='validation' if i>0 else 'long_validation'
 return next(json.loads(s)['audio'] for j,s in enumerate(open('/root/autodl-tmp/tiantai_ready_1214/'+f+'.jsonl'),1) if j==abs(i))
ids=[2071,4245,637,-1,2071,3968,4673]
paths=[path(i) for i in ids]+[str(P('runs/R02_pressure/white.wav').resolve())]
r=subprocess.run([root/'runtime/bin/python','-u',root/'session.py'],cwd=root,env=env,text=True,capture_output=True,timeout=240,input=''.join(json.dumps(dict(audio=s))+'\n' for s in paths))
if r.returncode:print('[ERROR]',r.stderr[-600:]);sys.exit(1)
actual=list(map(json.loads,r.stdout.splitlines()))
assert len(actual)==len(paths)
(out/'actual_private.json').write_text(r.stdout)
summary=[]
for i,x in enumerate(actual):
 t={k:x.get(k) for k in ['complete','elapsed','load_seconds','error','unclear_segments']}
 t['case']=(ids+['white'])[i];t['segments']=[{k:v for k,v in s.items() if k!='hyp'} for s in x['segments']]
 if i!=5:t['example']=x['text']
 summary.append(t)
print('[WARM]',[(a['complete'],a['elapsed'],len(a['segments'])) for a in summary])
assert actual[0]['text']==actual[4]['text'] and all(r['complete'] for r in actual)
assert not actual[-1]['text'].replace('[听不清]','').strip()
p=subprocess.run(['bash',root/'run.sh',path(-1),'--json'],cwd=root,env=env,capture_output=True,text=True,timeout=160,check=True)
cold=json.loads(p.stdout)
print('[COLD]',cold['elapsed'],cold['complete'],cold['text']==actual[3]['text'])
(out/'summary.json').write_text(json.dumps(dict(warm=summary,cold_long=cold),ensure_ascii=False,indent=1))