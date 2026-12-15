from pathlib import Path as P
import json,sys,os,subprocess,shutil
root=P('/root/autodl-tmp/Tiantai_ASR_R02')
assert not P('state/frozen.json').exists()
shutil.copy2('session.py',root/'session.py')
def path(i):return next(json.loads(s)['audio'] for j,s in enumerate(open('/root/autodl-tmp/tiantai_ready_1214/validation.jsonl'),1) if j==i)
ids=[2071,4245,637,2071,3968]
env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',PATH='/usr/bin:/bin')
r=subprocess.run([root/'runtime/bin/python','-u',root/'session.py'],cwd=root,env=env,text=True,capture_output=True,timeout=210,input=''.join(json.dumps(dict(audio=path(i)))+'\n' for i in ids))
if r.returncode:print('[ERROR]',r.stderr[-600:]);sys.exit(1)
out=list(map(json.loads,r.stdout.splitlines()))
assert len(out)==len(ids)
summary=[{k:x.get(k) for k in ['complete','elapsed','load_seconds','error','unclear_segments']} for x in out]
assert out[0]['text']==out[3]['text']
assert all(x['complete'] for x in out)
P('runs/R02_smoke/warm.json').write_text(json.dumps(summary))
print('[WARM]',summary)