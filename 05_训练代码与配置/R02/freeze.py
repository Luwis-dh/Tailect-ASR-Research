"""Create a read-only experiment identity. Freeze after development only."""
from contract import *
from datetime import datetime
if not __debug__:raise RuntimeError()
model=json.loads((DEP/'MODEL.json').read_text())
protocol=json.loads(P('protocol.json').read_text())
assert model['step']==protocol['step'] and model['extra']==protocol['extra']
assert protocol['decision'] and protocol['scope']=='all' and protocol['latency']=='single'
A=P('runs/R02_audit')
J=P('runs/R02_J2')
C=P('runs/R02_C1')
dev=json.loads((A/'dev.json').read_text())
j=json.loads((J/'config.json').read_text())
assert sha('adapt.py')==j['script_sha256']
for name in ['train','validation','long_train','long_validation']:
 assert sha(P('../tiantai_ready_1214')/(name+'.jsonl'))==dev[name]['sha256']
for name in ['train','validation']:
 v=sorted(map(int,(A/(name+'.ids')).read_text().split()))
 assert hashlib.sha256(json.dumps(v).encode()).hexdigest()==j['data']['hashes'][name+'_allowlist']
if model['extra']:
 c=json.loads((C/'config.json').read_text())
 assert c['data']['order']==sha(C/'lineage.json')
 assert sha('curriculum.py')==c['data']['driver']
 assert c['data']['parent']['step']==model['step']
assert sha('session.py')==sha(DEP/'session.py')
paths={P(p) for p in REQUIRED}
paths.update(P(p) for p in ('export_model.py','transcribe.py','run.sh','historical.py','select_ids.py','stress.py'))
if model['extra']:paths.update(map(P,['curriculum.py','runs/R02_C1/lineage.json','runs/R02_C1/config.json']))
for k in ('transcribe.py','engine.py','policy.json','run.sh'):
 assert sha(k)==sha(DEP/k)==model['script'][k]
for f,h in model['model'].items():assert sha(DEP/'model'/f)==h
for prefix in (DEP/'model',DEP/'qwen_asr',P('../Tailect_v5.1'),P('../Qwen3-ASR-1.7B')):
 for p in prefix.rglob('*') if prefix.parent==DEP else prefix.iterdir():
  if p.is_file() and p.suffix in ('.safetensors','.py','.json','.txt') and 'trainer' not in p.name:paths.add(p)
paths.update(f for f in DEP.iterdir() if f.is_file())
z={'files':{str(p):sha(p) for p in sorted(paths)},'stage':'frozen','time':datetime.now().astimezone().isoformat(),'step':model['step'],'extra':model['extra']}
with S.open('x') as f:json.dump(z,f,ensure_ascii=False,indent=1)
check();print('[FROZEN]',sha(S),z['time'])