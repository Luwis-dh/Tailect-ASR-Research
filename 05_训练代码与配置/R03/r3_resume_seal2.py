"""Extra inventory for immutable dependencies outside the experiment pointers.
Hash only. Do not read any held-out test file or export row-level records."""
from pathlib import Path as P
import os,socket,json
from r3_seal4 import raw, keep, hashfile, measure
assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
root=P.cwd()
assert root==P('/root/autodl-tmp/tt_asr_R01')
os.umask(0o077)
auth=P('state/R03_delivery_inventory.json')
assert hashfile(auth)=='aed0eae0ca1a9102afcbee7153815ab8f23cfd1504d9c2f9693b2947588564c5'
files={}
def add(f,h=None):
 f=P(f)
 assert f.resolve()==f.absolute() and f.is_file() and not f.name.startswith('test') and '_test' not in f.name
 key=str(f)
 if key not in files:files[key]=measure(f)
 if h:assert files[key]['sha256']==h
for tag,step in [('R03_E0',0),('R03_E3',0),('R03_E4',0),('R02_J2',3600)]:
 t=P('runs')/tag
 for name in ('config.json','best_proxy.json','latest.json','metrics.jsonl'):add(t/name)
 s=t/'checkpoints'/('step-%08d'%step)
 f=s/'checksums.json'
 add(f)
 z=raw(f);assert {'adapter.safetensors','state.pt'}<=z.keys()
 for k,v in z.items():
  assert P(k).name==k
  add(s/k,v)
for k in ['runs/R03_signal/config.json','runs/R03_signal/scores.jsonl','runs/R03_E4check/summary.json','runs/R03_F2_pre/summary.json','runs/R03_F0_pre2/summary.json','runs/R02_audit/train_private.json','runs/R02_audit/validation_private.json','runs/R02_audit/train.ids','runs/R02_audit/validation.ids','runs/R02_C1/lineage.json','runs/R03_Delay/summary.json','env.sh','adapt.py','r3_pairs.py','r3_wide.sh','r3_wide.py','r3_train.py','r3_dense.py','r3_cover.py','r3_wide2.py',__file__]:
 add(P(k).name if k==__file__ else k)
q=raw('runs/R03_F1/config.json')
assert q['data']['comparison']==hashfile('runs/R03_E4/config.json')
assert q['data']['scores']==files['runs/R03_signal/scores.jsonl']['sha256']
assert q['data']['root_adapter']==hashfile('runs/R02_C1/checkpoints/step-00000480/adapter.safetensors')
for k,v in q['data']['manifest'].items():
 assert k in ['train','validation']
 add(root.parent/'tiantai_ready_1214'/(k+'.jsonl'),v)
for k,v in q['base'].items():
 assert P(k).name==k
 add(root.parent/'Qwen3-ASR-1.7B'/k,v)
assert files['runs/R03_Delay/summary.json']['sha256']=='5823316751378fc4cbe11ed3022d52a4cb80241ac3a304210ef17a135649b8fe'
out=P('state/R03_dependencies.json')
keep(out,json.dumps(dict(root=str(root),previous=hashfile(auth),files=files),sort_keys=True,indent=2).encode())
print('[DEPENDENCIES]',len(files),hashfile(out))