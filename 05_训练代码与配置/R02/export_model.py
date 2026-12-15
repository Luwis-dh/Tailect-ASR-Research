"""Export from original shards and verified adaptation. Never load comparator here."""
from panel import *
import shutil,os
import datetime
from safetensors import safe_open
def export(step,extra):
 assert (DEP/'.R02').read_text()=='R02 runtime'
 assert not (DEP/'MODEL.json').exists() and not P('state/frozen.json').exists()
 for f,h in read(A/'hashes.json').items():
  if f.startswith('Qwen3-ASR-1.7B/'):assert digest(ROOT/f)==h
 path=ckpt(step)
 if extra:
  assert read(C/'config.json')['data']['parent']['step']==step
  path=C/'checkpoints'/('step-%08d'%extra)/'adapter.safetensors'
 with safe_open(path,framework='pt',device='cpu') as s:
  meta=s.metadata()
 assert int(meta['step'])==(extra or step)
 expected=hashlib.sha256(json.dumps(read(J/'config.json')['base'],ensure_ascii=False,allow_nan=False,sort_keys=True).encode()).hexdigest()
 assert meta['base_sha256']==expected
 w=merge(load(B),path)
 stage=DEP/'staging'
 stage.mkdir(exist_ok=False)
 # Rebuild offline shards preserving upstream architecture, tokenizer and tied aliases.
 from safetensors.torch import save_file
 index=read(B/'model.safetensors.index.json')
 state=w.model.state_dict();names=set(index['weight_map']);assert names==set(state),(len(names),len(state))
 for fn in sorted(set(index['weight_map'].values())):
  data={k:state[k].detach().to('cpu',copy=True).contiguous() for k in sorted(names) if index['weight_map'][k]==fn}
  save_file(data,stage/fn,metadata={'format':'pt'})
  del data
 for f in B.iterdir():
  if f.suffix in ('.txt','.json','.md'):shutil.copy2(f,stage/f.name)
 os.rename(stage,DEP/'model')
 for name in ('transcribe.py','engine.py','run.sh','test_cpu.py','policy.json'):
  shutil.copy2(name,DEP/name)
 (DEP/'run.sh').chmod(0o700)
 info=dict(step=step,extra=extra,parent='Qwen3-ASR-1.7B',adapter=digest(path),
           model={f.name:digest(f) for f in (DEP/'model').iterdir()},
           script={n:digest(DEP/n) for n in ('engine.py','transcribe.py','policy.json','run.sh')},
           timestamp=datetime.datetime.now().astimezone().isoformat())
 write(DEP/'MODEL.json',info)
 print('[EXPORTED]',step,extra,info['adapter'])
if __name__=='__main__':export(int(sys.argv[1]),int(sys.argv[2]))