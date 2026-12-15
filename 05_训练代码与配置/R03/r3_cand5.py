"""Candidate identities and deterministic merge. Pinned local project files only."""
import sys,re,json,hashlib,os,time
from pathlib import Path as P
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import r3_split as sp
import r3_reviewengine,r3_stream
import r3_dev as dev
ac=sp.ac
def checkpoint(tag,step='best'):
 if re.fullmatch('R03_E[a-zA-Z0-9_]+',tag):return dev.checkpoint(tag,step)
 assert tag in ('R03_F0','R03_F1','R03_F2')
 root=P('runs')/tag
 cfg=ac.read(root/'config.json');d=cfg['data']
 assert d['format']=='R03-fc-dense-v1' and d['scale']==.1 and d['parent']=='R02_C1'
 assert d['root_adapter']=='381d237960c159adf89d14a66a012520c09c6bd03122b70bceb0cf6efac062ec'
 assert d['comparison']==ac.digest('runs/'+({'R03_F0':'R03_E0','R03_F1':'R03_E4','R03_F2':'R03_E3'}[tag])+'/config.json')
 if step in ('best','latest'):
  q=ac.read(root/('best_proxy.json' if step=='best' else 'latest.json'))
  assert q['verified_reload']
  ckpt=root/q['path']
  assert ac.read(ckpt/'checksums.json')==q['hashes']
 else:ckpt=root/'checkpoints'/('step-%08d'%int(step))
 assert ckpt.resolve().parent==(root/'checkpoints').resolve()
 path=ckpt/'adapter.safetensors'
 sha=ac.digest(path)
 assert sha==ac.read(ckpt/'checksums.json')[path.name]
 with safe_open(str(path),framework='pt',device='cpu') as f:
  meta=f.metadata()
  assert meta['format']==d['format'] and float(meta['dense_multiplier'])==d['scale']
  assert meta['base_sha256']==hashlib.sha256(json.dumps(cfg['base'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
  assert len(f.keys())==320
 return path,dict(tag=tag,sha256=sha,step=int(meta['step']),signature=meta['signature'])
def describe(tag,step='best',runtime=True):
 deps=[__file__,ac.__file__,'probe.py','policy.json','engine.py',dev.__file__]
 if tag in ('vcontrol','bcontrol'):
  deps+=[r3_reviewengine.__file__,r3_stream.__file__]
  d={'weights':sp.modelstamp(ac.B if tag=='bcontrol' else ac.V),'same_pipeline':True}
 elif tag in ('v51','base','vguard'):
  d={'weights':sp.modelstamp(ac.B if tag=='base' else ac.V)}
 elif tag in ('r02','release'):
  d=ac.read(ac.DEP/'MODEL.json')
  assert all(ac.digest(ac.DEP/'model'/f)==h for f,h in d['model'].items())
  assert ac.digest(ac.DEP/'policy.json')==ac.digest('policy.json')
 elif re.fullmatch('R03_[EF][a-zA-Z0-9_]+',tag):
  deps+=[r3_reviewengine.__file__,r3_stream.__file__]
  path,z=checkpoint(tag,step)
  cfg=ac.read(P('runs')/tag/'config.json')
  assert all(ac.digest(ac.B/f)==h for f,h in cfg['base'].items())
  d=dict(adapter=z,base=cfg['base'])
 else:raise ValueError('unknown model')
 return dict(tag=tag,model=d,scripts={P(f).name:ac.digest(f) for f in deps} if runtime else {})
@torch.no_grad()
def merge(w,path):
 with safe_open(str(path),framework='pt',device='cpu') as f:
  meta=f.metadata()
 if meta['format']=='R03-expanded-scale2':return ac.merge(w,path)
 assert meta['format']=='R03-fc-dense-v1' and float(meta['dense_multiplier'])==.1
 sd=load_file(str(path),device='cpu')
 assert ac.digest(path)==ac.read(path.parent/'checksums.json')[path.name]
 mods=dict(w.model.named_modules())
 applied=set();dense=set();lora=set()
 for key,t in sd.items():
  if key.endswith('.A'):
   name=key[:-2]
   assert name not in dense
   delta=(sd[name+'.B'].float()@t.float())*2
   applied.add(name+'.B')
   lora.add(name)
  elif key.endswith('.delta'):
   name=key[:-6]
   assert re.fullmatch(r'thinker\.audio_tower\.layers\.(1[6-9]|2[0-3])\.fc[12]',name)
   assert name not in lora
   dense.add(name);delta=t.float()*.1
  else:continue
  m=mods[name]
  assert isinstance(m,torch.nn.Linear) and m.weight.shape==delta.shape and torch.isfinite(delta).all()
  if int(meta['step'])==0 and key.endswith('.delta'):assert not torch.count_nonzero(delta)
  m.weight.copy_((m.weight.cpu().float()+delta).to(m.weight.dtype));applied.add(key)
 assert set(sd)==applied and len(dense)==16 and len(lora)==152
 return w
def factory(tag,step='best',extra=None):
 if extra is not None:step='best'
 if tag in ('vcontrol','bcontrol'):
  return r3_stream.Engine(wrapper=ac.load(ac.B if tag=='bcontrol' else ac.V),cfg=ac.read('policy.json'))
 if tag in ('v51','base','r02','release','vguard'):
  return ac.make('release' if tag=='r02' else tag,3600,480)
 path,q=checkpoint(tag,step)
 print('[CKPT]',q)
 return r3_stream.Engine(wrapper=merge(ac.load(ac.B),path),cfg=ac.read('policy.json'))
def compare_initial():
 # Deterministic pure CPU comparison after rounding to bf16. No dependency on GPU batch.
 e,_=checkpoint('R03_E3','0');f,_=checkpoint('R03_F2','0')
 x=load_file(str(e),device='cpu');y=load_file(str(f),device='cpu')
 assert len(x)==336 and len(y)==320 and len(set(x)&set(y))==304
 for k in set(x)&set(y):assert torch.equal(x[k],y[k])
 for k in set(x)-set(y):
  assert ('.fc1.' in k or '.fc2.' in k) and k[:-2]+'.delta' in y
  if k.endswith('.B'):assert not torch.count_nonzero(x[k])
 for k in set(y)-set(x):assert k.endswith('.delta') and not torch.count_nonzero(y[k])
 print('[PASS] shared tensors identical, all different maps are zero')
if __name__=='__main__':
 assert __debug__ and len(sys.argv)>1
 if sys.argv[1]=='--initial':compare_initial()
 else:
  for name in sys.argv[1:]:print(name,sp.seal(describe(name)))
