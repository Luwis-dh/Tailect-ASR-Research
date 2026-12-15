"""Sealed hold-out access contract. All runtime files and manifests must belong to this freeze."""
from pathlib import Path as P
import json,hashlib,os
DEP=P('/root/autodl-tmp/Tiantai_ASR_R02')
S=P('state/frozen.json')
REQUIRED={'accept.py','contract.py','audit_sealed.py','R02_metrics.py','panel.py','probe.py','adapt.py','engine.py','policy.json','protocol.json','freeze.py','runs/R02_audit/train.ids','runs/R02_audit/validation.ids','runs/R02_J2/config.json','../tiantai_ready_1214/train.jsonl','../tiantai_ready_1214/validation.jsonl'}
REQUIRED.update(['env.sh','acceptance.sh','evidence.py','runs/R02_audit/dev.json','runs/R02_audit/hashes.json','../tiantai_ready_1214/long_validation.jsonl','../tiantai_ready_1214/long_train.jsonl',str(DEP/'session.py')])
REQUIRED.update('runs/R02_audit/'+k+'_private.json' for k in ['train','validation','long_train','long_validation'])
def sha(p):
 with P(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check():
 if not __debug__ or not S.is_file():raise RuntimeError('test_locked')
 f=json.loads(S.read_text())
 required=REQUIRED|{str(DEP/q) for q in ('MODEL.json','policy.json','engine.py','transcribe.py','model/config.json')}
 if not (f.get('stage')=='frozen' and f['step']>=900 and f['extra']>=0 and required<=set(f['files'])):raise RuntimeError('invalid_freeze')
 if not any(k.startswith(str(DEP/'model')) and k.endswith('.safetensors') for k in f['files']):raise RuntimeError('missing_weights')
 for p,h in f['files'].items():
  if sha(p)!=h:raise RuntimeError('changed '+p)
 return f