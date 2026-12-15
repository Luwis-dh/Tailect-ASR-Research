"""Frozen input paths. There is deliberately no gold writer or transcript input here.
There is no route to the original test or to the future reserve.
"""
from pathlib import Path
import os,sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
HISTORY=ROOT.parent/'R07'
GLOSS=ROOT/'spoken/gloss'
COLD=HISTORY/'panel'
BANKS=ROOT/'banks'
NAT=('natural','scarce')
GOLD_FREE=('core','general','cut','playback','phone','spoken')+NAT
DIAG=('meaning','gloss','cold','proxy')
SEALED=GOLD_FREE+('wideA','wideB')
def sha_file(f):
 with open(f,'rb') as x:return hashlib.file_digest(x,'sha256').hexdigest()
def path8(label):
 if label in NAT:return ROOT/'panel/phone.inputs.jsonl'
 if label in ['meaning','spoken']:return ROOT/label/(label+'.inputs.jsonl')
 if label=='gloss':return GLOSS/'gloss.inputs.jsonl'
 if label=='cold':return COLD/'cold.inputs.jsonl'
 if label=='proxy':return ROOT/'sets/practice.jsonl'
 if label in SEALED:return ROOT/'panel'/(label+'.inputs.jsonl')
 raise ValueError('unknown subset')
def bank8(label,role=None):
 if label not in SEALED+DIAG:raise ValueError('unknown subset')
 if label in ('general','playback','phone','spoken'):label='core'
 if role=='rival':
  assert label=='gloss'
  label='gloss.rival'
 return BANKS/(label+'.json')
def in8(label):
 data=[]
 for line in open(path8(label)):
  row=json.loads(line)
  if label=='proxy':row={k:row[k] for k in ('id','audio')}
  assert set(row)=={'id','audio'}
  data.append(row)
 assert len(set(r['id'] for r in data))==len(data)
 return data
def assignment(label,role=None):
 return json.loads(bank8(label,role).read_text())['config']
def complete_gloss():
 from banks8 import Teacher,readrows,readbank,engine,write_or_check,torch,D
 torch.set_num_threads(2);t=Teacher()
 stock={}
 for name,fingerprint in [('gloss','7e86a84bf709fabe85353d7eab0a428d528835328a775e7dc2274c64788fa6d5'),('gloss.rival','ff5d6839497339e599176c18c3ec28f9156d27aa7cacee3365b35b21a80ac56f')]:
  p=GLOSS/(name+'.refs.jsonl')
  assert sha_file(p)==fingerprint
  z=readrows(p);assert len(z)==12
  entries=[t.teach(v['word'],engine.read_audio(v['audio'])) for v in z]
  cfg=dict(factory=False,entries=entries,disabled=[])
  w,items,_=readbank(cfg,t.encoder.fmt)
  assert len(w)==12
  if not stock:stock={e['word']:e['sound8'] for e in items}
  else:assert set(w)==set(stock) and set(stock.values())=={e['sound8'] for e in items} and not any(stock[e['word']]==e['sound8'] for e in items)
  obj=dict(panel=name,format=t.encoder.fmt,source=fingerprint,query_agnostic=True,total=len(w),config=cfg,record_ids=[v['id'] for v in z])
  dest=BANKS/(name+'.json')
  write_or_check(dest,json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode())
  print('[READY]',name,len(entries),sha_file(dest))
if __name__=='__main__':complete_gloss()

