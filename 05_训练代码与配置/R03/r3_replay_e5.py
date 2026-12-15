"""Check rewound updates 801..897 directly in both E5 logs. No model or corpus required."""
import os,json,hashlib,sys,math
from pathlib import Path as P
if not __debug__:raise RuntimeError('checks required')
def read(name):
 t={}
 for row in (P('logs')/(name+'.log')).read_bytes().splitlines():
  if not row.startswith(b'[METRIC] '):continue
  q=json.loads(row[len(b'[METRIC] '):])
  if q.get('event')=='update':
   assert q['step'] not in t
   t[q['step']]=q
 return t
def digest(obj):
 return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def main():
 os.umask(0o077)
 assert P.cwd()==P('/root/autodl-tmp/tt_asr_R01')
 born=read('R03_E5train');new=read('R03_E5resume')
 assert max(born)==897 and min(new)==801 and 898 in new
 keys=sorted(set(born)&set(new));assert keys==list(range(801,898))
 z={}
 for key in ['lr','tokens','audio_s','micro','samples','loss','grad_norm']:
  aa=[born[k][key]for k in keys];bb=[new[k][key]for k in keys]
  assert all(math.isfinite(x)for x in aa+bb)
  offsets=[abs(x-y) for x,y in zip(aa,bb)]
  z[key]=dict(equal=aa==bb,exact=sum(x==0 for x in offsets),max_abs=max(offsets),
          mean_abs=sum(offsets)/len(offsets),original=digest(aa),resumed=digest(bb))
 value=dict(start=801,n=len(keys),comparison=z,cleared898=True,all_equal=all(x['equal']for x in z.values()))
 out=P('runs/R03_E5/replay.json')
 if out.exists():assert json.loads(out.read_bytes())==value
 else:
  with out.open('x') as f:json.dump(value,f,sort_keys=True)
 print('[E5 REPLAY]',len(keys),{k:q['max_abs'] for k,q in z.items()})
if __name__=='__main__':main()
