"""Check planned examples on the host CPU. No generation or changes to parameters."""
import sys,random,json,hashlib,numpy as np
from pathlib import Path as P
import r3_train as m
from collections import Counter
from transformers import AutoTokenizer
def main():
 z=m.Study('evidence','R02_C1',3505)
 z.tok=AutoTokenizer.from_pretrained(str(m.a.BASE),local_files_only=True)
 ids=m.a.read_ids(m.A/'train.ids')
 meta=m.a.read_obj(m.A/'train_private.json');z.meta=meta
 z.byid={i:(i,m.a.source(x['audio']),x['audio'],x['text'][len(m.a.TAG):]) for i,x in enumerate(map(json.loads,(m.a.DATA/'train.jsonl').open()),1) if i in ids}
 n=40960
 plan,counts=m.rp.schedule(z.byid,meta,n,3505)
 path=P('runs/R03_signal/scores.jsonl')
 size=path.stat().st_size
 with path.open('rb') as f:
  for l in f.read(size).splitlines(True):
   if l.endswith(b'\n'):
    x=json.loads(l);z.scores[x[0]]=x[7:]
 all_info=Counter();units=[];per_source={};actual=Counter()
 m.a.DUR={}
 for j,item in enumerate(plan):
  kind,ix,*_=item
  key=z.byid[ix[0]][1] if len(ix)==1 else kind
  m.a.DUR[-j-1]=m.rp.duration(item,meta)
  r=(-j-1,key,item,m.rp.assemble(item,z.byid))
  units.append(r)
  if len(ix)==1 and ix[0] not in z.scores:continue
  tail=z.tok.encode(r[3],add_special_tokens=False)+[151645]
  assert len(tail)>1 and not set(tail[:-1]).intersection({151645,151643,151644,151704,151676})
  vals,pos=z.factors([r],[tail])
  assert len(tail)==len(vals) and min(vals)>0 and max(vals)<2 and all(i>0 and i<len(tail)-1 for i in pos)
  if actual[key]<50 or j%113==0:
   y=z.audio(r);assert len(y)<=480000
   actual[key]+=1
  all_info.update(checked=1,joins=len(ix)-1,margin_applied=len(pos),tokens=len(tail),attenuated=sum(w<.75 for w in vals))
  per_source.setdefault(key,Counter()).update(tokens=len(tail),examples=1,gain=sum(vals),attenuated=sum(w<.75 for w in vals))
 print('[WEIGHTS]',dict(all_info))
 m.a.FIXED_SIZE=32
 full=m.a.sample_at(units,0,n,3505,{})
 assert sorted(x[0] for x in full)==list(range(-n,0))
 for i in [0,32,3840,15040,35136,n-32]:
  assert full[i:i+32]==m.a.sample_at(units,i,32,3505,{})
 out=dict(prefix=len(z.scores),units=n,counts=counts,tested=dict(all_info),per_source=per_source,decoded=dict(actual),order_sha256=hashlib.sha256(str([x[0] for x in full]).encode()).hexdigest())
 m.rp.dump('state/R03_precheck.json',out)
 print('[PASS]',sum(actual.values()),out['order_sha256'])
if __name__=='__main__':main()
