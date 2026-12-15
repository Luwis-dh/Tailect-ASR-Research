"""Model-agnostic attachment of an independent text checker.
A decision can still be made without BERT when explicitly configured."""
from forest8 import checksum,BASE,apply,attach
import numpy as np
def uses(rule):
 return rule and rule['spec'].get('reader')
def add(rule,row,annotation=None):
 if not uses(rule):
  if rule:attach(rule,row)
  return
 if not row['offers'] or 'll' not in row['offers'][0]:return
 from repair8 import make_features
 x=np.hstack([np.stack(make_features(row)),annotation]).astype('float32')
 a=apply(rule['edit'],x);b=apply(rule['term'],x)
 for j,z in enumerate(row['offers']):
  z.update(rule=float(a[j]),term=float(b[j]),mlm=[float(v) for v in annotation[j][:7]])
def additional(rule):
 if not uses(rule):return
 assert rule['spec']['reader']==checksum(BASE/'core/reader8.py')
 from reader8 import Read
 return Read()
def recorded(label,rows,rule):
 src=BASE/'training'/('read8.'+label+'.npz')
 v=np.load(src)
 assert v['sha'].item()==rule['spec']['reader']==checksum(BASE/'core/reader8.py')
 x=v['data'];idx=v['offsets']
 at=0
 for i,r in enumerate(rows):
  assert idx[i]==at
  for y in r['parts']:
   n=sum('ll' in z for z in y['offers'])
   if n:
    assert len(y['offers'])==n
    add(rule,y,x[at:at+n]);at+=n
 assert len(rows)+1==len(idx) and idx[-1]==at==len(x)

