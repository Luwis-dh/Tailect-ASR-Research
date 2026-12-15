"""Reconcile claims across the archive, single-stream supplement and word-level export."""
import json,csv
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'实测'
def rd(n):return json.loads((R/(n+'.json')).read_bytes())
def main():
 a=list(csv.DictReader((R/'出厂64词.csv').open(encoding='utf-8-sig')))
 def total(key):
  x=[r[key].split('/') for r in a if r[key]]
  return tuple(sum(map(int,v)) for v in zip(*x))
 assert len(a)==64
 for p,head,num,den,models in [('fresh','新句_','extended','eligibleN',dict(V51=1774,R06=1783,tutor=1805,R07=1808,wrong=1773)),('foil','干扰定向_','targeted','targetN',dict(V51=10,R06=8,tutor=14,R07=10,wrong=11))]:
  t=rd(p+'.brief')
  for k,hits in models.items():
   d=t[k]['all'];assert total(head+k)==(d[num],d[den]) and d[num]==hits
  assert sum(int(x[head[:2]+'_新增额外词']) for x in a)==t['R07']['all']['extra_added']
 print('64 words and 10 test conditions OK')
 assert rd('oracle')['R07']['hit']==rd('oracle')['oracle']['hit']==461
 single=rd('single')
 for p,n in [('fresh',103),('foil',28)]:
  t=single[p];assert t['one_R07']['n']==n
  assert t['batch_R07']['extra_gain']==t['one_R07']['extra_gain']
  assert t['one_R07']['extended_gain']==sum(u['single_new'] and not u['single_old'] for u in t['individual_gains'])
 gains=single['fresh']['individual_gains']
 assert sum(u['single_new'] and u['single_old'] for u in gains)==5
 assert sum(not u['single_new'] and not u['single_old'] for u in gains)==3
 for k,x in single['cold'].items():
  d=x['stats'];assert sum(v[0] for v in x['words'].values())==d['expanded']
  assert d['rows']==250 and d['targetN']==150 and d['nword']==50
  print('single',k,d['expanded'],d['target'],d['err'],x['incomplete'],x['different'])
 for part in ['speed','active']:
  b=rd(part)['summary'];base=b['V51'];new=b['R07']
  print(part,'time overhead %',round(100*(new['time']/base['time']-1),3),'MiB',new['peak']-base['peak'])
  assert new['calls']==new['decodes'] and new['n']==new['complete']
if __name__=='__main__':main()
