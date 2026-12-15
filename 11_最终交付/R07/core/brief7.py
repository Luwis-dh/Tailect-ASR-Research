"""Readable compact paired comparison. A row flag is not proof of error."""
import sys,json
from pathlib import Path
R=Path('R07')
def display(p):
 for suf in ['brief','prebrief']:
  path=R/(p+'.'+suf+'.json')
  if path.exists():break
 if not path.exists():return
 z=json.load(open(path));print(p)
 for k,v in z.items():
  if p.startswith('cold'):
   a=v['tables']['all']
   print(k,a['nword'],a['expanded'],a['literal'],a['extra'],a['err'],a['chars'],v['activity']['active'])
   continue
  x=v['all'];g=v['groups']['all'];a=v['activity']
  print(k,x['strict'],x['extended'],'/',x['eligibleN'],x['extended_added'],x['extended_lost'],'FP',x['extra'],x['extra_added'],x['extra_lost'],'trap',x['targeted'],x['targetN'],'cer',x['cer_rate'],g['changed'],g['better'],g['worse'],'active',a['active'],a['maybe_shown'],a['change_shown'],a['change_inref'])
  if k in ['V51','R07']:
   print('parts',[(t,y['extended'],y['eligibleN'],y['extra']) for t,y in v['cohort'].items()],'macro',x['extended_macro'])
   if k=='R07':print('CI',{t:q['ci'] for t,q in v['paired'].get('all',{}).items()})
for p in sys.argv[1:]:display(p)
