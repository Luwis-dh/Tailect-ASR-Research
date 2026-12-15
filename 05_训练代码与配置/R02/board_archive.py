"""Retain the two measured training phases on the live R01 monitor at handoff."""
import json
from pathlib import Path as P
target=P('runs/R02_archive')
target.mkdir(exist_ok=True)
records=[]
for run,n in [('R02_J2',3600),('R02_C1',480)]:
 data=list(map(json.loads,(P('runs')/run/'metrics.jsonl').open()))
 assert data[-1]['step']==n and data[-1]['event']=='target_steps'
 for d in data:
  if d.get('step') is None:continue
  records.append({**d,'source_run':run,'step':(0 if run=='R02_J2' else 3600)+d['step'],'total':4080})
records[-1].update(status='完成',eta=0)
tmp=target/'curve.tmp'
tmp.write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in records))
tmp.replace(target/'metrics.jsonl')
print('archived',len(records))
