"""Dev1 only, audit shared labels and full batch files. No test/different partition option."""
import re,sys,os
from pathlib import Path as P
import r3_slices2 as stats
import r3_split as sp
ac=sp.ac
def main(a):
 os.umask(0o077)
 assert __debug__ and re.fullmatch('[a-zA-Z0-9]+',a[0])
 out=P('runs/R03_DevTables')
 out.mkdir(exist_ok=True,mode=0o700)
 p=out/(a[0]+'.json')
 assert not p.exists()
 rows=sp.subset('dev1')
 files={k:P('runs')/v for k,v in [('base','R02_mid/base.jsonl'),('v51','R02_mid/v51.jsonl'),('r02','R02_lastdev/release.jsonl'),('vguard','R02_lastdev/vguard.jsonl')]}
 for t in a[1:]:
  name,step=t.split('@')
  assert re.fullmatch('(EP?|F)[0-9]+',name) and name not in files
  assert re.fullmatch(r'best|[0-9]{2,5}',step)
  folder=P('runs')/('R03_'+name+'_dev_'+step)
  if name.startswith('F'):
   f=P('runs')/('R03_c_dev1_R03_'+name+'_'+step)/'pred.jsonl'
   model=ac.read(f.parent/'binding.json')['model']['model']['adapter']
  else:
   f=folder/'new.jsonl'
   model=ac.read(folder/'binding.json')['model']
  assert model['tag']=='R03_'+name and (step=='best' or model['step']==int(step))
  assert ac.digest(f)==ac.read(folder/'summary.json')['hashes']['new']
  files[name]=f
 for tag,f in files.items():
  import json
  keys={r['id']:r for r in rows}
  for y in map(json.loads,f.open()):
   r=keys.pop(y['id'])
   assert y['mode']=='batch' and all(y[k]==r[k] for k in ['a','group','sec','ref','in_source_train'])
  assert not keys
 q=stats.report(files,{})
 for k,z in q['batch']['models'].items():
  print(k,*[z['counts'][i] for i in ('errors','delete','insert','drop6','neg_miss','number_miss','uncertain','failed')])
 ac.write(p,q)
 print('[TABLE]',p,ac.digest(p))
if __name__=='__main__':main(sys.argv[1:])