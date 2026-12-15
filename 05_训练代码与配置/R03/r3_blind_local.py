"""Merge each blind observation twice; enforce all aliases and freeze before key import.
Judgments use 1-based positions, preserve repeats and failures. Never transmits notes."""
import hashlib,json,sys,os
from pathlib import Path as P
LAB=P(__file__).resolve().parents[2]/'06_实验记录'/'R03'
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,doc):
 if path.exists():assert read(path)==doc;return
 with path.open('x',encoding='utf8') as f:json.dump(doc,f,ensure_ascii=False,indent=2,sort_keys=True)
def collect(scope,part):
 assert __debug__ and scope in ('dev2','lock') and part in ('observation','judgments')
 root=LAB/('blind_'+scope)
 assert not (root/'reveal.json').exists()
 cards=read(root/'draw.json')['cards']
 notes={r['alias']:{} for r in cards};files={}
 require='ear echo'.split() if part=='observation' else ['judge']
 if part=='observation':
  assert not (root/'blinded.json').exists()
 else:
  inspect=read(root/'blinded.json')['comparison']
  assert set(inspect)==set(notes)
  assert digest(root/'observation_local.json')==read(root/('R03_'+scope+'_observation.json'))['local_file_sha256']
 for group in require+(['lead'] if part=='observation' and (root/'lead.json').exists() else []):
  paths=[root/(group+'.json')] if group=='lead' else [root/(group+str(n)+'.json')for n in (1,2,3)]
  for file in paths:
   x=read(file);files[file.name]=digest(file)
   for key,v in x.items():
    assert group not in notes[key]
    if group=='judge':
     assert isinstance(v,dict) and set(v)=={'codes','note'} and isinstance(v['note'],str) and v['note'].strip()
     assert isinstance(v['codes'],str)
     if inspect[key] is None:assert v['codes']=='hidden'
     else:
      assert len(v['codes'])==len(inspect[key]) and set(v['codes'])<=set('AGR U'.replace(' ',''))
      for i,a in enumerate(inspect[key]):
       for j,b in enumerate(inspect[key]):
        if a==b:assert v['codes'][i]==v['codes'][j],(key,i,j)
    else:assert isinstance(v,str) and v.strip()
    notes[key][group]=v
 assert all(set(require)<=set(v)for v in notes.values())
 if part=='judgments':notes={k:v['judge']for k,v in notes.items()}
 write(root/(part+'_files.json'),files)
 write(root/(part+'_local.json'),notes)
 print('[COLLECTED]',scope,part,len(notes),digest(root/(part+'_local.json')))
def after(scope):
 import collections
 root=LAB/('blind_'+scope)
 h=read(root/'reveal.json')
 for n,k in [('observation','blind'),('judgments','judgments')]:
  p=root/('R03_'+scope+'_'+n+'.json')
  assert digest(p)==h[k] and digest(root/(n+'_local.json'))==read(p)['local_file_sha256']
 judge=read(root/'judgments_local.json')
 z={};totals={}
 for key,v in judge.items():
  sl=h['selection'][key]; tags=h['key'][key];codes=v['codes']
  assert len(set(tags))==len(tags)
  vals=dict.fromkeys(tags,'H') if codes=='hidden' else dict(zip(tags,codes,strict=True))
  stream='source' if sl['stratum']=='source' else 'extra'
  z[key]=dict(source=sl['source'],stratum=sl['stratum'],ratings=vals,note=v['note'])
  for t,y in vals.items():
   totals.setdefault(stream,{}).setdefault(t,collections.Counter())[y]+=1
 write(root/'heard_summary.json',dict(categories={'A':'听辨可支持核心内容','G':'有缺损或次要错误','R':'与可辨重要内容冲突或漏失','U':'不宜判','H':'隐藏'},totals=totals,items=z))
 print(totals)
if __name__=='__main__':
 scope,part=sys.argv[1:];assert scope in ('dev2','lock')
 if part=='after':after(scope)
 else:collect(scope,part)
