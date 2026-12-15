"""Build local, immutable rounds from matching dev PCM. Do not copy any audio."""
from pathlib import Path as P
from collections import defaultdict
import hashlib,random,json,sys,re,os
from server2 import HERE,load
def save(target,d):
 if target.exists():assert json.loads(target.read_bytes())==d
 else:
  f=target.with_suffix('.tmp');f.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')),encoding='utf8')
  os.replace(f,target)
def normal(s):return ''.join(c for c in s.replace('[听不清]','').replace('[不确定]','') if c.isalnum())
def add(file,peer):
 src=json.loads(file.read_bytes())
 assert re.fullmatch('(?:EC|[EFG])[0-9]+',src['tag']) and src['step']>0 and peer in ('V5.1','R02')
 tag=src['tag']+' · '+str(src['step'])+' 步'
 name=tag+' 和 '+peer
 key=src['tag'].lower()+'_'+str(src['step'])+'_'+peer.lower().replace('.','')
 rng=random.Random(int(src['weights'][:12],16))
 groups=defaultdict(list)
 for token,q in load().items():
  if q['pcm'] not in src['items']:continue
  cand=src['items'][q['pcm']]
  base=q['a'] if q['model_a']==peer else q['b']
  if normal(base)==normal(cand):continue
  items=[(base,peer),(cand,tag)];rng.shuffle(items)
  ident=hashlib.sha256((token+' '+key+' '+src['prediction']).encode()).hexdigest()[:24]
  groups[q['source']].append(dict(q,id=ident,a=items[0][0],model_a=items[0][1],b=items[1][0],model_b=items[1][1]))
 for v in groups.values():rng.shuffle(v)
 items=[]
 while any(groups.values()) and len(items)<90:
  order=sorted(k for k in groups if groups[k]);rng.shuffle(order)
  for k in order:
   if len(items)<90:items.append(groups[k].pop())
 if not items:print('no disagreements',key);return
 (HERE/'sets').mkdir(exist_ok=True)
 save(HERE/'sets'/(key+'.json'),dict(key=key,name=name,rows=items,weights=src['weights'],prediction=src['prediction']))
 print('added',key,len(items))
if __name__=='__main__':
 f=HERE/'predictions'/sys.argv[1];assert f.parent==HERE/'predictions'
 for peer in sys.argv[2:]:add(f,peer)
