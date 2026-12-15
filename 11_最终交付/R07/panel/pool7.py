"""R07. Restricted train/validation pool. Exclusion and acquisition only."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path('R06/panel').resolve()))
from capacity import *
D=Path('R07/panel')
SOLO=set(json.load(open(P.parent/'solo.json')))
assert len(SOLO)==64 and SOLO<=WORDS
def save7(n,data):
 path=D/n
 if path.exists():assert path.read_bytes()==data,n
 else:
  with path.open('xb') as f:f.write(data)
def json7(n,x):save7(n,(json.dumps(x,sort_keys=True,ensure_ascii=False,indent=1,allow_nan=False)+'\n').encode())
def lines7(n,x):save7(n,''.join(json.dumps(t,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n' for t in x).encode())
def setup7():
 m,g,sp,learn,four,short,old,r05,r03=setup()
 reserve={key(z['id']) for z in rows(P/'reserve.inputs.jsonl')}
 census={z['id'] for p in Path('R06').glob('census_*.wav.json') for z in json.load(open(p))}
 assert len(reserve)==645 and len(census)>300 and (reserve|census)<=set(m),(len(reserve),len(census),len((reserve|census)-set(m)))
 entries={key(z['id']) for z in rows(P/'entries.inputs.jsonl')}
 assert entries<=set(m)
 other={z['id'] for z in rows(P.parent/'learn.jsonl') if z['id'] in m}
 extra=[z for z in rows(Path('R04/natural/gold.jsonl')) if z['id'].startswith('long_train-')]
 known=other|four|short|reserve|census|old|r03|entries
 assert learn<=known
 full=known|r05
 sources={'scene','luyin','douyin','ttrjs','magic'}
 voice={g[i] for i in learn}
 history={g[i] for i in full}
 prior={g[i] for i in four|reserve}
 ids={i for i,(j,s,d,p,t,*_) in m.items() if s in sources and 1<=d<=30 and len(t)>=4 and 1<=len(t)/d<=7.5 and (s!='magic' or i in sp)}
 def masks(block):
  pcm={m[i][3] for i in block}|{z['pcm'] for z in extra}
  txt={m[i][4] for i in block}|{norm(z['ref']) for z in extra}
  near=near_check(txt)
  return pcm,txt,near
 pcm,txt,near=masks(full)
 nlit,ntxt,nnear=masks(known)
 usable={i for i in ids-known if m[i][3] not in nlit}
 print('ALL',len(m),'learn',len(learn),'entries',len(entries),'known',len(known),'full',len(full),'sources',len(ids),'usable',len(usable),flush=True)
 pools=defaultdict(list)
 tier={}
 for i in sorted(usable,key=lambda i:(g[i] in voice,g[i] in history,i<offset,h('r07audit'+str(i)))):
  j,s,d,p,t,*_=m[i]
  if t in ntxt or nnear(t):which='near'
  elif p in pcm or t in txt or near(t):which='r05'
  elif g[i] in voice:which='seen'
  else:which='fresh'
  tier[i]=which
  pools[which].append(i)
 print('tiers',{k:len(v) for k,v in pools.items()},flush=True)
 return dict(m=m,g=g,sp=sp,learn=learn,voice=voice,history=history,prior=prior,full=full,extra=extra,known=known,tier=tier,pools=pools)
def pos(t):return {w for w in hits(t,SPECIAL|WORDS) if w in SOLO and valid(t,w)}
def audit():
 env=setup7()
 m,g,sp=map(env.get,['m','g','sp'])
 seenp=set();seent=set()
 for label in ('fresh','seen','r05','near'):
  for magic in (False,True):
   sel=[i for i in env['pools'][label] if (m[i][1]=='magic')==magic]
   if not sel:continue
   uu=[]
   for i in sel:
    _,s,d,p,t,*_=m[i]
    if p in seenp or t in seent:continue
    seenp.add(p);seent.add(t);uu.append(i)
   for keep in ('all','dedup'):
    subset=uu if keep=='dedup' else sel
    cells=[(i,pos(m[i][4])) for i in subset]
    w=Counter(k for i,v in cells for k in v)
    neg=[i for i,v in cells if not v]
    posi=[i for i,v in cells if v]
    print(label,magic,keep,len(subset),'val',sum(i>=offset for i in subset),'pos',len(posi),'events',sum(w.values()),'types',len(w),'nosp',sum(g[i] not in env['voice'] for i in posi),'never',sum(g[i] not in env['history'] for i in posi),'neg',len(neg),'sp',len({g[i] for i in posi}),'missing',' '.join(sorted(SOLO-w.keys())) if len(w)>=20 else '-',flush=True)
if __name__=='__main__':audit()
