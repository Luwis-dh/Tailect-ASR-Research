"""Aggregate capacity only. No export of utterances, IDs, text, hashes of recordings, or scored data."""
from score import *
from functools import lru_cache
import math
offset=1000000
def key(a):
 if isinstance(a,int):return a
 if not re.fullmatch(r'(?:train|validation)-[0-9]+',a):return -1
 p,n=a.split('-',1)
 assert p in ['train','validation']
 return int(n)+(offset if p=='validation' else 0)
def groups(meta,audio,known):
 def get(i):
  if i in known:return known[i]
  m=re.findall('[0-9]+',Path(audio[i]).stem)
  return meta[i][1]+':'+str((int(m[-1]) if m else i)//30)
 return {i:get(i) for i in meta}
def near_check(blocked):
 index=defaultdict(list)
 for s in set(blocked):
  for g in set(s[j:j+3] for j in range(len(s)-2)):index[g].append(s)
 def check(t):
  # If normalized edit similarity >=.8, edit distance is at most floor(len(t)/4).
  # For length >=9 or length 6-7 the intact partition has a contiguous trigram.
  # For lengths 4,5,8 fall back to a length-filtered direct check.
  if len(t) in (4,5,8):
   if process.extractOne(t,short[len(t)],scorer=L.normalized_similarity,score_cutoff=.8):return True
  e=len(t)//4
  assert len(t)>=4
  if len(t)//(e+1)>=3:
   for j in range(0,3*(e+1),3):
    for s in index.get(t[j:j+3],[]):
     if 5*min(len(s),len(t))<4*max(len(t),len(s)):continue
     if L.normalized_similarity(t,s)>=.8:return True
  # Also reject full containment if shorter text is >=6 characters long.
  if len(t)>=6:
   for s in index.get(t[:3],[]):
    if len(s)>len(t) and t in s:return True
   for j in range(len(t)-5):
    for s in index.get(t[j:j+3],[]):
     if 6<=len(s)<len(t) and t.startswith(s,j):return True
  return False
 short={n:[s for s in blocked if 5*min(n,len(s))>=4*max(n,len(s))] for n in (4,5,8)}
 return check
def setup():
 train_audio,m,q=vocab()
 val=rows(Path('../tiantai_ready_1214/validation.jsonl'))
 v=json.load(open(V/'validation_private.json'))
 assert len(v)==len(val)==6234
 audio={**train_audio,**{offset+i:r['audio'] for i,r in enumerate(val,1)}}
 meta={**m,**{offset+z[0]:z for z in v}}
 sp=speakers(audio,meta);group=groups(meta,audio,sp)
 r06={z['id'] for z in rows(P.parent/'learn.jsonl') if z['id'] not in (93063,98279,82597)}
 assert len(r06)==15195
 four=set(key(z['id']) for part in ('dev','lock','general','transfer') for z in rows(P/f'{part}.gold.jsonl'))
 extra=set(key(z['id']) for part in ('short','probe','memory') for z in rows(P/f'{part}.inputs.jsonl'))
 old=set(key(z['id']) for p in ('R04/natural/gold.jsonl','R04/second.jsonl') for z in rows(Path(p)))
 for p in list(R.glob('*.inputs.jsonl'))+list(R.glob('*.alternate.jsonl')):old.update(key(z['id']) for z in rows(p))
 for p in [M/'m0.jsonl',M/'strata.jsonl']:old.update(key(z['id']) for z in rows(p))
 old.update(key(z['record']) for z in rows(M/'gold.jsonl'))
 old.update(int(z['i']) for n in ['alias','cash'] for z in rows(M/f'{n}.jsonl'))
 old.update(int(z['id']) for z in rows(M/'extra.jsonl'))
 old.update(int(z['id'][1:]) for z in json.load(open('R05/cashcheck.json')) if z['id'].startswith('E'))
 old &= set(meta)
 r05=set(map(int,open('R05/train.ids')))&set(meta)
 r03={offset+int(k) for p in ['dev1','dev2','used'] for k in open(f'runs/R03_partition/{p}.ids')}
 assert (r06|four|extra|old|r05|r03)<=set(meta)
 return meta,group,sp,r06,four,extra,old,r05,r03
def run():
 meta,g,sp,r06,four,extra,old,r05,r03=setup()
 solo=set(json.load(open(P.parent/'solo.json')))
 native={'scene','luyin','douyin','ttrjs'}
 rx=re.compile('(?=('+'|'.join(sorted(SPECIAL|WORDS,key=lambda w:(-len(w),w)))+'))')
 fresh_actors={g[i] for i in r06};panelactors={g[i] for i in four}
 histactors={g[i] for i in old|r05}
 base=set()
 for i,z in meta.items():
  _,src,d,pcm,t,*_=z
  if src not in native|{'magic'} or d<1 or d>30 or len(t)<4 or not 1<=len(t)/d<=7.5:continue
  base.add(i)
 evidence={}
 def details(i):
  if i not in evidence:
   t=meta[i][4]
   words=set(rx.findall(t))
   a=hits(t,words)
   clean=set(w for w in a if valid(t,w))
   evidence[i]=dict(solo=solo&clean,hard=HARD&clean,r05=WORDS&clean,risk={w for w in (solo&words) if not valid(t,w)},foil=hits(t,FOIL),omit=not bool(words))
  return evidence[i]
 def stratify(pool,details_out=False):
  stats={}
  for source,ids in [('magic',[i for i in pool if meta[i][1]=='magic']),('other',[i for i in pool if meta[i][1]!='magic'])]:
   stat={}
   for cat,include in [('all',lambda i:True),('long',lambda i:len(meta[i][4])>=12 and meta[i][2]>=4),('xl',lambda i:len(meta[i][4])>=20 and meta[i][2]>=7)]:
    a=[i for i in ids if include(i)]
    rs={k:Counter(w for i in a for w in details(i)[k]) for k in ('solo','hard','r05','risk')}
    same=set(rs['solo'])&set(rs['risk'])
    unseen=[i for i in a if g[i] not in fresh_actors]
    never=[i for i in unseen if g[i] not in panelactors|histactors]
    sc=Counter(g[i] for i in a if details(i)['solo'])
    st=dict(n=len(a),val=sum(i>=offset for i in a),source=Counter(meta[i][1] for i in a),known=sum(i in sp for i in a),actor=len(sc),n_unseen=len(unseen),solo_unseen=sum(bool(details(i)['solo']) for i in unseen),n_distinct=len(never),solo_distinct=sum(bool(details(i)['solo']) for i in never),cross_risk=len(same),terms={k:[sum(bool(details(i)[k]) for i in a),sum(c.values()),len(c)] for k,c in rs.items()},foil=sum(bool(details(i)['foil']) for i in a),no_key=sum(details(i)['omit'] and not details(i)['foil'] for i in a))
    if details_out:
     st['word_counts']=rs
     st['word_with_distractor']=sorted(same)
     spk={w:{g[i] for i in a if w in details(i)['solo']} for w in rs['solo']}
     st['words_ge2_group']=sum(len(v)>=2 for v in spk.values())
     st['words_ge4_group']=sum(len(v)>=4 for v in spk.values())
    stat[cat]=st
   stats[source]=stat
  return stats
 def reserve(blocked):
  hashes={meta[i][3] for i in blocked}
  text={meta[i][4] for i in blocked}
  pool=[]
  for i in sorted(base-blocked,key=lambda i:(g[i] in fresh_actors,i<offset,i)):
   s=meta[i]
   if s[3] in hashes or s[4] in text:continue
   pool.append(i);hashes.add(s[3]);text.add(s[4])
  return pool
 def quick(name,stats):
  for src in ['magic','other']:
   for cat in ['all','long']:
    x=stats[src][cat]
    print(name,src,cat,x['n'],x['val'],x['terms']['solo'],x['terms']['hard'],x['terms']['risk'],x['cross_risk'],x['solo_unseen'],x['solo_distinct'],flush=True)
 out={'units':'terms = rows, occurrences, words; exact uses unique script and PCM; long >=12 chars and 4s; xl >=20 chars and 7s'}
 now=r06|four|extra;known=now|old|r03;full=known|r05
 for label,blocked in [('current',now),('past',known),('r05',full),('strict',full|{i for i in meta if i<offset})]:
  pool=reserve(blocked)
  out[label]=stratify(pool)
  quick(label,out[label])
 check=near_check({meta[i][4] for i in full})
 pool=[i for i in reserve(full) if not check(meta[i][4])]
 for key,where in [('clean',lambda i:True),('clean_val',lambda i:i>=offset),('clean_new',lambda i:g[i] not in fresh_actors),('clean_new_panel',lambda i:g[i] not in fresh_actors|panelactors),('clean_no_histactor',lambda i:g[i] not in fresh_actors|panelactors|histactors)]:
  out[key]=stratify([i for i in pool if where(i)],True)
  quick(key,out[key])
 dump('capacity.json',out)
 print('[DONE]',sha(P/'capacity.json'))
if __name__=='__main__':run()
