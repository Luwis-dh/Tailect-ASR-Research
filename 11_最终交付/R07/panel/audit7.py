"""Audit R07 split independently of the actual picker, on private host only."""
from pool7 import *
import soundfile as sf
def audit():
 m,g,sp,r06,four,extra,old,r05,r03=setup()
 reserve={key(z['id']) for z in rows(P/'reserve.inputs.jsonl')}
 census={z['id'] for p in Path('R06').glob('census_*.wav.json') for z in json.load(open(p))}
 learn_all={z['id'] for z in rows(P.parent/'learn.jsonl')}
 block=r06|four|reserve|census|extra|old|r05|r03|(learn_all&set(m))|{key(z['id']) for z in rows(P/'entries.inputs.jsonl')}
 xtra=[z for z in rows(Path('R04/natural/gold.jsonl')) if z['id'].startswith('long_train-')]
 text={m[i][4] for i in block}|{norm(z['ref']) for z in xtra}
 pcm={m[i][3] for i in block}|{z['pcm'] for z in xtra}
 prior_people={g[i] for i in r06}
 # Reverse substring check via all six-gram anchors in the longer strings.
 grams=defaultdict(list)
 for t in text:
  for j in range(len(t)-5):grams[t[j:j+6]].append(t)
 def contained(t):
  if len(t)>=6 and any(t in v for v in grams[t[:6]]):return True
  return any(t[a:b] in text for a in range(len(t)-5) for b in range(a+6,len(t)+1))
 stats=Counter()
 raw=[];flagged=set()
 aud,_,_=vocab()
 aud.update({offset+i:r['audio'] for i,r in enumerate(rows(Path('../tiantai_ready_1214/validation.jsonl')),1)})
 for part in ('fresh','foil'):
  info=json.load(open(D/(part+'.json')))
  for name,s in info['files'].items():assert sha(D/name)==s
  gold=rows(D/(part+'.gold.jsonl'));inputs=rows(D/(part+'.inputs.jsonl'))
  assert len(inputs)==info['all']['n']
  for z,t in zip(gold,inputs,strict=True):
   i=z['origin'];v=z['ref']
   assert t.keys()=={'id','audio'} and t['audio']==aud[i] and t['id']==z['id']
   assert m[i][4]==v and z['pcm']==m[i][3]
   assert i not in block and v not in text and z['pcm'] not in pcm
   assert bool(g[i] in prior_people)==z['seen_learn']
   assert (z['cohort']!='unseen' or (not z['seen_learn'] and i in sp))
   assert z['source'] in {'scene','magic','luyin','douyin','ttrjs'}
   assert set(z['positive'])==pos(v) and all(w in v for w in z['literal'])
   x,s=sf.read(t['audio'],dtype='float32',always_2d=True)
   assert s==16000 and x.shape[1]==1 and hashlib.sha256(str((s,x.shape)).encode()+x.tobytes()).hexdigest()==z['pcm']
   near=bool(process.extractOne(v,text,scorer=L.normalized_similarity,score_cutoff=.8))
   stats['old_near80']+=near;stats['old_contain6']+=contained(v)
   stats['verified_pcm']+=1
   # Internal near-duplicates are counted explicitly, never silently dropped after freeze.
   for j,w in enumerate(raw):
    if L.normalized_similarity(v,w)>=.8:
     stats['inside_near80']+=1;flagged.update([j,len(raw)])
    if min(len(v),len(w))>=6 and (v in w or w in v):stats['inside_contain6']+=1
   raw.append(v)
  print('[audited]',part,len(raw),flush=True)
 assert len(raw)==len(set(raw))
 stats.update(dict(inside_near80_rows=len(flagged),exclusion_ids=len(block),exclusion_texts=len(text),exclusion_pcm=len(pcm),r04_long=len(xtra)))
 print('audit',stats)
 json7('audit7.json',stats)
 assert not stats['old_near80'] and not stats['old_contain6']
if __name__=='__main__':audit()
