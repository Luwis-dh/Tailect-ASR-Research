from scan import *
import re
dest=Path('../tiantai_ready_1214').resolve()
stats=json.load(open('oldstats.json'))
checks=json.load(open('source/checks.json'))
for p in checks:stats[p]=inspect(dest/p)
review=set(json.load(open('review_ids.json')))
seen=set();active=set();totals=collections.Counter();new=collections.Counter()
for name in ('train','validation','test','long_train','long_validation'):
 for line in open(dest/(name+'.jsonl')):
  x=json.loads(line);f=Path(x['audio']);p=str(f.relative_to(dest))
  dur,r,c,s,k,h=stats[p]
  assert k not in seen and f.is_file() and f.stat().st_size>0 and (dur>30)==name.startswith('long_')
  assert not re.search(r'_p\d+\.wav$',p)
  seen.add(k);active.add(p);totals[name]+=1
  if p in checks:new[p.split('/')[4]]+=1
print(totals,new)
print('active',len(active))
audit=collections.Counter()
with open(dest/'audit_flags.jsonl','w') as out:
 for line in open('source/manifest.jsonl'):
  x=json.loads(line);p=x['audio'];flags=[]
  if hashlib.sha256(p.encode()).hexdigest() in review:flags.append('preprocess_text_diff')
  if abs(x['duration']-stats[p][0])>.1:flags.append('duration_corrected')
  if flags:
   audit[tuple(flags),p in active]+=1
   out.write(json.dumps(dict(audio=str(dest/p),flags=flags,active=p in active,old=x['duration'],actual=stats[p][0]),ensure_ascii=False)+'\n')
print(audit)
print('conflicts',collections.Counter(Path(json.loads(l)['audio']).relative_to(dest).parts[4] if '/预处理/audio/' in l else 'other' for l in open(dest/'excluded.jsonl')))
assert len(active)==141910 and len(list((dest/'audio').rglob('*.wav')))==142035
print('VERIFIED')
