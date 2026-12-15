"""Private train-only lexical coverage vs 487 dev. Never export phrases."""
import hashlib,json,re,random,collections,unicodedata
from pathlib import Path as P
from collections import defaultdict,Counter
import adapt as a
import R02_metrics as m
from r3_pairs import schedule
A=P('runs/R02_audit');Q=P('runs')
def read(p):return json.loads(P(p).read_text())
def heard(p):return {int(x['id'].split('-')[1]):x for x in map(json.loads,P(p).open())}
t=read(A/'train_private.json');v=read(A/'validation_private.json')
pool={int(i) for i in (A/'train.ids').read_text().split()}
a.FIXED_SIZE=32;a.DUR={x[0]:x[2]for x in t}
j={x[0] for x in a.sample_at([(i,) for i in sorted(pool)],0,3600*32,1214,{})}
c={i for ids in read(Q/'R02_C1/lineage.json') for i in ids[:2]}
train={i:(i,a.source(x['audio']),x['audio'],x['text'][len(a.TAG):]) for i,x in enumerate(map(json.loads,(a.DATA/'train.jsonl').open()),1) if i in pool}
plan,_=schedule(train,t,40960,3505)
e={i for x in plan for i in x[1]}
old=j|c
assert len(j)==115200 and (j|c|e)<=pool
words={i:x[4] for i,x in enumerate(t,1)}
byid={x[0]:x for x in t}
voice=lambda y:y[5] if y[5] and 'unknown' not in y[5].lower() and y[5] not in ('None','未知','unk') else ''
pron=lambda h:round(h[2],2)
dev={tag:heard(Q/p) for tag,p in [('v51','R02_mid/v51.jsonl'),('base','R02_mid/base.jsonl'),('r02','R02_lastdev/release.jsonl')]}
assert len(dev['r02'])==487
freq=Counter(words[i]for i in old)
summary={};hist=defaultdict(list)
for i in pool:
 item=byid[i]
 if item[1] in ('yubao_sentence','yubao_vocabulary','scene','magic'):
  hist[item[1]].append(item)
for k,group in hist.items():
 labels=Counter(r[4]for r in group)
 durations=[r[2]for r in group]
 short=[r for r in group if len(r[4])<=4]
 summary[k]=dict(n=len(group),short=len(short),unique=len(labels),repeated=sum(n>=2 for n in labels.values()),singleton=sum(n==1 for n in labels.values()),known_speakers=len({voice(r)for r in group if voice(r)}),short_hours=round(sum(x[2]for x in short)/3600,3))
brief=defaultdict(Counter)
short_text={v[k-1][4] for k in dev['r02'] if len(v[k-1][4])<=5}
hit=defaultdict(list)
for i in sorted(old):
 s=t[i-1][4];matches={s[x:x+n] for n in range(1,6)for x in range(len(s)-n+1) if s[x:x+n] in short_text}
 for q in matches:hit[q].append(i)
for k,row in dev['r02'].items():
 r=v[k-1];txt=r[4];assert r[0]==k and row['group']==r[1]
 if not 0<len(txt)<=5:continue
 sources=Counter(t[i-1][1]for i in hit[txt])
 exact=[i for i in hit[txt]if words[i]==txt]
 same=[i for i in exact if voice(r) and voice(byid[i])==voice(r)]
 keys=[r[1],r[1]+('/exact' if exact else '/part' if hit[txt] else '/never')]
 for key in keys:
  d=brief[key];d['n']+=1
  d['old_exact']+=int(bool(exact));d['same_voice_exact']+=int(bool(same))
  d['old_substring']+=int(bool(hit[txt]));d['other_corpus_example']+=int(any(g!=r[1]for g in sources))
  d['many_examples']+=int(len(hit[txt])>=5)
  for tag,h in dev.items():
   y=h[k];hyp=m.norm(y['hyp']);d[tag+'_exact']+=int(hyp==txt)
   d[tag+'_includes']+=int(txt in hyp)
   d[tag+'_has_marker']+=int('['in y['hyp'])
  d['both_wrong']+=int(all(txt not in m.norm(dev[tag][k]['hyp']) for tag in ('r02','v51')))
  d['same_hyp']+=int(m.norm(dev['v51'][k]['hyp'])==m.norm(row['hyp']))
out=dict(used=dict(j2=len(j),c1=len(c),r02=len(old),e_pairs=len(e),after_e=len(old|e),train_new_remaining=len(pool-(old|e))),train=summary,dev_short=brief)
a.atomic(P('state/R03_lexaudit.json'),out)
print('[COVERAGE]',out['used'])
print('[WORDS]',summary['yubao_sentence'])
for name,d in brief.items():
 if name.startswith('yubao_sentence'):print('[DEV]',name,dict(d))
