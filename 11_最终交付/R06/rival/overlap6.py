"""Read the F1 training plan and verify metadata. Does not read held-out answer files."""
from review6 import *
from collections import Counter
import random,hashlib
R=D.parents[1]
q=R/'runs/R03_F1'
cfg=json.load(open(q/'config.json'))
plan=json.load(open(q/'schedule.json'))
sha=hashlib.sha256((q/'schedule.json').read_bytes()).hexdigest()
assert sha==cfg['data']['schedule']
assert len(plan)==cfg['args']['accum']*cfg['args']['batch']*cfg['args']['steps']
assert len(plan)==128000
allow=set(map(int,open(R/'runs/R02_audit/train.ids')))
meta={row[0]:row for row in json.load(open(R/'runs/R02_audit/train_private.json')) if row[0] in allow}
valid={row[0]:row for row in json.load(open(R/'runs/R02_audit/validation_private.json'))}
tx={z[4] for z in meta.values()};pcm={z[3] for z in meta.values()}
assert len(meta)==125609
s={g[1][0]:(j,g) for j,g in enumerate(plan) if g[0]=='single'}
assert set(s)==allow
def classify(i):
 j,g=s[i]
 if g[3]!=100 or g[4]!=0:return 'speed_or_noise'
 # Match r3_cover.edges and r3_phase.pads before counting the exact wave.
 if (j+1)%2 or meta[i][2]>=29:return 'plain'
 rnd=random.Random(17513+(j+1)*379)
 if rnd.random()<.42:return 'plain'
 return 'silence' if rnd.randrange(0,6416)+rnd.randrange(0,4496)>0 else 'plain'
a={'schedule_hash':sha,'source_plan':cfg['data']['parent'],'v51':'historical coverage unknown','f1':{}}
for part in ['dev','lock','general','transfer','memory','short']:
 p=P/(part+'.inputs.jsonl')
 if not p.exists():continue
 info=Counter()
 for z in rows(p):
  group,num=z['id'].split('-');i=int(num)
  if group=='train':
   assert i in allow;info[classify(i)]+=1
  else:
   assert group=='validation'
   _,_,_,w,t,*_=valid[i]
   info['validation']+=1
   info['known_pcm']+=w in pcm
   info['known_text']+=t in tx
 a['f1'][part]=dict(info)
print(json.dumps(a,ensure_ascii=False))
(D/'overlap6.json').write_text(json.dumps(a,indent=2))
