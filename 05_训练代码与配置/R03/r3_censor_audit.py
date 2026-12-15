"""Training-only audit for terminal truncation. Text length includes original punctuation."""
from pathlib import Path as P
import hashlib, json, collections, sys
from collections import Counter,defaultdict
import numpy as np
import re,unicodedata
from r3_pairs import sha,dump
root=P('runs/R03_censor')
a=P('runs/R02_audit')
D=P('../tiantai_ready_1214')
def norm(t):return ''.join(c for c in unicodedata.normalize('NFKC',t).lower() if c.isalnum())
def end(t):return bool(re.search(r'[？！。.!?…][“”’」）"\s]*$',t))
def groups(g,t,sec):
 n=len(t)
 yield 'all'
 if n==20:yield 'n20'
 if n>=20 and not end(t):yield 'n20plus_open'
 if not end(t):yield 'open'
 if n<=20 and sec>=6 and not end(t):yield 'long_open_short'
 if 16<=n<=19:yield 'n16_19'
 if n>20:yield 'over20'
 if g=='luyin' and n==20 and not end(t):yield 'suspect'
 if g=='luyin' and n==20 and not end(t) and sec>=6:yield 'suspect_6'
def q(vals):
 return np.round(np.percentile(vals,[10,50,90]),5).tolist() if vals else None
def main():
 assert __debug__
 root.mkdir(mode=0o700,exist_ok=True)
 fn=D/'train.jsonl';ids=a/'train.ids'
 assert sha(fn)=='f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b'
 assert sha(ids)=='0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188'
 allow=set(map(int,ids.read_text().split()))
 meta=json.loads((a/'train_private.json').read_text())
 obs={}
 for i,line in enumerate(fn.open(),1):
  if i not in allow:continue
  z=json.loads(line);t=z['text'].split('<asr_text>')[-1].strip()
  v=meta[i-1];assert i==v[0] and t
  obs[i]=(v[1],t,float(v[2]))
 scores=P('runs/R03_signal/scores.jsonl')
 assert sha(scores)=='a10c10c5451fbcf712aa1a5171df6e1eecf12be473950c44eefe2a5607710982'
 vals={x[0]:(x[2],x[3],x[4]) for x in map(json.loads,scores.open())}
 assert allow==set(vals)==set(obs)
 e=P('runs/R03_E0/schedule.json')
 assert sha(e)=='b1067cbea30bcfbb911ac8fc8ee08b49bde33a7cf55278b1a558d11560de5de3'
 plan=json.loads(e.read_text())
 ended=Counter(p[1][-1] for p in plan)
 history=json.loads(P('runs/R02_C1/lineage.json').read_text())
 replay=Counter(i for z in history for i in z[:2])
 import adapt as ad
 ad.FIXED_SIZE=32;ad.DUR={v[0]:v[2] for v in meta}
 original={x[0] for x in ad.sample_at([(i,) for i in sorted(allow)],0,3600*32,1214,{})}
 assert len(original)==115200
 # Check for *longer training manuscripts*, never transfer their endings.
 lens=sorted(set(len(norm(t)) for g,t,s in obs.values() if g=='luyin' and len(t)==20))
 matches=defaultdict(set)
 for i,(g,t,s) in obs.items():
  if '110' in g:continue
  u=norm(t)
  for n in lens:
   if len(u)>n:matches[u[:n]].add(g)
 counts=defaultdict(Counter);bins=defaultdict(list)
 for i,(g,t,s) in obs.items():
  counts[g][len(t)]+=1
  for k in groups(g,t,s):bins[g+'|'+k].append(i)
 def summarize(idx):
  x=[obs[i] for i in idx]
  return dict(n=len(idx),j2=sum(i in original for i in idx),r02=sum(i in original or replay[i]>0 for i in idx),c1_replay=sum(replay[i] for i in idx),e0_ended=sum(ended[i] for i in idx),e0_unique_ended=sum(ended[i]>0 for i in idx),
     terminal=sum(end(t) for g,t,d in x),min_seconds=round(min(d for g,t,d in x),3),max_seconds=round(max(d for g,t,d in x),3),
     seconds=q([d for g,t,d in x]),letters_per_sec=q([len(norm(t))/d for g,t,d in x]),sec6plus=sum(d>=6 for g,t,d in x),
     median_body_gain_stop=np.round(np.median([vals[i] for i in idx],axis=0),4).tolist(),
     eos_prob90=sum(vals[i][2]<=.10536 for i in idx),longer_train_prefix=sum(bool(matches.get(norm(t))) for g,t,d in x if g=='luyin' and len(t)==20))
 out={g:dict(hist=sorted(c.items()),n=sum(c.values()),max=max(c),peaks=c.most_common(4))for g,c in counts.items()}
 details={k:summarize(y)for k,y in bins.items()}
 m=Counter()
 for l in (D/'active_manifest.jsonl').open():
  if 'luyin' not in l or 'train' not in l:continue
  z=json.loads(l)
  if z['split']!='train':continue
  m[(P(z['audio']).name,z.get('original_stem',''))]+=1
 equal=Counter()
 for i,l in enumerate(fn.open(),1):
  if i not in obs or obs[i][0]!='luyin':continue
  z=json.loads(l);w=P(z['audio']).name
  options=[s for f,s in m if f==w]
  assert len(options)==1
  t=obs[i][1];s=options[0]
  equal['observed']+=1;equal['normalized_same']+=norm(s)==norm(t);equal['same']+=s==t;equal['stem20']+=len(s)==20
  equal['longer_stem']+=len(s)>20
  equal['stem20_noend']+=len(s)==20 and not end(t)
 out=dict(splits='train-only',data=sha(fn),train_ids=sha(ids),signal=sha(scores),script=sha(__file__),counts=out,groups=details,stem=equal)
 file=root/'summary.json'
 if file.exists():assert json.loads(file.read_text())==json.loads(json.dumps(out))
 else:dump(file,out)
 print('[CENSOR]',equal,details['luyin|suspect'],flush=True)
if __name__=='__main__':main()
