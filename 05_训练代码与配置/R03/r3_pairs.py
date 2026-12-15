"""Immutable sequence schedule. Each member is a *complete* training waveform."""
import json,random,math,re,collections,hashlib
from pathlib import Path as P
from collections import defaultdict,Counter
import R02_metrics as mt
A=P('runs/R02_audit')
def sha(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
def dump(p,d):
 p=P(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')));t.replace(p)
def schedule(rows,meta,n,seed):
 rng=random.Random(seed)
 ids=list(sorted(rows));rng.shuffle(ids)
 source=defaultdict(list);sp=defaultdict(list);marked=[];eligible=[];facts=[];allgroups=Counter()
 for i in ids:
  r=rows[i];txt=r[3];cat=r[1]; _,grp,t,_,norm,speaker,*_=meta[i-1];assert cat==grp
  source[cat].append(i)
  if mt.CORR.search(txt) or mt.APPROX.search(txt):marked.append(i)
  if mt.NEG.search(txt) or mt.numbers(txt)[1]:facts.append(i)
  if cat=='magic' and speaker and 'unknown' not in speaker.lower() and 1.4<t<=7.5 and 1.9<len(norm)/t<6.35:
   sp[speaker].append(i);eligible.append(i)
 assert len(ids)>n*.65 and len(sp)>100 and len(eligible)>1000
 for pool in [facts,marked,eligible]+list(source.values()):rng.shuffle(pool)
 def draw(pool):
  k=id(pool);i=allgroups[k]%len(pool);allgroups[k]+=1;return pool[i]
 def sec(i):return meta[i-1][2]
 def speaker(i):return meta[i-1][5]
 def text(i):return meta[i-1][4]
 def gap():return rng.choice([80,180,310,550,850,1200,1650])
 def unique_after(i,excl,*,same=True):
  pool=sp[speaker(i)] if same else eligible
  for _ in range(20):
   j=rng.choice(pool)
   if j not in excl and text(j) not in [text(q) for q in excl]:return j
  return next(j for j in eligible if j not in excl and text(j) not in [text(q) for q in excl])
 stream=[];tot=Counter()
 def push(kind,members,gaps):
  length=sum(sec(i) for i in members)+sum(gaps)*.001
  assert len(members)==len(gaps)+1 and length<=30
  speed=rng.choice([93,96,104,107]) if rng.random()<.28 and length<26 else 100
  snr=rng.choice([14,20,24,29,34]) if rng.random()<.15 else 0
  noise_seed=rng.getrandbits(32) if snr else 0
  stream.append([kind,members,gaps,speed,snr,noise_seed]);tot[kind]+=1
 # Same source speaker pairs, ordered/minimal repetitions, and real pauses.
 # Repeated copies are deliberate and never enter the independent validation.
 n_joint=int(n*.17);n_prefix=int(n*.045)
 for j in range(n_joint):
  x=draw(eligible)
  switch=rng.random()<.15
  y=unique_after(x,[x],same=not switch)
  if j<n_prefix:push('prefix',[x],[])
  choice=rng.random()
  if choice<.06:
   push('repeat',[x,x],[gap()])
  elif choice<.28:
   z=unique_after(x,[x,y],same=not switch)
   push('triple',[x,y,z],[gap(),gap()])
  else:push('switch' if switch else 'pair',[x,y],[gap()])
 # Sample additional rare sources with a cap. Every original training ID remains eligible.
 extras=[(source[k],frac,k) for k,frac in [('yubao_sentence',.019),('scene',.016),('luyin',.009),('ttrjs',.019),('douyin',.013),('audio/110_audio',.026)]]
 extras += [(marked,.025,'revision'),(facts,.045,'facts')]
 for pool,frac,k in extras:
  for j in range(min(round(n*frac),len(pool))):push(k,[draw(pool)],[])
 remaining=n-len(stream)
 if remaining>0:
  assert remaining<=len(ids)
  for i in ids[:remaining]:push('general',[i],[])
 assert len(stream)==n
 rng.shuffle(stream)
 return stream,dict(tot)
def duration(item,meta):return (sum(meta[i-1][2] for i in item[1])+sum(item[2])/1000)*100/item[3]
def assemble(item,by_id):
 kind,ids,gaps,*_=item
 text=''
 for i in ids:
  if text and text.rstrip()[-1] not in '。？?!！…，,；;：:、':text+='。'
  text+=by_id[i][3]
 return text
def selftest():
 A=P('runs/R02_audit')
 import adapt as a
 assert sha(a.DATA/'train.jsonl')=='f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b'
 ids=a.read_ids(A/'train.ids');meta=a.read_obj(A/'train_private.json')
 rows={i:(i,a.source(x['audio']),x['audio'],x['text'][len(a.TAG):]) for i,x in enumerate(map(json.loads,(a.DATA/'train.jsonl').open()),1) if i in ids}
 n=40960;seed=3505
 plan,counts=schedule(rows,meta,n,seed)
 assert max(duration(z,meta) for z in plan)<=30
 assert len(plan)==n and {i for z in plan for i in z[1]}<=ids
 assert min(len(assemble(z,rows))for z in plan)>0
 print('[PLAN]',len(plan),counts,len({i for z in plan for i in z[1]}),round(sum(duration(z,meta) for z in plan)/3600,3),max(duration(z,meta)for z in plan))
if __name__=='__main__':selftest()
