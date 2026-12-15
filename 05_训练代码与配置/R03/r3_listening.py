"""Fixed, metadata-before-prediction listening draw. Only ordinary validation rows, no private calls.
Use local matching by basename digest + waveform SHA. Never transmit audio, filenames or private cases.
The same source rules apply to every system. Nonmatching and non-adjudicable draws stay recorded."""
import os,json,sys,re,random,hashlib,collections,argparse
from pathlib import Path as P
import r3_split as sp
ac=sp.ac
SOURCES=['magic','luyin','scene','ttrjs','douyin','yubao_sentence']
RESTRICT=re.compile(r'\d{3,}|[县镇村市弄局警报路住院号楼区]|街道|公司|联系方式|地址|电话|身份证|手机号|报警|微信|派出所|转账|密码|救命|诈骗|公安|接警|银行卡|[一二三四五六七八九零幺]{6}')
def safe(t):return len(t)<=180 and not RESTRICT.search(t)
def hashname(path):return hashlib.sha256(P(path).name.encode()).hexdigest()
def draw(rows,meta,scope):
 rng=random.Random(121505 if scope=='dev2' else 121507)
 groups=collections.defaultdict(list)
 by={x['id']:x for x in rows}
 for x in rows:
  if x['group'] not in SOURCES or '110_audio' in x['a'] or not .8<=x['sec']<=14 or not safe(x['ref']):continue
  groups[x['group']].append(x)
 pool=[];strata={}
 for g in SOURCES:
  vs=sorted(groups[g],key=lambda y:y['id'])
  count=min(4,len(vs))
  strata[g]=dict(eligible=len(vs),n=count,p=count/len(vs) if vs else None)
  for x in rng.sample(vs,count):pool.append((x,'source'))
 used={x['id']for x,b in pool}
 # Enriched examples are never included in estimates on the source sample.
 for k in ('correction','approx','neg','fact','long'):
  rest=[z for g in SOURCES for z in groups[g] if z['id'] not in used]
  def applies(x):
   if k=='long':return x['sec']>=8.
   if k=='fact':return bool(sp.m.numbers(x['ref'])[1])
   return bool({'correction':sp.m.CORR,'approx':sp.m.APPROX,'neg':sp.m.NEG}[k].search(x['ref']))
  eligible=[z for z in rest if applies(z)]
  n=min(2,len(eligible))
  strata[k]=dict(eligible=len(eligible),n=n,p=n/len(eligible) if eligible else None)
  for x in rng.sample(eligible,n):
   used.add(x['id']);pool.append((x,k))
 rng.shuffle(pool)
 assert len(used)==len(pool)
 cards=[];lookup={}
 for index,(x,b) in enumerate(pool):
  alias=scope[:1].upper()+'%02d'%(index+1)
  i=int(x['id'].split('-')[1]);md=meta[i-1]
  assert md[0]==i and md[1]==x['group']
  cards.append(dict(alias=alias,seconds=round(x['sec'],5),pcm=md[3],filename_sha=hashname(x['a'])))
  lookup[alias]=dict(id=x['id'],source=x['group'],stratum=b)
 return cards,lookup,strata
def main(a):
 os.umask(0o077)
 f=P('state')/('R03_dev2.json' if a.scope=='dev2' else 'R03_frozen.json')
 assert ac.digest(f)==a.authorization
 d=ac.read(f)
 assert d['scope']==a.scope and d['listening_sha256']==ac.digest(__file__) and d['partition_sha256']==sp.guard.PARTITION
 assert d['protocol']==('R03_DEV2_V1' if a.scope=='dev2' else sp.guard.PROTOCOL)
 auth=dict(d,freeze_sha256=a.authorization)
 dest=P('runs')/('R03_listening_'+a.scope)
 dest.mkdir(mode=0o700,exist_ok=True)
 items=sp.subset(a.scope,authorization=auth)
 rows={z['id']:z for z in items}
 cards,lookup,strata=draw(items,ac.read(ac.A/'validation_private.json'),a.scope)
 if a.mode=='draw':
  sp.bind(dest/'selection_private.json',lookup)
  sp.bind(dest/'draw.json',dict(scope=a.scope,freeze=a.authorization,cards=cards,strata=strata))
  print('[DRAW]',a.scope,len(cards),ac.digest(dest/'draw.json'))
  return
 assert ac.read(dest/'selection_private.json')==lookup
 assert ac.read(dest/'draw.json')['cards']==cards
 assert a.blind_sha and len(a.blind_sha)==64 and re.fullmatch('[a-f0-9]{64}',a.blind_sha)
 if a.mode=='decode-key':
  assert re.fullmatch('[a-f0-9]{64}',a.judgments or '')
  assert ac.read(dest/'blinded.json')['observation']==a.blind_sha
  sp.bind(dest/'reveal.json',dict(scope=a.scope,blind=a.blind_sha,judgments=a.judgments,key=ac.read(dest/'key_private.json'),selection=lookup))
  print('[REVEAL]',len(lookup),ac.digest(dest/'reveal.json'))
  return
 # The caller supplies a manifest of cached outputs, all systems must match.
 manifest=ac.read(a.paths)
 assert set(manifest)==set(d['models']) and all(re.fullmatch('[a-zA-Z0-9_]+',k)for k in manifest)
 results={}
 for k,file in manifest.items():
  p=P(file)
  assert p.resolve().is_relative_to(P('runs').resolve()) and p.suffix=='.jsonl' and 'test' not in str(p).lower()
  sp.predicted(p,items,'batch')
  results[k]={x['id']:x['hyp'] for x in map(json.loads,p.open()) if x['id'] in {v['id'] for v in lookup.values()}}
 randomizer=random.SystemRandom()
 key=dest/'key_private.json'
 if not key.exists():ac.write(key,{n:randomizer.sample(sorted(manifest),len(manifest)) for n in lookup})
 mapping=ac.read(key)
 assert set(mapping)==set(lookup) and all(sorted(z)==sorted(manifest) for z in mapping.values())
 docs={}
 for n,q in lookup.items():
  assert q['source'] in SOURCES
  alltexts=[results[k][q['id']] for k in mapping[n]]
  docs[n]=alltexts if all(safe(t) for t in alltexts) else None
 sp.bind(dest/'blinded.json',dict(scope=a.scope,observation=a.blind_sha,comparison=docs))
 print('[MASKED]',len(docs),sum(z is not None for z in docs.values()),ac.digest(dest/'blinded.json'))
if __name__=='__main__':
 assert __debug__
 p=argparse.ArgumentParser()
 p.add_argument('scope',choices=['dev2','lock'])
 p.add_argument('mode',choices=['draw','mask','decode-key'])
 p.add_argument('--authorization',required=True)
 p.add_argument('--judgments');p.add_argument('--blind-sha');p.add_argument('--paths')
 main(p.parse_args())
