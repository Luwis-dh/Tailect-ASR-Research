"""Sealed audit: only train/val + non-test metadata before freeze. No audio edits."""
import json,hashlib,re,os,sys,time,unicodedata
from pathlib import Path as P
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np,soundfile as sf
D=P('/root/autodl-tmp/tiantai_ready_1214')
OUT=P('runs/R02_audit');OUT.mkdir(exist_ok=True)
def dig(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def g(a):
 parts=P(a).relative_to(D/'audio').parts
 for k in parts[:-1]:
  if k in '110_audio magic scene ttrjs douyin yubao_sentence yubao_vocabulary luyin'.split():
   if k=='110_audio' and parts[parts.index(k)-1]=='audio':return 'audio/110_audio'
   return k
 raise ValueError('source')
def audio(a):
 y,s=sf.read(a,dtype='float32',always_2d=True)
 assert np.isfinite(y).all() and len(y)
 return (hashlib.sha256(str((s,y.shape)).encode()+y.tobytes()).hexdigest(),len(y)/s,s,y.shape[1])
def norm(x):return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',x.lower()))
def pct(x):return np.round(np.percentile(x,[0,5,50,95,100]),4).tolist()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=1))
S=['train','long_train','validation','long_validation']
final='--final' in sys.argv
if final:
 from contract import check
 check()
 S+=['test']
allsets={}; audioids={}; report={};meta={}
for line in (D/'active_manifest.jsonl').open():
 if not final and not re.search(r'"list_name"\s*:\s*"(?:long_)?(?:train|validation)"',line):continue
 x=json.loads(line)
 if x['list_name'] not in S:continue
 meta[x['audio']]=(x['list_name'],str(x.get('speaker_id') or ''),x.get('quality_flags') or [])
print('[META]',len(meta))
for split in S:
 path=D/(split+'.jsonl');rows=list(map(json.loads,path.open()))
 if final and split!='test':
  details=json.loads((OUT/(split+'_private.json')).read_text())
 else:
  details=[]
  with ThreadPoolExecutor(6) as ex:
   for i,(x,(h,sec,sr,ch)) in enumerate(zip(rows,ex.map(audio,(x['audio'] for x in rows))),1):
    a=x['audio'];y=x['text'];t=y.split('<asr_text>')[-1].strip()
    name,speaker,fl=meta[a];assert name==split
    details.append([i,g(a),sec,h,norm(t),speaker,fl,sr,ch,y.startswith('language Tiantai<asr_text>')])
    if i%20000==0:print('[HASH]',split,i)
  dump(OUT/(split+'_private.json'),details)
 assert len(details)==len(rows)
 allsets[split]=details;audioids[split]={r[3] for r in details}
 tr=allsets['train'];tg=defaultdict(list)
 for r in details:tg[r[1]].append(r)
 texts={r[4] for r in tr};unknown={'','unknown','None','UNK','未知'}
 sp={r[5] for r in tr if 'unknown' not in r[5].lower()}-unknown
 d=dict(n=len(details),unique_pcm=len(audioids[split]),hours=sum(r[2] for r in details)/3600,sha256=dig(path),sr=dict(Counter(r[7] for r in details)),channels=dict(Counter(r[8] for r in details)),bad_tag=sum(not r[9] for r in details),groups={})
 for k,rs in tg.items():
  ss={r[5] for r in rs if 'unknown' not in r[5].lower()}-unknown
  d['groups'][k]=dict(n=len(rs),h=round(sum(r[2] for r in rs)/3600,3),seconds=pct([r[2] for r in rs]),chars=pct([len(r[4]) for r in rs]),cps=pct([len(r[4])/r[2] for r in rs]),train_text=sum(r[4] in texts for r in rs),known_speakers=len(ss),shared_speakers=len(ss&sp),flags=Counter(f for r in rs for f in r[6]))
 report[split]=d;print('[SPLIT]',split,d['n'],d['hours'],d['bad_tag'],{k:v['n'] for k,v in d['groups'].items()})
report['shared_pcm']={s+'|'+t:len(audioids[s]&audioids[t]) for s in S for t in S if s<t}
print('[SHARED]',report['shared_pcm'])
dump(OUT/('final.json' if final else 'dev.json'),report)
assert not any(report['shared_pcm'].values())
if not final:
 dump(OUT/'hashes.json',{p.parent.name+'/'+p.name:dig(p) for d in ['Qwen3-ASR-1.7B','Tailect_v5.1'] for p in sorted((D.parent/d).glob('*')) if p.is_file() and p.suffix in ('.safetensors','.json','.txt') and 'trainer' not in p.name})
print('[DONE]')
