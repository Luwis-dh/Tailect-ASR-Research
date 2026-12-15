"""Aggregate only safe fields from the generation, training and selection jobs."""
import json,os,time,sys,hashlib
from pathlib import Path as P
def js(p):return json.loads(P(p).read_text())
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
 return list(map(json.loads,p.open()))
def dump(name,data):
 p=P('state/R02_'+name+'.json')
 p.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
 print(p,p.stat().st_size,digest(p))
summ={}
for name in ('R02_J2','R02_C1'):
 d=P('runs')/name
 s=[x for x in rows(d/'metrics.jsonl') if x.get('event')!='update' or x['step']%10==0]
 meta=dict(metrics=s,peak=max(x.get('peak_alloc_MiB',0) for x in rows(d/'metrics.jsonl')))
 for file in ('config','status','latest','best_proxy'):
  meta[file]=js(d/(file+'.json'))
 meta['ckpts']={str(p.parent):js(p) for p in d.glob('checkpoints/*/checksums.json')}
 summ[name]=meta
dump('training',summ)
studies={}
for p in sorted(P('runs').glob('R02_dev_*/score/summary.json')):
 d=js(p)
 model=d['models']['new']
 studies[p.parents[1].name]={'overall':model['overall'],'subsets':{k:v['rates'] for k,v in model['subsets'].items()},'delta':d['paired']['new_minus_v51']['rates'],'hash':digest(p)}
dump('selection',studies)
