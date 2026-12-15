"""Frozen confirmatory subset. Never use for model selection or threshold fitting."""
from score import *
PROBES={'ear':(D/'ear_labels.jsonl','6abfcfc983a0943fcb31a90a1ab6cd6a434a3a57ffdb2622686a6913deed09f5'),
        'kin':(D.parent/'mine/panel.phones.jsonl','c98969ce1b426a7d61ed9d9ce58a46b17b1a4a782b420bb79b8c530d1178b361')}
def labels():
 sig=json.loads((D/'hashes.json').read_text())
 for k in ('lock.queries.jsonl','lock.inputs.jsonl','lock.gold.jsonl'):
  assert sha(D/k)==sig[k]
 rows=load(D/'lock.gold.jsonl');queries=load(D/'lock.queries.jsonl')
 assert [z['id'] for z in rows]==[z['id'] for z in load(D/'lock.inputs.jsonl')]
 iri={z['id']:i for i,z in enumerate(rows)}
 qi={z['word']:i for i,z in enumerate(queries)}
 seen=set();lab=[]
 for group,(f,key) in PROBES.items():
  assert sha(f)==key
  for z in load(f):
   i,j=iri[z['id']],qi[z['word']]
   assert z['word'] in rows[i]['words'] and z.get('query_id',queries[j]['id'])==queries[j]['id']
   assert (i,j) not in seen
   seen.add((i,j))
   lab.append(dict(source=group,id=z['id'],word=z['word'],type=z['type'],strict=z['strict'],i=i,j=j))
 assert len(lab)==72
 return rows,queries,lab
def grouped(records):
 ans={}
 for group in ['ear','kin']:
  x=[v for v in records if v['source']==group]
  def stats(g):
   by={}
   for e in g:by.setdefault(e['word'],[]).append(int(e['hit']))
   return dict(n=len(g),hits=sum(int(v['hit']) for v in g),terms=len(by),macro=float(np.mean([np.mean(z) for z in by.values()])) if by else None,
    by_word={w:[sum(z),len(z)] for w,z in sorted(by.items())})
  d={'all':stats(x)}
  for t in sorted({v['type'] for v in x}):
   d[t]=stats([v for v in x if v['type']==t])
   d['strict_'+t]=stats([v for v in x if v['type']==t and v['strict']])
  both=set(d.get('strict_full',{}).get('by_word',{}))&set(d.get('strict_other',{}).get('by_word',{}))
  d['same_word_comparison']={t:stats([v for v in x if v['strict'] and v['word'] in both and v['type']==t]) for t in ['full','other']}
  ans[group]=d
 return ans
def run(out,methods):
 rows,queries,lab=labels()
 result=dict(part='lock',panel=sha(D/'hashes.json'),script=sha(Path(__file__)),labels={k:key for k,(f,key) in PROBES.items()},models={})
 seen=set()
 for method in methods:
  name,fn=method.split('=',1)
  assert re.fullmatch(r'[A-Za-z0-9_.-]+',name) and name not in seen
  seen.add(name)
  p,sep,t=fn.partition('@');p=Path(p)
  key=sha(p);model=dict(sha256=key)
  if p.suffix=='.npy':
   assert sep and np.isfinite(float(t))
   s=np.load(p,allow_pickle=False).astype(np.float64)
   assert s.shape==(len(rows),len(queries)) and np.all(np.isfinite(s))
   model['threshold']=float(t)
   z=[dict(v,hit=bool(s[v['i'],v['j']]>=float(t)),value=float(s[v['i'],v['j']])) for v in lab]
  else:
   assert p.suffix=='.jsonl' and not sep
   pred=load(p);hyp={int(x['id']):norm(x['text']) for x in pred}
   assert len(pred)==len(hyp)==len(rows) and set(hyp)=={r['id'] for r in rows}
   z=[dict(v,hit=v['word'] in hyp[v['id']]) for v in lab]
  model['groups']=grouped(z);model['items']=z;result['models'][name]=model
 out.mkdir(parents=True,exist_ok=False)
 save(out/'ear.json',result)
 print('OK',sha(out/'ear.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('part',choices=['lock']);p.add_argument('methods',nargs='+')
 p.add_argument('--out',type=Path,required=True)
 a=p.parse_intermixed_args();run(a.out,a.methods)
