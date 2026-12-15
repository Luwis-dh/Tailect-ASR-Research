"""Post-freeze artificial-name audit. Never use this as a test of meaning.
Uses the same deterministic longest-first transducer as the training diagnostic.
No reference words, recording ids or predictions are written to the public table.
"""
from pathlib import Path
import sys,json,os,numpy as np
from freeze8 import verify,ROOT,immutable,sha_file
from lesson8 import rename,retag
from rapidfuzz.distance import Levenshtein as L
def assignment(s,nm):
 parts=[];events=set();i=0
 while i<len(s):
  w=max((t for t in nm if s.startswith(t,i)),key=len,default=None)
  if w is None:parts.append(s[i]);i+=1
  else:parts.append(nm[w]);i+=len(w);events.add(w)
 out=''.join(parts)
 assert out==retag({'ref':s},nm)['ref']
 return out,events
def counts(truth,emits,mask):
 hit=emits&truth&mask;false=emits&~truth&mask
 n=truth&mask;words=n.any(0)
 def ratio(x,y):return round(float(x/y),7) if y else None
 return dict(events=int(n.sum()),detected=int(hit.sum()),words=int(words.sum()),fp=int(false.sum()),
             fp_utterances=int(false.any(1).sum()),precision=ratio(hit.sum(),hit.sum()+false.sum()),
             recall=ratio(hit.sum(),n.sum()),macro=float(np.mean(hit[:,words].sum(0)/n[:,words].sum(0))) if words.any() else None)
def contrast(truth,a,b,mask,groups):
 x=truth&mask;P=np.flatnonzero(x.any(0))
 i,j=np.where(x)
 t=a[i,j].astype('int16')-b[i,j].astype('int16')
 rng=np.random.default_rng(858881)
 def test(ids):
  ix=np.unique(ids,return_inverse=True)[1]
  m=np.bincount(ix,weights=t);n=np.bincount(ix)
  if len(m)<2:return None
  sample=rng.integers(len(m),size=(5000,len(m)))
  rates=m[sample].sum(1)/np.maximum(1.,n[sample].sum(1))
  return dict(groups=len(m),q025_50_975=np.quantile(rates,[.025,.5,.975]).tolist())
 return dict(n=len(i),improved=int((t>0).sum()),worsened=int((t<0).sum()),by_word=test(j),by_source=test(groups[i]))
def evaluate(gold,words,seeds,hyps,groups,held,baseline):
 nm=rename(words)
 assert len(set(nm.values()))==len(words)
 def search(h):return np.array([[nm[w] in v for w in words] for v in h],bool)
 expected,events=zip(*(assignment(t,nm) for t in gold))
 truth=np.array([[w in z for w in words] for z in events],bool)
 included=search(expected)
 assert (included|~truth).all()
 new=np.broadcast_to([w in seeds for w in words],truth.shape)
 assert held.shape==truth.shape and len(gold)==len(groups)
 all_rows=np.ones_like(truth)
 masks={'all':all_rows,'new':new,'factory':~new}
 predictions={k:search(v) for k,v in hyps.items()}
 assert all(v.shape==truth.shape for v in predictions.values())
 clashes=search(gold)
 remain=held&truth&new
 summary=dict(targets=len(seeds),bank=len(words),sentences=len(gold),overlap_removed=int(sum(w in v for v in gold for w in words)-truth.sum()),
              accidental_input=int(clashes.sum()),accidental_output=int((included&~truth).sum()),models={},baseline=baseline)
 for k,ys in hyps.items():
  e=sum(L.distance(a,b) for a,b in zip(ys,expected,strict=True));orig=sum(L.distance(a,b) for a,b in zip(ys,gold,strict=True))
  pred=predictions[k]
  stats={a:counts(truth,pred,m) for a,m in masks.items()}
  stats.update(alias_errors=e,alias_letters=sum(map(len,expected)),orig_errors=orig,orig_letters=sum(map(len,gold)),
     exact=sum(int(a==b) for a,b in zip(ys,expected)),inserts_in_absent=int((pred.any(1)&~truth.any(1)).sum()),
     hits_different_held=int((pred&remain).sum()),events_different_held=int(remain.sum()),
     paired_to_wrong=contrast(truth,pred,predictions[baseline],new,groups))
  summary['models'][k]=stats
 return summary
def score(s,p):
 os.umask(0o077);assert p in ('core','cut','playback')
 plan=verify(s)
 root=ROOT/'formal'/plan['label'];tab=root/'tables';tab.mkdir(exist_ok=True,mode=0o700)
 keys=plan['renamed'][p];baseline=keys[0]
 assert set(keys)<=set(plan['panels'][p])
 assert plan['models'][baseline]['mode']=='aliaswrong'
 sys.path.insert(0,str(ROOT/'panel'))
 from score8 import rows,SOLO,norm,mappings,contexts,seal8,ROOT8
 seal8(ROOT8/'seal8.sha256')
 seeds,rows0=mappings(p)
 words=sorted(set(seeds)|SOLO);by={w:i for i,w in enumerate(words)}
 held=np.zeros((len(rows0),len(words)),bool)
 for i,w,_ in contexts(p,seeds,rows0).get('different_held',[]):held[i,by[w]]=True
 data={};fp={}
 for k in keys:
  src=root/p/(k+'.jsonl');meta=json.load(open(root/p/(k+'.summary.json')))
  assert meta['outputs']==sha_file(src)
  obj=rows(src);assert [a['id'] for a in obj]==[a['id'] for a in rows0]
  data[k]=[norm(z['text']) for z in obj];fp[k]=meta['outputs']
 out=evaluate([z['ref'] for z in rows0],words,set(seeds),data,np.array([z['group'] for z in rows0]),held,baseline)
 out.update(files=fp,panel=p,signature=s)
 print('[ALIAS]',p,len(data),immutable(tab/(p+'.alias.json'),out))
def verify_sim():
 ws=['人家','走路','人'];nm=rename(ws);seed=set(ws[:2])
 h=['人家','人走路','好好','走路','我呢']
 a=[assignment(t,nm)[0] for t in h]
 z=evaluate(h,ws,seed,dict(out=a,control=['']*5),np.array([0,0,1,1,1]),np.ones((5,3),bool),'control')
 v=z['models']['out'];assert z['overlap_removed']==1 and v['new']['detected']==3 and v['alias_errors']==0
 assert v['all']['detected']==4 and v['all']['fp']==0 and v['paired_to_wrong']['improved']==3
 print('[SIMULATED] aliases passed')
if __name__=='__main__':
 if sys.argv[1:] == ['--verify']:verify_sim()
 else:score(*sys.argv[1:])

