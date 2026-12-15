"""Paired keyword scoring on the R05 frequency panel, supports N x Q similarities or ASR text."""
from pathlib import Path
import json,re,hashlib,argparse
import numpy as np
from rapidfuzz.distance import Levenshtein as L
D=Path(__file__).resolve().parent/'frequency'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=1,ensure_ascii=False,allow_nan=False))
def load(p):return list(map(json.loads,p.open()))
def norm(x):return ''.join(c.lower() for c in re.sub(r'\[[^\]]*\]','',x) if c.isalnum())
def ratio(a,b):return float(a)/float(b) if b else None
def basic(y,x):
 tp=int((x&y).sum());fp=int((x&~y).sum());pos=int(y.sum())
 return dict(hits=tp,events=pos,FP=fp,p=ratio(tp,tp+fp),r=ratio(tp,pos),f1=ratio(2*tp,tp+fp+pos))
def stats(y,x,rows):
 v=basic(y,x);pos=y.any(1)
 perhit=(y&x).sum(0);perpos=y.sum(0)
 v['macro_r']=float((perhit[perpos>0]/perpos[perpos>0]).mean())
 v['macro_f1']=float((2*perhit[perpos>0]/(x.sum(0)+perpos)[perpos>0]).mean())
 v['false_pairs_any_row']=int((x&~y).any(1).sum())
 v['false_pairs_per_hour']=round(v['FP']*3600/sum(z['sec'] for z in rows),4)
 v['rows_all_right']=int((x==y).all(1).sum())
 v['more_than_one']=int((x.sum(1)>1).sum())
 v['subsets']={}
 for group in ('negative','positive','random','character','contrast'):
  mask={'positive':pos,'negative':~pos}.get(group,np.array([z['reason'].split(':')[0]==group for z in rows]))
  if not mask.any():continue
  v['subsets'][group]=dict(n=int(mask.sum()),FP_rows=int((x[mask]&~y[mask]).any(1).sum()),FP_pairs=int((x[mask]&~y[mask]).sum()))
 contrast=[(i,z['reason'].split(':')[1]) for i,z in enumerate(rows) if z['reason'].startswith('contrast:')]
 return v
def ranks(y,s):
 # threshold grouping, so tied scores do not profit from id order
 def ap(y,s):
  order=np.argsort(-s)
  v=s[order];n=np.flatnonzero(np.r_[v[:-1]!=v[1:],True])+1
  t=np.cumsum(y[order])[n-1]
  return float((np.diff(np.r_[0,t])*t/n).sum()/y.sum())
 aps=[ap(y[:,i],s[:,i]) if y[:,i].any() else None for i in range(s.shape[1])]
 # conservative handling of ties at rank boundary
 cutoff=[np.partition(s,-k,axis=1)[:,-k] for k in (1,5)]
 rank=np.array([[(z>=v).sum() for v in z[m]] for z,m in zip(s,y) if m.any()],dtype=object)
 r=[int(np.sum(r<=k)) for k in (1,5) for r in [np.concatenate(rank)]]
 return dict(mAP=float(np.mean([a for a in aps if a is not None])),microAP=ap(y.flatten(),s.flatten()),r1=r[0],r5=r[1],events=int(y.sum()),pos_rows=int(y.any(1).sum()),per_word_AP=aps)
def recommend(y,s):
 neg=s[~y.any(1)].max(1)
 results={}
 for cap in (.01,.05):
  # strict: reject threshold ties that exceed the cap.
  v=float(np.sort(neg)[::-1][int(len(neg)*cap)])
  results[str(cap)]=float(np.nextafter(v,np.inf))
 o=np.argsort(-s.flatten());v=s.flatten()[o];n=np.flatnonzero(np.r_[v[:-1]!=v[1:],True])+1
 f1=2*np.cumsum(y.flatten()[o])[n-1]/(n+y.sum())
 results['best_f1']=float(v[n[np.argmax(f1)]-1])
 return results
def boot(y,a,b,rows):
 # Paired bootstrap by speaker components and separately by query, 4000 samples.
 rng=np.random.default_rng(50403)
 speakers,ix=np.unique([r['speaker'] for r in rows],return_inverse=True)
 def aggregate(x):return np.bincount(ix,weights=x,minlength=len(speakers))
 who=rng.integers(len(speakers),size=(4000,len(speakers)))
 active=np.flatnonzero(y.sum(0)>0);what=rng.integers(len(active),size=(4000,len(active)))
 def ci(x):
  return [round(float(v),7) for v in np.quantile(x,[.025,.975])]
 def calculate(x):
  tp=(y&x).sum(1); pred=x.sum(1)
  h=aggregate(tp)[who].sum(1)
  n=aggregate(pred)[who].sum(1)
  e=aggregate(y.sum(1))[who].sum(1)
  word=((y&x).sum(0)[active]/y.sum(0)[active])[what].mean(1)
  return dict(f1=2*h/(e+n),r=h/e,macro_r=word,fp_rows=aggregate((x&~y).any(1))[who].sum(1)/aggregate(np.ones(len(rows)))[who].sum(1))
 first,second=calculate(a),calculate(b)
 return dict(gain=int((y&b&~a).sum()),loss=int((y&a&~b).sum()),fp_added=int((~y&b&~a).sum()),fp_removed=int((~y&a&~b).sum()),intervals={k:ci(second[k]-v) for k,v in first.items()})
def score(part,out,methods):
 hashes=json.load(open(D/'hashes.json'))
 for suffix in ('inputs','queries','gold'):
  p=D/f'{part}.{suffix}.jsonl';assert sha(p)==hashes[p.name]
 rows=load(D/f'{part}.gold.jsonl');queries=load(D/f'{part}.queries.jsonl')
 assert [z['id'] for z in rows]==[z['id'] for z in load(D/f'{part}.inputs.jsonl')]
 words=[z['word'] for z in queries]
 y=np.array([[w in z['words'] for w in words] for z in rows]);assert y.sum()>0
 data=dict(panel=sha(D/'hashes.json'),scorer=sha(Path(__file__)),part=part,words=words,N=len(rows),Q=len(queries),models={},paired={})
 decisions={};path={}
 for method in methods:
  name,fn=method.split('=',1)
  assert re.fullmatch(r'[A-Za-z0-9_.-]+',name) and name not in data['models']
  p,sep,t=fn.partition('@');p=Path(p)
  model=dict(sha256=sha(p))
  x=None
  if p.suffix=='.npy':
   s=np.load(p,allow_pickle=False).astype(np.float64)
   assert s.shape==y.shape and np.all(np.isfinite(s))
   model['rank']=ranks(y,s)
   if sep:
    model['threshold']=float(t);assert np.isfinite(float(t))
    x=s>=float(t)
   else:assert part=='freqdev','frozen threshold required'
   if part=='freqdev':
    model['dev_thresholds']={k:dict(threshold=v,**stats(y,s>=v,rows)) for k,v in recommend(y,s).items()}
  elif p.suffix=='.jsonl':
   assert not sep
   pred=load(p)
   hyp={int(z['id']):norm(z['text']) for z in pred}
   assert len(pred)==len(hyp)==len(rows) and set(hyp)=={z['id'] for z in rows}
   x=np.array([[w in hyp[z['id']] for w in words] for z in rows])
   model['asr']=dict(chars=sum(len(z['ref']) for z in rows),errors=sum(L.distance(z['ref'],hyp[z['id']]) for z in rows),exact=sum(z['ref']==hyp[z['id']] for z in rows),blank=sum(not hyp[z['id']] for z in rows))
  else:raise ValueError(fn)
  if x is not None:
   decisions[name]=x;model['fixed']=stats(y,x,rows)
   model['perword']={w:basic(y[:,i],x[:,i]) for i,w in enumerate(words)}
   model['contrast_specific_fp']=sum(int(x[i,words.index(z['reason'].split(':')[1])]) for i,z in enumerate(rows) if z['reason'].startswith('contrast:'))
  data['models'][name]=model
  print(name,model.get('fixed',{}).get('hits'),model.get('rank',{}).get('mAP'),model.get('fixed',{}).get('FP'))
 if decisions:
  base=next(iter(decisions));data['reference']=base
  for k,x in decisions.items():
   if k!=base:data['paired'][k]=boot(y,decisions[base],x,rows)
 out.mkdir(parents=True,exist_ok=False)
 save(out/'summary.json',data)
 print('[DONE]',out,sha(out/'summary.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('part',choices=['freqdev','freq']);p.add_argument('methods',nargs='+')
 p.add_argument('--out',type=Path,required=True)
 a=p.parse_intermixed_args();score(a.part,a.out,a.methods)
