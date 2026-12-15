"""Calibrate without using the label, duration in characters or a word-specific prior.
Check generalization to complete, independently held-out training dictionaries, then refit once.
"""
from forest8 import checksum,export,apply,BASE
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
import json,numpy as np,sys,time,math
def readset(path,count):
 pieces=[];lab=[];weights=[];bank=[];spec=None;files=[]
 for j in range(count):
  q=path/('b%03d.npz'%j)
  with np.load(q) as z:
   s=json.loads(str(z['spec'].item()));files.append(checksum(q))
   if spec is None:spec=s
   assert spec==s
   x=z['ft'];y=z['truth'];w=z['weights']
   if j%7==1:assert len(y)==np.prod(z['shape']) and w.min()==w.max()==1.
   pieces.append(x);lab.append(y);weights.append(w);bank.append(np.full(len(y),j,dtype='int32'))
 return np.concatenate(pieces),np.concatenate(lab),np.concatenate(weights),np.concatenate(bank),spec,files
def scope(spec,cols,variant):
 # Groups are aligned to sensors8, with fixed offsets for each acoustic stream.
 n=4+int(spec['extra'])+int(bool(spec['unit']))
 assert cols==5+8*n+9+27
 keep=np.ones(cols,dtype=bool)
 if not (variant in ('full','small','noctc','sizeonly','noc')):raise ValueError(variant)
 # Raw score and peak location are taken from the same consensus. 'small' deliberately
 # drops the later per-stream summaries only; it cannot remove that stream from the consensus.
 if variant=='small' and spec['unit']:keep[5+8*(n-1):5+8*n]=False
 if variant=='noc' and spec['extra']:keep[5+8*4:5+8*5]=False
 if variant=='noctc':
  keep[-33:]=False
  keep[-27:-18]=True
  keep[-23]=False  # expected alignment weighted by the CTC nonblank probability
 if variant=='sizeonly':
  keep[:]=False;keep[0]=True;keep[-36]=True
 return np.flatnonzero(keep)
def fit(x,y,w,seed,iters):
 model=HistGradientBoostingClassifier(learning_rate=.092,max_iter=iters,l2_regularization=4.8,max_depth=5,max_leaf_nodes=13,
          min_samples_leaf=64,early_stopping=False,max_bins=160,random_state=seed)
 model.fit(x,y,sample_weight=w)
 tree=export(model)
 subset=x[::max(1,len(x)//512)]
 assert np.max(np.abs(model.decision_function(subset)-apply(tree,subset.astype('float32'))))<1e-6
 return model,tree
def metrics(s,y):
 order=np.argsort(-s);m=y[order].cumsum();n=np.arange(1,len(s)+1)
 rates=m/n
 last=np.r_[s[order[:-1]]!=s[order[1:]],True]
 def at(p):
  r=np.flatnonzero((rates>=p)&last)
  return [0,None] if not len(r) else [int(m[r[-1]]),float(s[order[r[-1]]])]
 curve=[]
 for t in (-1.,0.,.5,1.,1.5,2.,2.5,3.,3.5,4.,4.5,5.):
  pred=s>=t;tp=int(y[pred].sum());fp=int(pred.sum()-tp)
  curve.append([t,tp,fp,round(tp/max(1,tp+fp),5),round(float(tp/y.sum()),5)])
 return dict(total=len(s),events=int(y.sum()),ap=round(float(average_precision_score(y,s)),6),p75=at(.75),p90=at(.90),curve=curve)
def train(split,name,n,variant='full',iters=108):
 tic=time.monotonic();seed=811292
 a,y,w,bank,meta,files=readset(BASE/'training'/('calib8_'+split),n)
 indices=scope(meta,a.shape[1],variant)
 x=a[:,indices].astype(np.float32)
 assert np.isfinite(x).all()
 print('[READY]',x.shape,int(y.sum()),float(w.sum()),round(time.monotonic()-tic,2))
 valid=(bank%7)==1
 pre,tree=fit(x[~valid],y[~valid],w[~valid],seed,iters)
 v=metrics(pre.decision_function(x[valid]),y[valid])
 print('[HOLD]',v['events'],v['ap'],v['p75'],v['p90'],round(time.monotonic()-tic,2))
 path=BASE/'models'/(name+'.json')
 _,tree=fit(x,y,w,seed,iters)
 record=dict(fit=meta,order=files,columns=indices.tolist(),iters=iters,seed=seed,script=checksum(Path(__file__)),mode=variant)
 with open(path,'x') as f:json.dump(dict(spec=record,tree=tree),f,separators=(',',':'),allow_nan=False)
 with open(BASE/'logs'/(name+'.json'),'x') as f:json.dump(dict(control=v,model=checksum(path)),f,indent=1)
 print('[OUT]',checksum(path),round(time.monotonic()-tic,2))
from pathlib import Path
if __name__=='__main__':train(sys.argv[1],sys.argv[2],int(sys.argv[3]),*(sys.argv[4:5]))

