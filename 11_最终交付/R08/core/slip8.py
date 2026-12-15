"""Frozen diagnostic. No changes to retrieval scores, decisions or thresholds.
How often does the positive point at its own waveform more strongly than at one-edit rivals?
A spelling contrast defines the evaluation slice, not a claim about dialectal phonemes.
No prompts and no optimization against any new outputs.
"""
from pathlib import Path
import numpy as np
import json,os,sys
from types import SimpleNamespace as NS
from intake8 import ROOT,sha_file
def options(words):
 same=np.zeros((len(words),len(words)),bool);tail=same.copy()
 for j,w in enumerate(words):
  if len(w)<2:continue
  for k,v in enumerate(words):
   if len(v)==len(w) and sum(x!=y for x,y in zip(w,v))==1:
    same[j,k]=True;tail[j,k]=w[-1]==v[-1]
 return same,tail
def rounded(x):return round(float(x),6) if np.isfinite(x) else None
def resample(keys,d):
 groups,idx=np.unique(keys,return_inverse=True)
 v=np.bincount(idx,weights=d);n=np.bincount(idx)
 if len(groups)<5:return None
 rng=np.random.default_rng(87363)
 take=rng.integers(len(n),size=(4000,len(n)))
 delta=v[take].sum(1)/n[take].sum(1)
 return [rounded(q) for q in np.quantile(delta,[.025,.975])]
def arithmetic(win,other,gid,term):
 d=win.astype(int)-other.astype(int)
 return dict(gained=int((d>0).sum()),lost=int((d<0).sum()),mean=rounded(d.mean()),by_group=resample(gid,d),by_word=resample(term,d))
def inspect(m,scores,primary):
 close,tail=options(m.words)
 blocks={'new':m.banks['new']}
 if 'different_held' in m.masks:blocks['held']=m.masks['different_held']
 output={}
 for tag,active in blocks.items():
  i,j=np.nonzero(m.y&active)
  if not len(i):continue
  for title,foil in [('full',np.ones((m.m,m.m),bool)),('close',close),('same_tail',tail)]:
   # A legitimate second word or accepted alias is not a competitor here.
   matrix=foil[j]&~m.allowed[i]
   keep=matrix.any(1)
   ii=i[keep];jj=j[keep];mask=matrix[keep];g=m.gid[ii]
   stats=dict(n=len(ii),words=len(set(jj)),groups=len(set(g)),pairs=int(mask.sum()),models={},contrasts=[])
   output[tag+'_'+title]=stats
   if not len(ii):continue
   win={}
   for name,d in scores.items():
    raw=d.score[ii,jj]
    neg=np.where(mask,d.score[ii],-np.inf)
    high=neg.max(1);at=neg.argmax(1)
    valid=~d.silent[ii]
    bad=valid&(raw<high)
    a=valid&(raw>high);win[name]=a
    overlap=bad&(np.abs(d.t[ii,at]-d.t[ii,jj])<=.38)
    detail=dict(success=int(a.sum()),strict_loss=int(bad.sum()),tie=int(((high==raw)&valid).sum()),silent=int((~valid).sum()),
       macro=rounded(np.mean([a[jj==k].mean() for k in sorted(set(jj))])),close_peak_loss=int(overlap.sum()))
    assert sum(detail[k] for k in ['success','strict_loss','tie','silent'])==len(ii)
    stats['models'][name]=detail
   for base,k in [('r07',primary),('Regular','Closer'),('OldOrder','Ordered'),('Rewind','Ordered'),('Reverse','Ordered'),('OldRewind','OldOrder')]:
    if base in win and k in win:
     stats['contrasts'].append(dict(version=k,baseline=base,**arithmetic(win[k],win[base],g,jj)))
 return output
def execute(sig,panel,out):
 from freeze8 import verify
 from scorejob8 import scores
 sys.path.insert(0,str(ROOT/'panel'))
 from hearscore8 import metadata,matrix,check
 plan=verify(sig);assert panel in ['core','cut'];check(True)
 entry,=[i for i in plan['tables'] if i['type']=='slip' and i['panel']==panel]
 m=metadata(panel);assert not m.private
 model={};audit={}
 for name in entry['keys']:
  p=Path(scores(plan,sig,panel,name))
  model[name]=matrix(p,m,None);audit[name]=sha_file(p)
 result=dict(panel=panel,files=audit,slices=inspect(m,model,plan['primary']))
 assert out.resolve()==ROOT/'formal'/plan['label']/'tables'/(entry['name']+'.json')
 with open(out,'x') as f:json.dump(result,f,allow_nan=False,sort_keys=True,indent=1)
def dev():
 from trial8 import source,wordlist,MASK
 output={}
 for panel in ['cold','proxy']:
  data,g=source(panel);w=wordlist(panel)
  y=np.array([[s in row['ref'] for s in w] for row in g],bool)
  gid=np.array([str(r.get('group','')) for r in data])
  a=y&np.array([(panel=='proxy' or s not in MASK) for s in w])
  m=NS(m=len(w),words=w,banks={'new':a},y=y,allowed=y,masks={},gid=gid)
  models={}
  for folder,names in [('devEdge','Closer Regular BlendEdge MixEdge'),('devOrder','Ordered OldOrder Rewind Reverse OldRewind Aligned')]:
   for k in names.split():
    p=ROOT/'training'/folder/panel/(k+'.npz')
    z=np.load(p)
    assert z['qid'].tolist()==[str(r['id']) for r in g]
    idx=[z['rid'].tolist().index(s) for s in w]
    models[k]=NS(score=z['score'][:,idx],t=z['t'][:,idx],silent=(z['score']==-50).all(1))
  d=inspect(m,models,'Ordered');output[panel]=d
  for title,v in d.items():print('[OVERLAP]',panel,title,v['n'],v['words'],[a['success'] for a in v['models'].values()])
 with open(ROOT/'logs/slip8.json','x') as f:json.dump(output,f,allow_nan=False,indent=1)
def simulated():
 m=NS(m=5,words=['手表','仪表','手臂','表','时间'],y=np.eye(5,dtype=bool),allowed=np.eye(5,dtype=bool),masks={},gid=np.arange(5))
 m.banks={'new':m.y};m.allowed[0,1]=True
 x=np.eye(5);x[0,1]=3;x[1,0]=3;x[2,0]=1;x[3,:]=-np.inf
 d=NS(score=x,silent=np.arange(5)==3,t=np.zeros((5,5)))
 a=inspect(m,{'r07':d,'Ordered':d},'Ordered')
 assert a['new_close']['n']==3 and a['new_close']['pairs']==3
 assert a['new_same_tail']['n']==1 and a['new_full']['models']['r07']['silent']==1
 v=a['new_close']['models']['r07'];assert (v['success'],v['tie'],v['strict_loss'])==(1,1,1)
 print('[SYNTHETIC-NEIGHBOR] OK')
if __name__=='__main__':
 import argparse
 if sys.argv[1:]==['simulate']:simulated()
 elif sys.argv[1:]==['dev']:dev()
 else:
  parser=argparse.ArgumentParser();parser.add_argument('sig');parser.add_argument('panel');parser.add_argument('--out',type=Path,required=True)
  a=parser.parse_args();execute(a.sig,a.panel,a.out)
