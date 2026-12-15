"""Re-evaluate the same old arrays and quantify sensitivity to framing without naming anything.
This summary contains numerical totals and release fingerprints only.
"""
from intake8 import ROOT,sha_file
from pathlib import Path
import numpy as np,json,sys
from sklearn.metrics import average_precision_score
def stat(x,y):
 hit=(x==x.max(1,keepdims=True))&((x==x.max(1,keepdims=True)).sum(1,keepdims=True)==1)
 active=y.any(0)
 def ap(v,t):return float(average_precision_score(t.flatten(),v.flatten()))
 macro=np.mean([ap(x[:,k],y[:,k]) for k in np.flatnonzero(active)])
 return dict(n=len(y),bank=y.shape[1],words=int(active.sum()),events=int(y.sum()),top1=int((y&hit).sum()),
  ap=ap(x,y),macro=float(macro),at4=dict(tp=int(((x>=4)&y).sum()),fp=int(((x>=4)&~y).sum())))
def units():
 result={}
 for p in ['proxy','cold','dev','old']:
  a={}
  for k in ['gridB','unitearly','unitlate','unitall','unitjoined']:
   path=ROOT/'training'/('unit.'+k+'.'+p+'.npz')
   z=np.load(path)
   if not a:w=z['w'];y=z['y']
   assert np.array_equal(w,z['w']) and np.array_equal(y,z['y'])
   a[k]=dict(sha256=sha_file(path),**stat(z['a'],y))
   print('[OLD]',k,p,a[k]['events'],a[k]['top1'],round(a[k]['ap'],5))
  result[p]=a
 return result
def frame():
 from trial8 import wordlist,source
 data={}
 for p in ['proxy','cold']:
  w=wordlist(p);g=source(p)[1]
  y=np.array([[t in r['ref'] for t in w] for r in g],bool)
  base=ROOT/'training/devRepeat'/p
  result={}
  def read(k):
   z=np.load(base/(k+'.npz'));assert [str(r['id']) for r in g]==z['qid'].tolist()
   ix=[z['rid'].tolist().index(t) for t in w];assert len(ix)==len(w)
   return [z[c][:,ix] for c in ['raw','score','t']]
  for name in ['soundThin','soundLong']:
   first=read(name+'_native')
   for s in ['native','pads','again','faster','slower','mean','stable','rate','frame','high']:
    k=name+'_'+s
    r=read(k);table={}
    for j,c in enumerate(['raw','score']):
     x=first[j];b=r[j];d=x-b
     t=0. if j else 4.1
     hit=(y&(x>=t));now=(y&(b>=t))
     top=y&(x==x.max(1,keepdims=True));topnow=y&(b==b.max(1,keepdims=True))
     table[c]=dict(shifts=np.quantile(abs(d[y]),[.1,.5,.9,.99]).tolist(),limit=t,
      first_hits=int(hit.sum()),now_hits=int(now.sum()),lost=int((hit&~now).sum()),gain=int((~hit&now).sum()),
      top_lost=int((top&~topnow).sum()),top_gain=int((topnow&~top).sum()),top_same=int((x.argmax(1)==b.argmax(1)).sum()),
      yes_peak_moves_gt_0_5=int((abs(r[2][y]-first[2][y])>.5).sum()))
    result[k]=table
    if k in ('soundThin_native','soundThin_pads','soundThin_again'):print('[FRAME]',p,k,table['score'])
  data[p]=result
 return data
if __name__=='__main__':
 out=dict(units=units(),frame=frame())
 with open(ROOT/'logs/views8.json','x') as f:json.dump(out,f,ensure_ascii=False,indent=1,allow_nan=False)

