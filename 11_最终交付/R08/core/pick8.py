"""Choice aid for an *alert*, using only already opened historical development data.
Every threshold is global across the two sets and the complete enrollment set.
No final-panel knowledge enters. Saves a complete sensitivity curve for later inspection.
"""
from pathlib import Path
from collections import Counter
from intake8 import ROOT,sha_file
from hearddev8 import source,wordlist,average_precision_score
import numpy as np,sys,json
METHODS={
 'devThin':'soundThin soundBlind','devLong':'soundLong','devLink':'soundTrace soundReach',
 'devCup':'soundCup soundMug soundMute','devHead':'soundTide soundRange',
 'devCourt':'Joined Early Pair Trio Voice Trim Calm Meet',
 'devEdge':'Closer Regular BlendEdge MixEdge GuardEdge',
 'devOrder':'Ordered Aligned Sync',
 'devExact':'Exact BothFrames PairExact PairedFrames',
 'devDual':'speechGrid dualGrid','devMicro':'microGrid boundGrid'}
def load(part):
 _,rows=source(part);words=wordlist(part)
 mask=np.array([[w in t['ref'] for w in words] for t in rows],bool)
 return rows,words,mask
def info(path,data):
 rows,w,y=data
 f=np.load(path)
 assert f['qid'].tolist()==[str(r['id']) for r in rows]
 columns=f['rid'].tolist();ix=[columns.index(v) for v in w]
 assert len(ix)==len(columns)
 x=f['score'][:,ix];assert x.shape==y.shape
 assert np.isfinite(x).all()
 pop=y.sum(0)
 ap=float(average_precision_score(y.flatten(),x.flatten()))
 unique=(x==x.max(1,keepdims=True));unique&=(unique.sum(1,keepdims=True)==1)
 top=int((unique&y).sum())
 def score(t):
  pick=x>=t
  good=(pick&y).sum(0);fp=(pick&~y).sum()
  macro=float((good[pop>0]/pop[pop>0]).mean())
  return [int(good.sum()),int(fp),round(macro,6),int((good>0).sum())]
 return dict(ap=round(ap,6),top=top,n=int(y.sum()),digest=sha_file(path)),score
def examine(folder,tag,rows):
 current=[];use={}
 for p,q in rows.items():
  path=ROOT/'training'/folder/p/(tag+'.npz')
  v,f=info(path,q);current.append(f);use[p]=v
 steps=np.arange(-3,6.51,.25) if tag.startswith('sound') else np.arange(-1,10.51,.25)
 curve=[]
 for level in steps:
  a,b=[f(level) for f in current];tp=a[0]+b[0];fp=a[1]+b[1];n=tp+fp
  precision=tp/max(1,n)
  # Purposefully favor conservative precision over a peak at a single cutoff.
  # Report both panels in full even if a group abstains at the chosen point.
  recall=.5*(a[0]/201.+b[0]/84.)
  macro=.5*(a[2]+b[2])
  weak=tp>=25 and fp*3<=tp
  limit=tp>=25 and tp>=4*fp
  curve.append(dict(thr=float(level),proxy=a,cold=b,tp=tp,fp=fp,precision=round(precision,6),
     ordinary=bool(weak),conservative=bool(limit),recall=round(recall,6),macro=round(macro,6)))
 assert use['proxy']['n']==201 and use['cold']['n']==84
 def choose(key):
  good=[v for v in curve if v[key]]
  # If passing points are isolated, take the first with a passing successor.
  if not good:return None
  return next((a for a,b in zip(curve,curve[1:]) if a[key] and b[key]),good[0])
 choice=choose('conservative') or choose('ordinary')
 simple=.5*(use['proxy']['ap']+use['cold']['ap'])
 top=.5*sum(v['top']/v['n'] for v in use.values())
 score=round(.50*simple+.15*top+.20*choice['recall']+.15*choice['macro'],6) if choice else None
 return dict(parts=use,ap=round(simple,6),top=round(top,6),choice=choice,grade=score,curve=curve,folder=folder)
def calculate():
 data={p:load(p) for p in ['proxy','cold']};rank={}
 for folder,cands in METHODS.items():
  for name in cands.split():
   if all((ROOT/'training'/folder/p/(name+'.npz')).exists() for p in data):
    rank[name]=examine(folder,name,data)
 return rank
def main():
 d=calculate()
 for tag in sorted(d,key=lambda k:-(d[k]['grade'] or 0)):
  v=d[tag];c=v['choice']
  print('[GUIDE]',tag,v['grade'],[v['parts'][k]['ap'] for k in ('proxy','cold')],v['top'],
    [c['thr'],c['proxy'][:2],c['cold'][:2],c['precision']] if c else '-')
 if len(sys.argv)>1:
  assert sys.argv[1].isalnum()
  with open(ROOT/'logs'/(sys.argv[1]+'.json'),'x') as f:
   json.dump(dict(rank=d,code=sha_file(__file__)),f,allow_nan=False,indent=1)
if __name__=='__main__':main()
