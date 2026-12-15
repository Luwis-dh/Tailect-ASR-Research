"""Evaluate lexical matches without a keyword prior or decoder transcript.
User-selected query reports a ranked excerpt even when the word is absent."""
from pathlib import Path
import numpy as np,sys,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'panel'))
from score import norm,present,valid,rows
def get(part,key):return rows(D/(part+'.'+key+'.jsonl'))
def score(part,a):
 words=sorted(json.load(open(D/'solo.json')))
 g=get('panel/'+part,'gold')
 tags=[norm(z['text']) for z in get(part,'V51')]
 assert len(g)==len(a)==len(tags)
 y=np.array([[w in z['keywords'] and valid(z['ref'],w) for w in words] for z in g])
 take=np.array([[present(x,w,True) for w in words] for x in tags])
 other=np.array([[not present(z['ref'],w,True) for w in words] for z in g])
 rank=(-a).argsort(1).argsort(1)+1
 inv=(-a).argsort(0).argsort(0)+1
 def sub(mask):
  q=mask[:,None]&y
  return dict(n=int(q.sum()),top1=int((q&(rank==1)).sum()),top5=int((q&(rank<=5)).sum()),missed=int((q&~take).sum()),miss_top1=int((q&~take&(rank==1)).sum()),miss_top5=int((q&~take&(rank<=5)).sum()))
 result={'all':sub(np.ones(len(y),bool)),'other_source':sub(np.array([z['source']!='magic' for z in g]))}
 result['nwords']=int(y.any(0).sum())
 result['first_three']=int((y&(inv<=3)).any(0).sum())
 for t in [.60,.70]:
  u=(a>=t)&~take
  result[str(t)]=dict(recovered_candidates=int((u&y).sum()),spurious_candidates=int((u&other).sum()),spurious_rows=int((u&other).any(1).sum()))
 return result
def run():
 out={}
 for part in ['dev','lock','transfer','general','reserve']:
  for k in ['ctc','trained','student','finder']:
   f=D/(part+'.'+k+('.npz' if k in ['student','finder'] else '.npy'))
   if not f.exists():continue
   a=np.load(f);a=a if k in ['ctc','trained'] else a['score']
   s=score(part,a);out[part+'.'+k]=s
   print(part,k,s['all'],s['first_three'],s['0.6'])
 with open(D/'spotstats.json','x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':run()
