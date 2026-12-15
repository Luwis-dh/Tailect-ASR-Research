"""Threshold diagnostics for development panels. No individual results on held-back data."""
from pathlib import Path
import sys,numpy as np,json
from sklearn.metrics import average_precision_score
C=Path('/dev/shm/r08');R=Path(__file__).resolve().parents[1]
def quick(z,y):
 i=(-z.ravel()).argsort(kind='stable');g=y.ravel()[i];k=g.cumsum()
 p=k/np.arange(1,len(g)+1);ap=float(p[g].mean())
 at=int(max(np.r_[0,k[p>=.75]]))
 return round(ap,4),at
def stats(z,y):
 i=(-z.ravel()).argsort(kind='stable');g=y.ravel()[i];k=g.cumsum()
 p=k/np.arange(1,len(g)+1)
 pos=np.flatnonzero(p>=.76)
 return round(float(z.ravel()[i[pos[-1]]]) if len(pos) else 1.,5),int(k[pos[-1]]) if len(pos) else 0
def details(file):
 a=np.load(file);y=a['y'];rows={}
 for j in range(3):
  r=a['raw'][j];b=a['bg'][j]
  mid,q,qb,qt=np.quantile(b,[.45,.95,.985,.997],axis=0)
  scales={
   'score':r,'base':r-.60*qb,'median':r-.74*mid,'q':r-.95*q,'rare':r-.6*qt,
   'shift':r-.4*qb-.45*mid,'rel':(r-mid)/(.07+.5*(qb-mid)),
   'z':(r-b.mean(0))/(.05+b.std(0)),
   'ratio':(r-mid)/(.07+qb-mid)}
  rows[j]={}
  for k,z in scales.items():
   ap,at=quick(z,y);cut,hit=stats(z,y)
   rows[j][k]=dict(ap=ap,p75=at,p76=hit,edge=cut)
 return rows
def show(name):
 d={label:details(C/f'meta8.{name}.{label}.npz') for label in ['proxy','dev','old','cold']}
 p=R/'logs'/('calibrate.'+name+'.json')
 if not p.exists():p.write_text(json.dumps(d,indent=1))
 for mode in [0,2]:
  for m in d['proxy'][mode]:
   print('[THRESH]',name,mode,m,*(str(f"{q[mode][m]['ap']:.3f}/{q[mode][m]['p76']}@{q[mode][m]['edge']:.3f}") for q in d.values()))
if __name__=='__main__':
 for name in sys.argv[1:]:show(name)
