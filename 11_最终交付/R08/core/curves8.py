"""Development only. Compare pure sound and text baseline without forced inclusion of a target."""
from scale8 import *
def load(label,grids):
 z=np.load(C/f'meta8.manyA.{label}.npz')
 d={};y=z['y']
 for k,u,v in zip(['a','t','at'],z['raw'],z['bg']):
  mid,hi=np.quantile(v,[.45,.985],axis=0)
  d[k]=(u-mid)/(.07+hi-mid)
  d[k+'c']=u-.60*hi
  d[k+'x']=u
 for name in grids:
  g=np.load(R/f'rival/grid8/scores.{name}.{label}.npz')
  assert np.array_equal(y,g['y']) and z['words'].tolist()==g['words'].tolist()
  d[name]=g['raw'];d[name+'t']=g['t'];d[name+'bg']=g['bg']
  mid,hi=np.quantile(g['bg'],[.45,.985],axis=0)
  d[name+'c']=g['raw']-.4*hi
 d['words']=z['words'];d['t0']=z['t'][0];d['t1']=z['t'][1];d['t2']=z['t'][2]
 return d,y
def compute(d,g):
 r={};v=np.mean([d[x] for x in g],axis=0)
 c=np.mean([d[x+'c'] for x in g],axis=0)
 a=d['a'];s=d['t']
 r.update(raw=v,adjust=c,patch=a,script=s,merged=d['at'])
 # Fixed-scale score combinations, chosen using opened material. Per-example, invariant to bank size.
 for strength in [.7,1.4,2.8,5.6,9.,15.]:
  r['sound'+str(strength)]=v+strength*(a-1.)
  r['adjust'+str(strength)]=c+strength*(a-1.)
  r['letters'+str(strength)]=v+strength*(d['at']-1.)
  r['script'+str(strength)]=v+strength*(s-1.)
 r['pro1']=v+10.*(s-1.)+4.*(a-1.)
 r['pro2']=v+20.*(s-1.)+8.*(a-1.)
 r['pro3']=v+30.*(s-1.)+5.*(a-1.)
 return r
def main(args):
 q={}
 for label in ['proxy','dev','old','cold']:
  d,y=load(label,args);u=compute(d,args)
  q[label]={}
  for k,z in u.items():
   ap,h=quick(z,y);cut,t=stats(z,y)
   n=((-z).argsort(1).argsort(1)[y]==0).sum()
   q[label][k]=dict(ap=ap,p75=h,hit=int(n),cut=cut,p76=t)
 for k in q['proxy']:
  print('[CURVE]',k,' '.join('%0.4f/%d/%d@%.2f'%(q[p][k]['ap'],q[p][k]['hit'],q[p][k]['p75'],q[p][k]['cut']) for p in q))
 file=R/'logs'/('curves.'+'-'.join(args)+'.json')
 if not file.exists():file.write_text(json.dumps(q,indent=1))
if __name__=='__main__':main(sys.argv[1:])
