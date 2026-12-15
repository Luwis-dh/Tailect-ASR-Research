from pathlib import Path
import numpy as np,json,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'panel'))
import score
from scipy.optimize import minimize
from scipy.special import expit
def truth(split):
 g=score.load(D/'panel'/(split+'.gold.jsonl'))
 q=score.load(D/'panel'/(split+'.queries.jsonl'))
 return np.array([[w['word'] in z['words'] for w in q] for z in g]),g
def mats(split):
 keys=['direct1e1400','direct1e1400z','context1e1400','context1e1400z','one2200','one2200z','many2200','many2200z','label1e1400','label1e1400z']
 def load(name):return np.load(D/(split+'.'+name+'.npy'))
 d={k:load(k) for k in keys}
 for k in ('port_avg_direct','port_avg_bridge'):d[k]=np.load(D/'alt'/(split+'.'+k+'.npy'))
 for k in ['context1e1400','many2200','label1e1400']:
  d[k+'_loc']=load(k+'.loc')
 return d
def design(d):
 base=[(d[k]+.1)*10 for k in ('port_avg_direct','port_avg_bridge')]
 for k in ['direct1e1400','context1e1400','one2200','many2200']:
  base.extend([d[k]*6-2,d[k+'z']])
 dist=lambda a,b:np.abs(d[a+'_loc'].mean(-1)-d[b+'_loc'].mean(-1))
 # Coordinates only used to raise confidence where two non-text paths agree.
 base.extend([np.maximum(0,1-dist('context1e1400','many2200')/6)])
 lemma=[d['label1e1400z'].clip(-3,7),(d['label1e1400']+9).clip(-8,9)/2]
 merged=base+lemma+[np.maximum(0,1-dist('many2200','label1e1400')/6)]
 return {k:np.stack(v,axis=-1).clip(-6,8).astype('float32') for k,v in [('speech',base),('text',lemma),('both',merged)]}
def train(x,y):
 x=x.reshape(-1,x.shape[-1]).astype('float64')
 y=y.flatten().astype('float64')
 def fn(a):
  z=x@a[:-1]+a[-1]
  val=np.logaddexp(z,0).sum()-z@y+4*(a[:-1]**2).sum()
  u=expit(z)-y
  return val,np.r_[x.T@u+8*a[:-1],u.sum()]
 res=minimize(fn,np.r_[np.zeros(x.shape[1]),-5],method='L-BFGS-B',jac=True,bounds=[(0,5)]*x.shape[1]+[(None,None)])
 return res.x.tolist()
def apply(x,p):return (x@np.array(p[:-1],dtype=np.float32)+np.float32(p[-1])).astype('float32')
def metrics(split,y,g,a,k):
 t=score.recommend(y,a.astype('float64'))
 stats=[]
 for th in t.values():
  b=score.basic(y,a.astype(float)>=th);stats.append([b['hits'],b['FP']])
 z=score.ranks(y,a) if y.sum(0).min()>0 else {}
 print(k,round(z.get('mAP',0),4),round(z.get('microAP',0),4),z.get('r1'),stats)
def fit():
 y,g=truth('dev')
 d=mats('dev')
 params={}
 for k,x in design(d).items():
  oof=np.empty_like(y,dtype=np.float32)
  for j in range(5):
   test=np.arange(y.shape[1])%5==j
   pa=train(x[:,~test],y[:,~test])
   oof[:,test]=apply(x[:,test],pa)
  params[k]=train(x,y)
  print(k,np.round(params[k],3))
  metrics('dev',y,g,oof,k+'_oof')
  np.save(D/('dev.'+k+'_oof.npy'),oof)
 for k,s in d.items():
  if s.ndim==2:metrics('dev',y,g,s,k)
 (D/'calibration.json').write_text(json.dumps(params,indent=2))
def infer(split):
 d=mats(split);params=json.load(open(D/'calibration.json'))
 for k,x in design(d).items():
  s=apply(x,params[k])
  np.save(D/(split+'.'+k+'.npy'),s)
  if split in ('dev','freqdev'):metrics(split,*truth(split),s,k)
  if k!='text':
   loc=d['many2200_loc']
   np.save(D/(split+'.'+k+'.loc.npy'),loc)
if __name__=='__main__':
 if 'train' in sys.argv:fit()
 for split in sys.argv[1:]:
  if split!='train':infer(split)
