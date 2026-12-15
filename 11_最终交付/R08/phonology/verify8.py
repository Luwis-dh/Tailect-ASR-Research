"""Offline numerical checks with public aggregate JSON and pseudorandom arrays only.
Run in this directory with Python >=3.11, NumPy and SciPy. No torch, media or network.
"""
from inventory8 import HERE,digest,json
from cv8 import np,SEED,partitions,order,predict,gram,win,Boot
import ast,math
def check_finite(x):
 if isinstance(x,dict):
  for v in x.values():check_finite(v)
 if isinstance(x,list):
  for v in x:check_finite(v)
 if isinstance(x,float):assert math.isfinite(x)
def read(name):
 x=json.loads((HERE/name).read_text(encoding='utf8'))
 check_finite(x)
 return x
def numerics():
 g=np.random.default_rng(SEED)
 n=240
 rows=g.integers([0,0,0,0],[3,24,18,115],size=(n,4))
 cv=partitions(rows);seen=np.zeros(n)
 for a,b in cv:
  for i in [1,2,3]:assert not set(rows[a,i]).intersection(rows[b,i])
  seen[b]+=1
 assert np.all(seen==1)
 x=g.normal(size=(n,19))
 x[:,0]=2.5+.10*x[:,0]
 z=g.normal(size=(n,5))
 y=np.stack([x[:,5]-2*x[:,6],x[:,1]+z[:,4]],1)
 permutations=np.column_stack([np.ones(n),g.choice([-1.,1.],size=(n,199))])
 u=order(gram(x),cv,permutations)
 p,mean,ctrl,allx,residual=predict(gram(x),gram(z),cv,y)
 def fit(x,t):
  reg=(x**2).sum(1).mean()
  return np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@t)
 def norm(x,i):
  v=x-x[i].mean(0)
  return v/np.sqrt((v[i]**2).sum(1).mean())
 def compare(v,w):np.testing.assert_allclose(v,w,atol=1.e-9,rtol=1.e-9)
 for i,j in cv:
  compare(u[j],x[j]@fit(x[i],permutations[i]))
  X=norm(x,i);Z=norm(z,i);C=np.column_stack([X,Z])
  d=y[i].mean(0);t=y[i]-d
  compare(mean[j],np.tile(d,(len(j),1)))
  compare(p[j],d+X[j]@fit(X[i],t))
  compare(ctrl[j],d+Z[j]@fit(Z[i],t))
  compare(allx[j],d+C[j]@fit(C[i],t))
  compare(residual[j],ctrl[j]+X[j]@fit(X[i],t-Z[i]@fit(Z[i],t)))
 assert np.min(u[:,0])>0
 null=win(u[:,1:]*permutations[:,1:]).mean()
 assert abs(null-.5)<.02
 check=Boot(rows).contrast(y[:,0],p[:,0],p[:,0],mean[:,0])
 assert check['estimate']==0 and check['people']==check['letters']==[0,0]
 print('[NUMERIC]',len(cv),n,'null',round(float(null),4),'direct ridge and grouped holdouts OK')
def public():
 assert __debug__, 'Use standard Python without -O'
 for p in HERE.glob('*.py'):ast.parse(p.read_bytes())
 inv,sc,A,S,T,U=map(read,['inventory.json','scope.json','position8.json','shifts8.json','rotate8.json','contrast8.json'])
 def sha(f):return digest(HERE/f)
 assert inv['script']==sc['script']['inventory8.py']==sha('inventory8.py')
 assert sc['script']['pairs8.py']==sha('pairs8.py')
 assert sc['pre']==sha('design8.md') and sc['file']==A['source']==S['records']
 assert A['analysis']==sha('cv8.py') and S['source']==sha('shifts8.py')
 assert S['version']==T['pre']==sha('counter8.md') and T['script']==sha('rotate8.py')
 assert T['used']==sha('shifts8.json') and U['prior']==sha('rotate8.json')
 assert U['pre']==sha('contrast8.md') and U['script']==sha('contrast8.py')
 assert sc['head']==T['source'] and inv['train']==sc['primary'] and inv['count']==40670
 flow=A['flow']['AA']
 for key,k in [('aligned','all'),('matched','control'),('voiced','target_voiced'),('both','both_voiced')]:
  assert sum(sc['cuts'][str(i)][key] for i in range(3))==flow[k]['n']
 M=A['arm']['main'];D=S['cases']['current']
 assert M['n']==D['n']==flow['both_voiced']['n']==458
 for field in ['repeat','adjacent']:
  for k,v in D[field].items():
   assert M[field][k]['order']==v['order']
   for oth in ['pitch','glide']:assert M[field][k][oth]['variance']==v[oth]
 assert T['cases']==S['matches']==U['centers']['pairs']==211
 assert T['summary']['wins']==U['centers']['measures']['full_order']['wins']==351
 assert U['control_max']<.0002
 for eps in ['0.0','0.5']:
  for label in ['same','opposite']:
   prev=T['subsets']['pitch_'+label+eps]
   counts=[U['stability'][eps+'_'+j+'_'+label] for j in ['original','alternate','time','peak']]
   assert counts[0]['n']==prev['two_ways'] and counts[0]['measures']['full']['wins']==prev['wins']
   assert all(t['n']==2*t['pairs'] for t in counts)
   assert all(a['pairs']>=b['pairs'] for a,b in zip(counts,counts[1:]))
 for v in U['comparison'].values():
  m={k:y['estimate'] for k,y in v['measures'].items()}
  assert abs(m['correct_order']-m['other_order']-m['order_excess'])<2.e-6
  assert abs(m['correct_local']-m['other_local']-m['local_excess'])<2.e-6
 print('[PUBLIC]',M['n'],T['cases'],U['comparison']['all']['n'],'digest links and denominators OK')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Disable -O')
 public();numerics()

