"""A probe for position information versus actual within-token pitch differences.
All held-out statements are about the probe, not the speech models upstream of it.
"""
from inventory8 import *
import math,numpy as np
from scipy.linalg import cho_factor,cho_solve
DATA=HERE/'private8.npz'
SEED=803210
TAGS=('ctc','second_estimator','minus40','plus40','dual_peak')
AC=('q8','q16','q22','output','hearB','one_frame')
def observed():
 sc=json.loads((HERE/'scope.json').read_text())
 assert sc['pre']==digest(HERE/'design8.md') and sc['file']==digest(DATA)
 with np.load(DATA,allow_pickle=False) as z:return {k:z[k].astype('float64') for k in z.files}
def short(x):
 return round(float(x),6) if np.isfinite(x) else None
def corr(y,z):
 if min(np.std(y),np.std(z))<1.e-9:return None
 return short(np.corrcoef(y,z)[0,1])
def win(z):return .5+.5*np.sign(z)
def groups(a):
 return dict(n=len(a),people=len(set(a[:,1])),scripts=len(set(a[:,3])),letters=len(set(a[:,2])))
def counts(a):
 s=groups(a)
 return bool(s['n']>=40 and s['people']>=10 and s['letters']>=3)
def folds(x,k=5):
 values,sizes=np.unique(x,return_counts=True)
 rng=np.random.default_rng(SEED)
 order=np.argsort(-sizes+rng.uniform(-.01,.01,len(values)))
 a=np.zeros(k,dtype=int);g=np.zeros(len(x),int)
 for i in order:
  t=a.argmin()
  g[x==values[i]]=t
  a[t]+=sizes[i]
 return g
def partitions(a):
 ppl,lex,script=a[:,1],a[:,2],a[:,3];seen=np.zeros(len(a),int)
 P=folds(ppl);L=folds(lex);outer=[]
 for k in range(5):
  for j in range(5):
   query=(P==k)&(L==j)
   if not query.any():continue
   train=(P!=k)&(L!=j)&~np.isin(script,script[query])
   assert train.sum()>=8
   for fields in [ppl,lex,script]:assert not set(fields[train])&set(fields[query])
   outer.append((np.flatnonzero(train),np.flatnonzero(query)))
   seen+=query.astype(int)
 assert (seen==1).all()
 return outer
class Boot:
 def __init__(self,rows):
  self.m={}
  for k,key in [(1,'people'),(2,'letters')]:
   b,labels=np.unique(rows[:,k],return_inverse=True)
   if len(b)<10 or len(rows)<40:continue
   rg=np.random.default_rng(SEED+k)
   ii=rg.integers(len(b),size=(2000,len(b)))
   w=np.zeros((2000,len(b)))
   np.add.at(w,(np.arange(len(w))[:,None],ii),1.)
   self.m[key]=w[:,labels]
 def ratio(self,num,den=None,effect=0,sign=1):
  if den is None:den=np.ones_like(num)
  def f(t):return short(effect+sign*t)
  out={'estimate':f(num.sum()/den.sum())}
  for k,w in self.m.items():
   up=w@num;dn=w@den
   u=effect+sign*up[dn>1.e-10]/dn[dn>1.e-10]
   out[k]=[short(z) for z in np.quantile(u,[.025,.975])] if len(u)>1900 else None
  return out
 def r2(self,y,p,b):
  return self.ratio((y-p)**2,(y-b)**2,effect=1,sign=-1)
 def contrast(self,y,old,new,b):
  return self.ratio((y-old)**2-(y-new)**2,(y-b)**2)
def summary(a):
 assert len(a)>0
 return {'mean':short(np.mean(a)),'median':short(np.median(a)),'positive':short(win(a).mean()),'abs_median':short(np.median(np.abs(a)))}
def feature(z,ids,column,which=0):
 s=z['meas'][ids,column,which]
 p=s[...,:7];amp=s[...,7:14];stat=s[...,14:17]
 M=np.median(p,axis=2)
 glide=np.mean(p[...,4:],axis=2)-np.mean(p[...,:3],axis=2)
 dist=z['width'][ids,column]
 def d(x):return x[:,0]-x[:,1]
 raw=dict(energy=d(amp)/10.,ordinary=np.column_stack([d(amp)/10.,d(stat[:,:,1:]),d(np.log(dist))]),F0=d(p),shape=d(p-M[:,:,None]))
 tap=z['taps'][ids,column]
 a=dict(zip(AC[:4],np.split(tap,[1024,2048,3072,4096],axis=1)[0:1]+np.split(tap,[1024,2048,3072,4096],axis=1)[2:]))
 a.update(hearB=z['head'][ids,column],one_frame=z['center'][ids,column])
 assert [a[k].shape[1] for k in AC]==[1024,1024,1024,2048,384,384]
 Y=dict(pitch=d(M),glide=d(glide),energy=d(stat[...,0]),duration=d(dist)*1000.)
 return {**raw,**a},Y
def gram(x):return x@x.T
def centered(x):
 mu=x.mean(0);xc=x-mu
 return xc,mu
def solve(K,b):
 # Each row is one pair. Match the ridge coefficient to mean squared training norm.
 assert np.isfinite(K).all() and np.isfinite(b).all()
 lam=float(np.mean(np.diag(K)))
 assert lam>1.e-8
 return cho_solve(cho_factor(K+np.eye(len(K))*lam,lower=True,check_finite=False),b,check_finite=False)
def order(K,steps,nulls):
 u=np.full(nulls.shape,np.nan)
 for i,j in steps:u[j]=K[np.ix_(j,i)]@solve(K[np.ix_(i,i)],nulls[i])
 assert np.isfinite(u).all()
 return u
def projected(K,i,j):
 tr=K[np.ix_(i,i)];te=K[np.ix_(j,i)]
 mean=tr.mean(0)
 x=tr-mean[None,:]-mean[:,None]+mean.mean()
 y=te-mean[None,:]-te.mean(1)[:,None]+mean.mean()
 scale=np.mean(np.diag(x));assert scale>0.
 return x/scale,y/scale
def predict(K,G,steps,y):
 p=np.empty_like(y);ctrl=np.empty_like(y);combo=np.empty_like(y);residual=np.empty_like(y);base=np.empty_like(y)
 for i,j in steps:
  u,v=projected(K,i,j);a,b=projected(G,i,j)
  t=y[i];dc=t.mean(0)
  base[j]=dc
  p[j]=dc+v@solve(u,t-dc)
  q=solve(a,t-dc)
  ctrl[j]=dc+b@q
  combo[j]=dc+(v+b)@solve(u+a,t-dc)
  residual[j]=ctrl[j]+v@solve(u,t-dc-a@q)
 return p,base,ctrl,combo,residual
def pitchreport(y,cur,zero,c,combo,resid,boot):
 return dict(variance=boot.r2(y,cur,zero),r=corr(y,cur),mae=short(np.abs(y-cur).mean()),
     rms0=short(np.sqrt(np.mean((y-zero)**2))),positive=short(win(y*cur).mean()),
     ordinary=boot.r2(y,c,zero),combined=boot.r2(y,combo,zero),
     gain_combined=boot.contrast(y,c,combo,zero),gain_after_control=boot.contrast(y,c,resid,zero))
def analyze(z,ids,pitch=True,rich=False,which=0):
 a=z['info'][ids];out=groups(a)
 if not counts(a):return out
 steps=partitions(a);boot=Boot(a)
 out['split']={'count':len(steps),'train_min_max':[min(len(i) for i,j in steps),max(len(i) for i,j in steps)]}
 rng=np.random.default_rng(SEED)
 signs=rng.choice([-1.,1.],size=(len(a),200 if rich else 2));signs[:,0]=1
 roles=[];allp=[]
 for k,label in enumerate(('repeat','adjacent')):
  x,Y=feature(z,ids,k,which)
  details={};out[label]=details
  yr=['pitch','glide'];yy=np.column_stack([Y[v] for v in yr])
  stat=['duration','energy']+(['pitch','glide'] if pitch else [])
  for t in stat:assert np.isfinite(Y[t]).all()
  details['readings']={t:dict(**summary(Y[t]),ci=boot.ratio(Y[t])) for t in stat}
  g=gram(x['ordinary'])
  role={};allpred={}
  for key,v in x.items():
   if key in ('F0','shape') and not pitch:continue
   assert np.isfinite(v).all()
   K=gram(v)
   y=order(K,steps,signs)
   acc=win(y*signs)
   role[key]=acc[:,0]
   result=dict(order=boot.ratio(acc[:,0]))
   if rich:
    null=acc[:,1:].mean(0)
    result.update(random_mean=short(null.mean()),random95=[short(x) for x in np.quantile(null,[.025,.975])])
   if pitch and key in AC:
    pp,base,nos,combo,resid=predict(K,g,steps,yy)
    allpred[key]=pp
    for m,label0 in enumerate(yr):
     result[label0]=pitchreport(yy[:,m],pp[:,m],base[:,m],nos[:,m],combo[:,m],resid[:,m],boot)
   details[key]=result
  details['contrasts']={}
  for first,second in [('q8','output'),('q8','hearB'),('one_frame','hearB')]:
   w={'position':boot.ratio(role[first]-role[second])}
   if pitch:
    for m,label0 in enumerate(yr):
     w[label0]=boot.contrast(yy[:,m],allpred[second][:,m],allpred[first][:,m],base[:,m])
   details['contrasts'][first+'_minus_'+second]=w
  roles.append(role);allp.append(Y)
 out['position_gap']={key:boot.ratio(roles[0][key]-roles[1][key]) for key in roles[0]}
 out['measurement_gap']={key:boot.ratio(allp[0][key]-allp[1][key]) for key in stat}
 return out
def outcome(z):
 a=z['info'];pairs=(a[:,0]<3);ab=(a[:,7]==1)
 base=ab&pairs
 def ready(j,k=None):
  q=np.isfinite(z['meas'][:,:,j,:,:17])
  return q.all((1,2,3)) if k is None else q[:,k].all((1,2))
 def tag(ids):
  return {'all':groups(a[ids]),'control':groups(a[ids&ab]),'target_voiced':groups(a[ids&ready(0,0)]),'both_voiced':groups(a[ids&ready(0)])}
 flow={k:tag(a[:,0]==j) for j,k in enumerate(['action','kin','state','A1A','ANA'])}
 flow['AA']=tag(pairs)
 full=base&ready(0)
 out={'flow':flow,'source':digest(DATA),'analysis':digest(__file__),'bootstrap':2000,'arm':{}}
 tests=out['arm']
 for key,ids,voices,rich,q in [
   ('main',full,True,True,0),('irrespective_F0',base,False,False,0),
   ('same_gap',full&(a[:,5]==a[:,6]),True,False,0),
   ('different_estimator',base&ready(1),True,False,1),
   ('peak_anchor',base&ready(4),True,False,4),
   ('A1A',(a[:,0]==3)&ready(0),True,False,0),
   ('ANA',(a[:,0]==4)&ready(0),True,False,0)]:
  u=analyze(z,ids,voices,rich,q);tests[key]=u
  print('[CHECK]',key,u['n'],u['people'],u['letters'])
  if 'repeat' in u:
   for label in ('repeat','adjacent'):
    print('[ORDER]',key,label,{k:v['order']['estimate'] for k,v in u[label].items() if 'order' in v})
    if voices:print('[F0]',key,label,{k:u[label][k]['pitch']['variance']['estimate'] for k in AC})
 # A few signed location checks with identical available recordings within each comparison.
 checks={};out['tolerance']=checks
 for j,name in enumerate(TAGS[1:],1):
  ids=full&ready(j)
  note=groups(a[ids]);checks[name]=note
  for k,label in enumerate(['repeat','adjacent']):
   if not counts(a[ids]):continue
   v,y0=feature(z,ids,k,0);_,other=feature(z,ids,k,j)
   note[label]={q:{'r':corr(y0[q],other[q]),'sign':short(win(y0[q]*other[q]).mean()),'main':summary(y0[q]),'alt':summary(other[q])} for q in ['pitch','glide']}
 for key,subset in [('action',0),('kin',1),('state',2)]:
  ids=full&(a[:,0]==subset)
  res=groups(a[ids])
  if counts(a[ids]):
   x,y=feature(z,ids,0)
   res['readings']={k:summary(v) for k,v in y.items()}
  out['flow'][key]['paired_description']=res
 return out
if __name__=='__main__':
 start=time.monotonic()
 ans=outcome(observed())
 commit('position8.json',ans)
 print('[DONE]',round(time.monotonic()-start,1))

