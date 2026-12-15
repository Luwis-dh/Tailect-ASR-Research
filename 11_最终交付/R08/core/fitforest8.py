"""Cross-check a decision forest by withholding complete 128-term tasks.
No R08 evaluation panels are read. Validation by task dictionary, not by human identity.
"""
from forest8 import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,log_loss
import time,sys
def compile8(n):
 folder=BASE/'training/gate8'
 x=[];flags=[];tasks=[];traces=[];sig=None
 for j in range(0,n,128):
  path=folder/('part%05d.npz'%j);r=np.load(path)
  traces.append(checksum(path))
  if j==0:sig=r['spec'].tolist()
  assert sig==r['spec'].tolist() and sig[2]==checksum(BASE/'core/repair8.py')
  x.append(r['features']);flags.append(r['flags']);tasks.append(r['ix'])
 return np.concatenate(x),np.concatenate(flags),np.concatenate(tasks),dict(sha=traces,sign=sig)
def fit8(x,f,mask,seed,y):
 z=x[mask]
 model=HistGradientBoostingClassifier(max_iter=104,learning_rate=.080,max_leaf_nodes=13,max_depth=5,
         min_samples_leaf=32,max_bins=128,l2_regularization=2.2,early_stopping=False,random_state=seed)
 # Deliberately avoid balancing true and false edits. Report precision under the actual bank prior.
 model.fit(z,y[mask]);dump=export(model)
 sample=x[::max(1,len(x)//800)]
 assert np.max(np.abs(model.decision_function(sample)-apply(dump,sample)))<1e-6
 return dump,model
def train(name,n,reader=False):
 tic=time.monotonic()
 x,f,ix,trace=compile8(n);seed=80486
 if reader:
  from contextbank8 import fresh,more
  ext=np.concatenate([fresh(j) for j in range(0,n,128)])
  trace['extra']=[checksum(more(j)) for j in range(0,n,128)]
  x=np.hstack([x,ext]);assert np.isfinite(x).all()
 words=np.unique(ix)
 fold=(ix//128)%7==1
 print('[SHAPE]',x.shape,len(words),f.astype('float64').sum(0).tolist(),fold.sum())
 spec=dict(source=trace,seed=seed,n=n,width=x.shape[1],input=checksum(BASE/'core/repair8.py'),code=checksum(Path(__file__)))
 if reader:spec['reader']=checksum(BASE/'core/reader8.py')
 result=dict(spec=spec)
 report=dict(rows=len(words),n=len(x),counts=f.sum(0).tolist(),checks={})
 for key,y in [('edit',f[:,0].astype(bool)),('term',f[:,2].astype(bool))]:
  assert y.sum()>=15 and y[fold].sum()>=1
  a,clf=fit8(x,f,~fold,seed,y)
  v=clf.predict_proba(x[fold])[:,1];ref=y[fold]
  detail=dict(n=int(len(v)),event=int(ref.sum()),ap=float(average_precision_score(ref,v)),
     loss=float(log_loss(ref,v)),points=[[th,int((v>=th).sum()),int(((v>=th)&ref).sum())] for th in [.03,.1,.2,.35,.5,.7,.8,.9]])
  report['checks'][key]=detail
  print('[FOLD]',key,detail)
  result[key],_=fit8(x,f,np.ones(len(x),bool),seed,y)
 model=BASE/'models'/(name+'.json')
 with open(model,'x') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
 log=BASE/'logs'/(name+'.quality.json')
 with open(log,'x') as f:json.dump(dict(report,model=checksum(model)),f,allow_nan=False,indent=1)
 print('[READY]',name,checksum(model),round(time.monotonic()-tic,2))
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),'--reader' in sys.argv[3:])

