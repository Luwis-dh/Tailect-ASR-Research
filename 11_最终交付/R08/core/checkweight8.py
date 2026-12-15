"""Stability of the multiphone weighting hypothesis across subsets of complete dictionaries.
Other partial dictionaries use inverse-sampling weights in fitting. No held labels tune a cut.
"""
from calibrate8 import *
from transfer8 import PLAN8,load,fitdata
import os,collections
def eligibility(split,n,howmany):
 seenFiles=[set() for _ in range(howmany)]
 seenTexts=[set() for _ in range(howmany)]
 seenWords=[set() for _ in range(howmany)]
 p=load(PLAN8);g,x=fitdata('hearB');del x
 allrows=[]
 for j,b in enumerate(p['banks']):
  whole=[];words=[];source=[];q=b['rows']
  for i,(k,u) in b['items']:
   words.append(g[i]['ref'] if k!='crop' else p['ordinary'][u][4])
   whole.append(k!='crop');source.append(i)
  assert all(g[i]['kind']!='phone' for i in source+q)
  f=(j//7)%howmany if j%7==1 else -1
  if f>=0:
   seenFiles[f].update(g[i]['sha'] for i in source+q)
   seenTexts[f].update(g[i]['ref'] for i in source+q)
   seenWords[f].update(words)
  allrows.append((f,whole,source,words,q))
 tables=[]
 for j,(f,whole,src,words,q) in enumerate(allrows):
  with np.load(BASE/'training'/('calib8_'+split)/('b%03d.npz'%j)) as u:
   a=u['row'];b=u['col']
   assert len(words)==u['shape'][1]
   if f>=0:assert len(a)==np.prod(u['shape'])
  tmp=[np.full(len(a),f,dtype='int8'),np.asarray(whole)[b],np.array(list(map(len,words)))[b]]
  for h in range(howmany):
   def ok(i):return g[i]['sha'] not in seenFiles[h] and g[i]['ref'] not in seenTexts[h]
   keep=(np.array([ok(i) and w not in seenWords[h] for i,w in zip(src,words)])[b]&np.array(list(map(ok,q)))[a])
   if f==h:assert not keep.any()
   tmp.append(keep)
  tables.append(np.stack(tmp,1).astype('int8'))
 return np.concatenate(tables)
def stats(m,truth,score):
 gt=truth[m];s=score[m];assert len(s)>0
 return dict(positive=int(gt.sum()),n=len(s),ap=round(float(average_precision_score(gt,s)),6) if gt.any() else None,
             points=[[th,int(((s>=th)&gt).sum()),int(((s>=th)&~gt).sum())] for th in [0.,1.,1.5,2.,2.5]])
def study(split,n):
 tic=time.monotonic();N=5
 a,y,w,bank,meta,files=readset(BASE/'training'/('calib8_'+split),n)
 z=eligibility(split,n,N)
 fold,f,length=z[:,:3].T
 assert np.array_equal(bank%7==1,fold>=0)
 weight=np.where(length==1,.12,np.where((f==1)&(length<=3),3.,1.))
 scaled=w*weight;scaled*=w.sum()/scaled.sum()
 masks={'bank':fold>=0,'whole2plus':(f==1)&(length>=2),'single':(f==1)&(length==1),'crop2':(f==0)&(length==2),'crop3plus':(f==0)&(length>2)}
 out=dict(source=meta,files=files,experiments={})
 for label,weights,kind in [('ordinary',w,'full'),('weighted',scaled,'full'),('remove',scaled,'noctc')]:
  cols=scope(meta,a.shape[1],kind);x=a[:,cols].astype('float32')
  scores=np.full(len(y),np.nan,dtype='float32')
  exp={'folds':[]}
  for k in range(N):
   train=z[:,3+k].astype(bool);valid=fold==k
   assert not (valid&train).any()
   model,_=fit(x[train],y[train],weights[train],811292,108)
   scores[valid]=model.decision_function(x[valid])
   results={n0:stats(valid&m,y,scores) for n0,m in masks.items()}
   exp['folds'].append(dict(n=int(train.sum()),positives=int(y[train].sum()),by=results))
   print('[FOLD]',label,k,[(q,v['ap']) for q,v in results.items()],round(time.monotonic()-tic,1))
  assert np.array_equal(np.isfinite(scores),fold>=0)
  exp['total']={n0:stats((fold>=0)&m,y,scores) for n0,m in masks.items()}
  print('[ALL]',label,[(q,v['ap']) for q,v in exp['total'].items()])
  out['experiments'][label]=exp
 with open(BASE/'logs'/('reweight8.'+split+'.json'),'x') as f:json.dump(out,f,indent=1,allow_nan=False)
if __name__=='__main__':study(sys.argv[1],int(sys.argv[2]))

