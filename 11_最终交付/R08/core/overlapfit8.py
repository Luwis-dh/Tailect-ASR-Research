"""Audit a sound-only calibrator on complete held dictionaries, excluding recording and label reuse
in the second-stage fitting samples. All these cases are training for the upstream acoustic network.
No identities, strings or class-specific transforms are saved.
"""
from calibrate8 import *
from pathlib import Path
import os
def ids(split,n,spec):
 from transfer8 import PLAN8,load,fitdata
 p=load(PLAN8)
 assert len(p['banks'])==n
 g,x=fitdata('hearB');del x
 count=[set() for _ in range(7)]
 def key(i):
  r=g[i];assert r['kind']!='phone'
  return r['sha'],r['ref'],r['group']
 def support(b):
  for i,(k,u) in b['items']:
   w=key(i)[1] if k!='crop' else p['ordinary'][u][4]
   yield i,k,w
 bl=[]
 for j,b in enumerate(p['banks']):
  raw=BASE/'training'/('calib8_'+split)/('b%03d.npz'%j)
  with np.load(raw) as z:
   a=z['row'].astype('int32');c=z['col'].astype('int32')
  src=list(support(b))
  wt=set(v for i,s,v in src);sq=b['rows']
  assert len(wt)==len(src)
  bl.append((src,sq,a,c,b['loc']))
  if j%7!=1:continue
  for i in sq+[v[0] for v in src]:
   h,t,k=key(i);count[0].add(h);count[1].add(t)
   if k is not None:count[2].add(k)
  count[3].update(wt)
 shas,texts,groups,terms=count[:4]
 def ok(i):return key(i)[0] not in shas and key(i)[1] not in texts
 maps=[]
 for j,(src,sq,a,c,loc) in enumerate(bl):
  pos=np.asarray([x[0] if x else -1 for x in loc])[a]==c
  whole=np.array([k!='crop' for i,k,w in src])[c]
  unit=np.asarray([len(w) for i,k,w in src])[c]
  no_query=np.array([ok(i) for i in sq])[a]
  no_ref=np.array([ok(i) for i,k,w in src])[c]
  no_class=np.array([w not in terms for i,k,w in src])[c]
  maps.append(np.stack([pos,whole,unit,no_query,no_ref,no_class],1))
 return np.concatenate(maps),dict(files=len(shas),scripts=len(texts),terms=len(terms),groups=len(groups))
def test(split,n):
 tic=time.monotonic()
 a,y,w,bank,meta,files=readset(BASE/'training'/('calib8_'+split),n)
 z,details=ids(split,n,meta)
 pos,whole,length,q,r,c=z.T
 pos=pos.astype(bool);whole=whole.astype(bool)
 assert (y[pos]).all()
 valid=bank%7==1
 cuts={'all':~valid,'word':(~valid)&(c==1),'no_reuse':(~valid)&(q==1)&(r==1)&(c==1)}
 assert not ((q+r+c)[valid]>0).any()
 report={'source':meta,'documents':files,'held':details,'fit':{}}
 print('[CORPUS]',details)
 for style,subset in cuts.items():
  for channel in ['full','noctc'] if style!='word' else ['full']:
   cols=scope(meta,a.shape[1],channel)
   key=style+'.'+channel
   x=a[:,cols].astype('float32')
   model,_=fit(x[subset],y[subset],w[subset],811292,108)
   pred=np.zeros(len(a));pred[valid]=model.decision_function(x[valid])
   sets={'all':valid,'short_form':whole&valid,'multi_short_form':whole&valid&(length>=2),
         'single':whole&valid&(length==1),'crop':~whole&valid,'crop2':~whole&valid&(length==2),
         'crop3plus':~whole&valid&(length>=3)}
   info=dict(n=int(subset.sum()),events=int(y[subset].sum()),intended=int(pos[subset].sum()),by={})
   for name,m in sets.items():
    if not m.any() or not y[m].any():continue
    result=metrics(pred[m],y[m])
    result.update(intended=int(pos[m].sum()),accepted_at0=int((pos[m]&(pred[m]>=0.)).sum()))
    info['by'][name]=result
   print('[FOLD]',key,info['n'],info['events'],info['intended'],
    [(name,v['events'],v['ap']) for name,v in info['by'].items()],round(time.monotonic()-tic,2))
   report['fit'][key]=info
   del x
 with open(BASE/'logs'/('isolation8.'+split+'.json'),'x') as f:json.dump(report,f,indent=1,allow_nan=False)
if __name__=='__main__':test(sys.argv[1],int(sys.argv[2]))

