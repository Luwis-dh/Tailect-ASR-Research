"""Local acoustic maximum, decision forest and a convex combination.
Choose using old, opened materials. Query scores are independent of other queries in the queue.
Dynamic range anchors are fixed and identical for all word lengths and all dictionaries.
"""
import json,sys
from pathlib import Path
import numpy as np
from forest8 import BASE,checksum
def score(raw,tree,mix):
 r=np.asarray(raw,dtype='float32')
 t=np.asarray(tree,dtype='float32')
 s=np.float32(mix['weight'])
 assert 0<=s<=1 and 0<mix['scale']<=2 and np.isfinite(r).all()
 return s*(r-np.float32(mix['center']))*np.float32(mix['scale'])+(np.float32(1.)-s)*t
def params(w,center=3.55,scale=.90):
 return dict(weight=float(w),center=float(center),scale=float(scale))
def emit(name,teacher,w,center=3.55,scale=.90):
 assert name.isalnum() and teacher.isalnum() and name!=teacher
 path=BASE/'models'/(teacher+'.json')
 data=json.load(open(path))
 assert 'bridge' not in data
 data['bridge']=dict(coeff=params(w,center,scale),parent=teacher,digest=checksum(path),code=checksum(__file__))
 out=BASE/'models'/(name+'.json')
 txt=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
 if out.exists():assert out.read_text()==txt
 else:
  with open(out,'x') as f:f.write(txt)
 print('[BRIDGE]',name,checksum(out),data['bridge'])
def sweep(folder,names):
 from hearddev8 import report,source,wordlist
 from trial8 import MASK
 out={};levels=np.arange(-1.5,2.1,.25).tolist()
 for p in ['cold','proxy']:
  d=BASE/'training'/folder/p
  rows=source(p)[1];w=wordlist(p)
  gold=np.array([[v in r['ref'] for v in w] for r in rows],bool)
  length=np.array([len(v) for v in w],int)
  hours=sum(np.load(f)['durations'].sum() for f in d.glob('scores*.npz'))/3600.
  ind={'all':np.ones(len(w),bool),'multi':length>=2,'new':np.array([s not in MASK for s in w])}
  for name in names:
   z=np.load(d/(name+'.npz'));assert z['qid'].tolist()==[str(r['id']) for r in rows]
   j=[z['rid'].tolist().index(s) for s in w]
   sound=z['raw'][:,j];tree=z['score'][:,j]
   for weight in (0.,.25,.5,.7,.85,1.):
    v=score(sound,tree,params(weight));v[sound==-50.]=-50.
    key=name+'_'+str(weight)
    out.setdefault(key,{})[p]={}
    for g,sel in ind.items():
     if not gold[:,sel].any():continue
     out[key][p][g]=report(gold[:,sel],v[:,sel],hours,levels)
 for k,v in out.items():
  ag=np.array([a['all']['curve'] for a in v.values()])[:,:,1:3].sum(0)
  total=sum(a['all']['positive'] for a in v.values())
  candidates=np.where((ag[:,0]>=.75*ag.sum(1))&(ag.sum(1)>0))[0]
  best=int(candidates[0]) if len(candidates) else None
  choice=(levels[best],int(ag[best,0]),int(ag[best,1]),round(ag[best,0]/total,3)) if best is not None else ()
  print('[CAL]',k,*[[a[j]['ap'] for j in ['all','multi','new']] for a in v.values()],choice)
 f=BASE/'logs'/('cal'+folder+'.json')
 with open(f,'x') as fd:json.dump(out,fd,indent=1,allow_nan=False)
if __name__=='__main__':
 if sys.argv[1]=='emit':emit(*sys.argv[2:4],*map(float,sys.argv[4:]))
 else:sweep(sys.argv[1],sys.argv[2:])

