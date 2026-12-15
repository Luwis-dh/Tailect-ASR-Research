"""Same protected decision logic and same cached single-recording signals. Open development panels only."""
from replaydev8 import check,load_cache,openrule,source,wordlist,ROOT,sha_file,normalize,L
from combine8 import mark,assign,infer
from decision8 import permitted
from lesson8 import rename
from collections import Counter
import sys,numpy as np,json,time,argparse
def load(label,gate,folder,name):
 assert label in ('cold','proxy')
 data=load_cache('v51','before','normal',label,gate)
 truth=source(label)[1];w=wordlist(label)
 obs=np.load(ROOT/'training'/folder/label/(name+'.npz'))
 assert [str(t['id']) for t in data]==obs['qid'].tolist()
 rid=obs['rid'].tolist();ind=[rid.index(t) for t in w]
 assert len(rid)==len(w)
 v=obs['score'][:,ind];ts=obs['t'][:,ind]
 multi=0
 for i,r in enumerate(data):
  if len(r['parts'])!=1:
   multi+=1;continue
  part=r['parts'][0]
  mark(part,w,v[i],ts[i]*13.)
  # Only used within check() below. The old fixed alert trigger is shifted to 0.
  for z in part['alerts']:z['value']+=4.1
 print('[ROWS]',label,len(data),'multi',multi)
 return data,w,truth,multi
def select(data,w,ref,style,thr):
 c=Counter();history=Counter()
 for r,q in zip(data,ref,strict=True):
  assert q['id']==r['id']
  cur=False;seg=[];base=[]
  for a in r['parts']:
   o=a['original'];picks=sorted([(z['decision'],z) for z in a['offers'] if 'decision' in z and z['decision']>=thr and z['permitted']],key=lambda t:-t[0])
   if picks or a.get('replay'):
    y=__import__('decision8').decide(a,w,a['seconds'],a['a'],'chosen',thr,4.1,5.,True)[0]
   else:y=o
   seg.append(y);base.append(o)
  y=normalize(''.join(seg));x=normalize(''.join(base));t=q['ref']
  if x==y:continue
  c['change']+=1;d=L.distance(y,t)-L.distance(x,t)
  c['delta']+=d;c['improve']+=d<0;c['worse']+=d>0
  good=False;bad=False
  for word in w:
   if word in y and word not in x:
    if word in t:c['gain']+=1;good=True;history[word]+=1
    else:c['fp']+=1;bad=True
   if word in x and word not in y and word in t:c['lost']+=1
  c['good']+=good;c['bad']+=bad
 c['types']=len(history)
 return dict(c)
def run(key,gate,folder,name):
 tic=time.monotonic();f=openrule(gate);result={}
 styles=['manual','learned','mixed','linear','coherent','confirm','acoustic','guard']
 if f['spec'].get('reader'):styles+=['sentence']
 for label in ['cold','proxy']:
  data,w,ref,multi=load(label,f,folder,name)
  record={}
  for r in data:
   for a in r['parts']:
    for z in a['offers']:
     if 'll' in z:z['permitted']=permitted(z,a,w)
  for style in styles:
   for r in data:
    for a in r['parts']:assign(a,style)
   for t in [-.75,-.50,-.25,0.,.25,.50,.75]:
    m=select(data,w,ref,style,t)
    if style in ['manual','confirm'] and t==0.:
     c,_=check(data,ref,w,'chosen',t)
     assert all(m.get(u,0)==c.get(v,0) for u,v in [('change','modified'),('delta','jump'),('gain','gain'),('lost','loss'),('fp','fpAdded')])
     print('[SANITY]',label,style,c['hit'],c['true'],c['fp'],c['useful'],c['suggestions'])
    record[style+str(t)]=m
  result[label]=record
 def objective(key):
  u=Counter(result['cold'][key]);u.update(result['proxy'][key])
  # Give one credit per helped recording, not per overlapping substring. Reward broad coverage.
  # Use as a development diagnostic, not a test statistic.
  return round(u['good']-2*u['bad']-4*u['lost']+.4*u['types']-.25*u['delta']-.5*u['worse'],5)
 obj={k:objective(k) for k in result['cold']}
 def row(label,k):
  m=result[label][k];return [m.get(t,0) for t in ['good','types','gain','fp','lost','delta','worse']]
 for k in sorted(obj,key=lambda k:-obj[k])[:10]:print('[TOP]',k,obj[k],row('cold',k),row('proxy',k))
 with open(ROOT/'logs'/(key+'.json'),'x') as f:json.dump(dict(metrics=result,objective=obj,gate=gate,source=folder,channel=name,code=sha_file(__file__)),f,indent=1)
 print('[END]',round(time.monotonic()-tic,2))
if __name__=='__main__':run(*sys.argv[1:])

