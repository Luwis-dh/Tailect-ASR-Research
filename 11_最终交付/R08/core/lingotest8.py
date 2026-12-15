"""Old development panels only. Explicitly report order inconsistency and post-selection.
We never interpret comparison of two texts as independent auditory evidence.
"""
from replaydev8 import load_cache,openrule,source,wordlist,ROOT,sha_file,normalize,L,assignment
from comdev8 import select
from decision8 import permitted,values
from repair8 import rewrite
from choice8 import clamp
from collections import Counter
import json,sys,numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
def attach(label,rows):
 r=np.load(ROOT/'training'/('lingo8.'+label+'.npz'))
 assert r['code'].item()==sha_file(ROOT/'core/judgecontext8.py')
 at=0
 for i,u in enumerate(rows):
  assert at==r['offsets'][i]
  for a in u['parts']:
   for z in a['offers']:
    claimed,*signals=r['values'][at].tolist();at+=1
    if claimed:z['lm8']=signals
 assert r['offsets'][-1]==len(r['values'])==at
def grade(z,key):
 f=values(z,'manual')
 if key=='manual':return f
 if 'lm8' not in z:return min(f,-2.)
 a,b,p,u,v,low,cost,n,init=z['lm8']
 r=clamp((a+b)/2,-5.,5.)
 margin=clamp(min(a,b),-4.,4.)
 loss=clamp(p,-8.,8.)
 flank=clamp(v,-5.,5.)
 if key=='lm':return f+.18*loss
 if key=='vote':return f+.28*r
 if key=='strict':return f+.32*margin
 if key=='conserve':return f+.20*clamp(min(a,b),-3.,4.)+.11*loss
 if key=='neutral':return f+.12*loss+.11*flank
 if key=='both':return f+.20*r+.13*loss+.08*flank
 if key=='veto':return f if a>-.5 and b>-.5 else min(f,-3.)
 if key=='tie':return f+.3*clamp(min(a,b),-2.,2.)-.05*max(0.,min(5.,-p))
 if key=='link':
  if z['anchor']<.5 or z['ll']<-5. or z['txt']<0:return f
  return max(f,.55*z['ll']+.16*loss+.36*r+.16*flank+.22*z['prox']+.1*clamp(z['txt'],-5.,6.)-.80)
 raise ValueError(key)
def stats(pool):
 if not pool:return {}
 y=np.array([v[0] for v in pool],bool)
 keys=['AB','BA','mean','worst','lm','body','suffix','asr','txt','manual','forest','bert','masked','anchor','support']
 x=np.array([v[1:] for v in pool],float)
 assert x.shape==(len(y),len(keys))
 a=x[:,0]>0;b=x[:,1]>0
 result=dict(total=len(y),proper=int(y.sum()),ab=int(a.sum()),ba=int(b.sum()),both=int((a&b).sum()),
  opposite=int((a^b).sum()),both_proper=int((a&b&y).sum()),opposite_proper=int(((a^b)&y).sum()))
 if y.min()==y.max():return result
 result['ap']={k:round(float(average_precision_score(y,z)),5) for k,z in zip(keys,x.T)}
 result['auc']={k:round(float(roc_auc_score(y,z)),5) for k,z in zip(keys,x.T)}
 return result
def probe(label):
 data=load_cache('v51','before','normal',label,openrule('editB'));attach(label,data)
 read=np.load(ROOT/'training'/('read8.'+label+'.npz'))
 if label!='meaning':w=wordlist(label);ref=source(label)[1]
 else:
  w=sorted({v['word'] for v in json.load(open(ROOT/'models/factory8.json'))+assignment(label)['entries']})
  ref=None
 summary=Counter();evidence=[];known=[];at=0
 for i,r in enumerate(data):
  assert at==read['offsets'][i]
  if ref:assert ref[i]['id']==r['id']
  for part in r['parts']:
   for z in part['offers']:
    if 'll' not in z:continue
    summary['scored']+=1;f=read['data'][at];at+=1
    z['permitted']=permitted(z,part,w)
    if not 'lm8' in z:continue
    summary['with_context']+=1
    if (z['word'],z['old']) in [('柚子','油'),('水果','暑假'),('盖子','盖'),('做饭','烧饭'),('不认识','不知道')]:
     arr=[z['old'],z['word']]+[round(v,3) for v in [z['ll'],z['txt'],z['here'],values(z,'manual'),*z['lm8'][:5]]]
     known.append(arr);print('[DIAGNOSTIC]',label,*arr)
    if not z['permitted']:continue
    summary['eligible']+=1
    if ref is None:continue
    t=ref[i]['ref']
    base=normalize(''.join(q['original'] for q in r['parts']))
    y=rewrite(part['original'],part['raw'],z)
    hyp=normalize(''.join(q['original'] if q is not part else y for q in r['parts']))
    good=z['word'] in t and z['word'] not in base and z['word'] in hyp and L.distance(hyp,t)<L.distance(base,t)
    a,b,p,u,v=z['lm8'][:5]
    evidence.append([good,a,b,(a+b)*.5,min(a,b),p,u,v,z['ll'],z['txt'],values(z,'manual'),z['rule'],f[0],f[2],z['anchor'],z['here']])
 assert at==read['offsets'][-1]
 out=dict(eligible=stats(evidence),anchored=stats([r for r in evidence if r[-2]>=.51]),observed=known,candidates=summary)
 if ref is None:return out
 print('[EVIDENCE]',label,out['eligible'])
 metrics={}
 for style in ['manual','lm','vote','strict','conserve','neutral','both','veto','tie','link']:
  for r in data:
   for part in r['parts']:
    for z in part['offers']:
     if 'll' in z:z['decision']=grade(z,style)
  for t in [-.75,-.5,-.25,0.,.25,.5,.75]:
   m=select(data,w,ref,style,t)
   metrics[style+str(t)]=m
   if t==-.5:print('[SINGLE]',label,style,[m.get(a,0) for a in ['good','types','gain','fp','lost','delta','worse']])
 out['metrics']=metrics
 return out
if __name__=='__main__':
 d={k:probe(k) for k in ['meaning','cold','proxy']}
 with open(ROOT/'logs/lingo8.json','x') as f:json.dump(d,f,ensure_ascii=False,allow_nan=False,indent=1)

