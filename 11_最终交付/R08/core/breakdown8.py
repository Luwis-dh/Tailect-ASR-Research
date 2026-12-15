"""Find which intervention can still change a missed term before spending more compute.
Gold labels enter at analysis time on previously opened development materials only."""
from replaydev8 import load_cache,openrule,source,wordlist,ROOT,rows,MASK,normalize,L,infer
from decision8 import permitted,values
from repair8 import rewrite
from vote8 import risk
from collections import Counter,defaultdict
import json,sys
def run(label):
 assert label in ['cold','proxy']
 data=load_cache('v51','before','normal',label,openrule('editB'))
 gold=source(label)[1];w=wordlist(label)
 out=defaultdict(Counter);short=Counter()
 for r,q in zip(data,gold):
  assert q['id']==r['id']
  original,current,hits=infer(r,w,'manual',-.5,-1.2)
  x=normalize(original);y=normalize(current);t=q['ref']
  base=L.distance(t,x)
  for term in w:
   if term not in t:continue
   tags=['all','len'+str(len(term)),'factory' if term in MASK else 'new']
   if term not in MASK and len(term)==2:tags+=['new2']
   def count(k):
    for label0 in tags:out[label0][k]+=1
   count('positive')
   if term in x:count('base');continue
   count('miss')
   if term in y:count('gained')
   slots=[(a,z) for a in r['parts'] for z in a['offers'] if z['word']==term]
   if not slots:count('no_slot');continue
   count('offered')
   z0=[(a,z) for a,z in slots if 'll' in z]
   if not z0:count('no_rescore');continue
   count('rescored')
   can=False;use=[];other=[]
   for a,z in z0:
    keep=permitted(z,a,w);can|=keep
    v=rewrite(a['original'],a['raw'],z)
    if v is None:continue
    changed=''.join(v if b is a else b['original'] for b in r['parts'])
    assert term in normalize(changed)
    shift=L.distance(t,normalize(changed))-base
    other.append((shift,z))
    if keep:use.append((shift,z))
   if can:count('guard')
   else:
    count('guard_refusal')
    if any(z.get('unsafe') or risk(z['old'])!=risk(term) for _,z in z0):count('sensitive')
   if any(d<0 for d,z in other):count('any_improving')
   if not use:continue
   best=min(s for s,z in use);z=max((z for d,z in use if d==best),key=lambda a:a['ll'])
   count('possible')
   if best==0:count('same_cost')
   if best>0:count('worse')
   if best>=0:continue
   count('improving')
   if z['old']=='':count('gap')
   if term in y:count('gained_possible')
   if z['ll']>=-3.0:count('ll3')
   if z['txt']>=0.:count('language')
   if z['here']>=2.3:count('voice')
   if z['g1']<=-1.3:count('weak')
   if z['scoreRank']<=5:count('rank6')
   if z['anchor']>.5:count('prox')
   if values(z,'manual')>=-.5:count('manual')
 return {k:dict(v) for k,v in out.items()}
if __name__=='__main__':
 q={k:run(k) for k in ('cold','proxy')}
 for k in q:
  for group in ('all','new','new2'):print('[BUDGET]',k,group,q[k][group])
 with open(ROOT/'logs/breakdown8.json','x') as f:json.dump(q,f,indent=1)

