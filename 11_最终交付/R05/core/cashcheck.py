"""Exploratory, C14/C21 selected before model outputs. Cross-reference test excludes self."""
from base import *
from safe import Safe
from runtime5 import Finder
from passage import Passage
import re
@torch.inference_mode()
def main():
 torch.set_num_threads(1)
 cash=loadrows(M/'cashinputs.jsonl')
 a=items('train')
 perm=set(map(int,open('runs/R02_audit/train.ids')))-set(map(int,open(D/'train.ids')))
 money=[dict(id='E'+str(i),audio=a[i][0]) for i in sorted(perm) if a[i][2]=='magic' and re.search('省钱|挣钱|赚钱',a[i][1]) and 1<=a[i][3]<=14]
 rows=cash+money
 waves=[read(z['audio']) for z in rows]
 finder=Finder()
 finder.register(read(loadrows(M/'queries.jsonl')[3]['audio']),'零钱')
 passages=[Passage(finder,waves[i],s,t) for i,s,t in [(13,1.91,2.70),(20,11.64,12.24),(13,2.30,3.09)]]
 results=[];rr=Safe()
 for j in range(0,len(waves),12):
  x=waves[j:j+12]
  out=finder.search(x)
  b=[p.search(x) for p in passages]
  h=rr.infer(x)[0] if j<len(cash) else []
  for m in range(len(x)):
   v=dict(id=rows[j+m]['id'],s=float(out['speech'][m,-1]),loc=out['speech_loc'][m,-1].tolist())
   for name,(val,loc) in zip(['from14','from21','tail14'],b):
    v[name]=float(val[m]);v[name+'_loc']=loc[m].tolist()
   if j+m<len(cash):
    v.update({k:h[m][k] for k in ['old_hyp','f1_hyp','hyp']})
   results.append(v)
 (D/'cashcheck.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
 print('n',len(results))
 for key,skip,th in [('s','',.1362571716308594),('from14','C14',3.670998096466065),('from21','C21',3.670998096466065),('tail14','C14',3.670998096466065)]:
  a=sorted([v for v in results if v['id']!=skip],key=lambda v:-v[key])
  print(key,'high',sum(v[key]>=th for v in a),'top',[v['id'] for v in a[:5]],[(i+1,v['id'],round(v[key],3)) for i,v in enumerate(a) if v['id'] in ['C14','C21','C22']])
 print('[DONE]')
main()
