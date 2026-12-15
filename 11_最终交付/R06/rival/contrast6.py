"""Contrast decisions and length-normalized risks of interpolated parents."""
from review6 import *
import numpy as np
def evaluate(part,methods):
 tab=rows(P/(part+'.gold.jsonl'))
 ref=[clean(z['ref']) for z in tab]
 pred={}
 for k,f in methods.items():
  q={z['id']:clean(z['text']) for z in rows(f)}
  pred[k]=[q[z['id']] for z in tab]
 er={k:np.array([L.distance(a,b) for a,b in zip(v,ref)]) for k,v in pred.items()}
 v,f=pred['V51'],pred['F1'];a,b=er['V51'],er['F1']
 tune=json.load(open(D.parents[1]/'runs/R03_F1/schedule.json'))
 raw={'train-'+str(z[1][0]) for z in tune if z[0]=='single' and z[3:5]==[100,0]}
 single={'train-'+str(z[1][0]) for z in tune if z[0]=='single'}
 augmented=single-raw
 subset={'all':np.ones(len(tab),dtype=bool),'exact_wave':np.array([z['id'] in raw for z in tab]),'augmented':np.array([z['id'] in augmented for z in tab]),'not_seen':np.array([z['id'] not in single for z in tab]),'agreement':np.array([x==y for x,y in zip(v,f)]),'conflict':np.array([x!=y for x,y in zip(v,f)]),'v_better':a<b,'f_better':b<a,'non_magic':np.array([z['source']!='magic' for z in tab])}
 report={}
 for zone,mask in subset.items():
  if not mask.any():continue
  met=dict(n=int(mask.sum()),chars=sum(len(t) for t,m in zip(ref,mask) if m),oracle_lower_bound=int(np.minimum(a,b)[mask].sum()))
  for k,e in er.items():
   novel=np.array([z!=x and z!=y for z,x,y in zip(pred[k],v,f)])
   met[k]=dict(errors=int(e[mask].sum()),better_than_both=int((mask&(e<a)&(e<b)).sum()),worse_than_both=int((mask&(e>a)&(e>b)).sum()),novel=int((mask&novel).sum()))
  print(zone,met['n'],met['chars'],*[met[k]['errors'] for k in er])
  report[zone]=met
 (D/(part+'.contrast.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':
 evaluate(sys.argv[1],dict(x.split('=',1) for x in sys.argv[2:]))
