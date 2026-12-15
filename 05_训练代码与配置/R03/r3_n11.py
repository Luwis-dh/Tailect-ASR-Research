"""Compare the same directions only. No audio, transcript or training output."""
import json,os,hashlib,itertools
from collections import Counter
from pathlib import Path as P
import r3_number6 as n
def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 os.umask(0o077)
 data={};binding={};plans=[]
 for num in (5,6,8):
  folder=P('runs/R03_N'+str(num))
  src=folder/'summary.json'
  d=n.read(src);plans.append(d['binding']['plan'])
  diag=folder/'diagnostics_private.json'
  t=n.read(diag)
  binding[num]=dict(source=sha(src),diag=sha(diag))
  assert set(t)==set(d['models'])
  for tag,v in t.items():
   assert n.aggregate(list(v.values()))==d['models'][tag]['all']
   if tag in data:
    assert v==data[tag] or n.aggregate(list(v.values()))==n.aggregate(list(data[tag].values()))
   else:data[tag]=v
 assert len(set(plans))==1
 result={}
 for new,baseline in [('R03_F2_1280','R03_E3_1280'),('R03_EC0_512','R03_E3_1280'),('R03_F1_4000','R03_E3_1280'),('R03_E3_1280','vcontrol'),('R03_EC0_512','vcontrol')]:
  a=data[new];b=data[baseline];assert set(a)==set(b) and len(a)==20
  ids=[i for i in a if all(z[i]['pair']['solo_both_ok_units_exact']for z in (a,b))]
  z={'n':len(ids)}
  for k,keys in dict(order=('ab','ba'),repeat=('aba','bab'),silence=('aza','bzb')).items():
   x=[(a[i]['requests'][u],b[i]['requests'][u]) for i in ids for u in keys]
   z[k]={t:dict(left=sum(l[t]for l,r in x),right=sum(r[t]for l,r in x),left_gt=sum(l[t]>r[t]for l,r in x),right_gt=sum(r[t]>l[t]for l,r in x)) for t in ['ok_exact','ok_units_exact','extra_raw','missing_raw','displaced_matches']}
  result[new+'_vs_'+baseline]=z
 dst=P('runs/R03_N11');dst.mkdir(mode=0o700)
 n.save(dst/'summary.json',dict(comparisons=result,plan=plans[0],binding=binding))
 print('[N11]',[r['n']for r in result.values()])
if __name__=='__main__':run()
