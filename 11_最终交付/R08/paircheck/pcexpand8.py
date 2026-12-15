"""Freeze old-vocabulary equal-sized growth challenges. No ranks, new evaluation files or phone sources."""
from pccover8 import *
def selection():
 g,tr,conv,q,w,src,d,cand=inventory()
 p=pos()
 def pair(a,k,group,v,u):
  r,t,l,h,b,scores,vs,vs2=v
  s,i,m,n,c,checks,us,us2=u
  if clash(g[r]['ref'],g[s]['ref']) or b in g[s]['ref'] or c in g[r]['ref']:return
  if max(h-l,n-m)>16 or min(h-l,n-m)<3:return
  va=p[r][t+len(a)-1]-p[r][t];ua=p[s][i+len(a)-1]-p[s][i]
  teacher=src[a]['group']==group
  err=abs((h-l)-(n-m))
  gap=abs(va-ua)
  diff=abs((h-l+n-m)/2-d[w.index(a)]*13)
  priority=(not teacher,err,gap,round(diff,3),horder(a,k,r,s))
  item=dict(a=w.index(a),b=b,c=c,k=k,match=teacher,eq=err==0,eqgap=gap==0,
    info=[[r,t,l,h],[s,i,m,n]],near=[vs,vs2],far=[us,us2])
  return priority,item
 campaigns=defaultdict(list)
 for (a,k),vals in cand.items():
  for group,e in vals.items():
   near=[v for v in e if v[5][0]]
   far=[v for v in e if v[5][1]]
   for v,u in itertools.product(near,far):
    opt=pair(a,k,group,v,u)
    if opt:campaigns[a].append(opt)
 result=[];used=set(w);no=set()
 for a in sorted(campaigns,key=lambda s:(len(campaigns[s]),horder(s))):
  for score,item in sorted(campaigns[a],key=lambda a:a[0]):
   if item['b'] in used or item['c'] in used or any(g[j]['ref'] in no for j,*_ in item['info']):continue
   used.update((item['b'],item['c']))
   no.update(g[j]['ref'] for j,*_ in item['info'])
   result.append(item);break
 assert len(result)<=32
 result.sort(key=lambda x:horder('fold',x['a']))
 for j,x in enumerate(result):x['fold']=j%2
 def legal(row,i):
  # Same validation person is identified by the shared 16-hex convention.
  v=q[i];a=w[row['a']]
  if a not in v['ref'] or src[a]['group']==v['group'] or clash(src[a]['ref'],v['ref']):return False
  if row['b'] in v['ref'] or row['c'] in v['ref']:return False
  return all(v['group']!=conv[g[k]['group']] and not clash(v['ref'],g[k]['ref']) for k,*_ in row['info'])
 for x in result:
  labels=[z for z in result if z['fold']==x['fold']]
  srcs={(t['group'],t['ref']) for t in src.values()}
  srcs.update((conv[g[k]['group']],g[k]['ref']) for t in labels for k,*_ in t['info'])
  x['all']=[i for i,a in enumerate(q) if w[x['a']] in a['ref']]
  x['valid']=[i for i in x['all'] if legal(x,i)]
  x['unseen']=[i for i in x['valid'] if q[i]['group'] not in conv.values()]
  x['bank']=[i for i in x['valid'] if not any(gr==q[i]['group'] or clash(q[i]['ref'],t) for gr,t in srcs)]
  x['nohold']=[i for i in x['valid'] if q[i]['group'] in conv.values()]
  assert all(x['near'][j]>x['far'][j] for j in [0,1])
 print('[BANK]',len(campaigns),len(result),len(used),len(no))
 report=dict(n=len(result),same=sum(x['match'] for x in result),equal=sum(x['eq'] for x in result),both=sum(x['eq'] and x['eqgap'] for x in result),
  folds=dict(Counter(str(x['fold']) for x in result)),teachers=len({src[w[x['a']]]['group'] for x in result}),
  lures=len({conv[g[x['info'][0][0]]['group']] for x in result}),lengths=dict(Counter(str(len(w[x['a']])) for x in result)),
  verynear=sum(min(x['near'])>=.70 for x in result),design=digest(D/'newword8.md'),code=digest(Path(__file__)))
 for k in ('all','valid','unseen','bank','nohold'):
  rows=[i for x in result for i in x[k]]
  report[k]=dict(words=sum(bool(x[k]) for x in result),entries=len(rows),unique=len(set(rows)),groups=len({q[j]['group'] for j in rows}))
  print('[EXPAND]',k,report[k])
 print('[COVER]',report['same'],report['equal'],report['both'],report['lengths'])
 commit('private_extension.json',result)
 report['plan']=digest(D/'private_extension.json')
 commit('extension8.json',report)
if __name__=='__main__':selection()

