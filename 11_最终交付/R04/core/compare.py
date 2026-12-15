from dev import *
from vote import *
def rows(g):
 return [json.load(open(p)) for p in sorted((D/(g+'.results')).glob('*.json'))]
def inspect():
 v=items('validation')
 r=rows('dev')
 words=dictionary()
 for scope in ['other','word']:
  q=[]
  for z in r:
   i=int(z['id'].split('-')[1]);t=v[i][1]
   if ('yubao' in v[i][2])!=(scope=='word'):continue
   s=z['segments'][0]
   a,b,c,e,h=[norm(s[k]) for k in ('old_hyp','f1_hyp','ctc','experiment','hyp')]
   q.append([t,a,b,c,e,h,i,s])
  print(scope,len(q),[(sum(L.distance(w[0],w[j]) for w in q),sum(w[0]==w[j] for w in q)) for j in range(1,6)])
  if scope=='other':
   for th in (.45,.75,.9,.97,.99):
    found=[(i,w,w in t,w in a,w in b,w in c) for t,a,b,c,e,h,i,s in q for w,(p,_) in s.get('hits',{}).items() if p>=th]
    print(th,'spot',len(found),sum(r[2] for r in found),'additional',[(len(x),sum(z[2] for z in x)) for x in [[z for z in found if not z[3]],[z for z in found if not z[3] and (z[4] or z[5])],[z for z in found if not z[3] and z[4]]]])
   for rule in range(6):
    res=[]
    for t,a,b,c,e,h,i,s in q:
     if rule==0:u=e
     else:
      phrases={w for w,(p,_) in s.get('hits',{}).items() if p>=[0,.45,.75,.90,.97,.99][rule] and w in b and w not in a}
      u=votes(a,b,b,phrases)[0] if phrases else a
     if u!=a:res.append((i,L.distance(a,t)-L.distance(u,t)))
    print(rule,len(res),sum(x[1]>0 for x in res),sum(x[1]<0 for x in res),sum(x[1] for x in res),res[:12])
  else:print([(t,a,h) for t,a,b,c,e,h,i,s in q if a!=h])
 for group in ('trim','noise','rate','embed','silence','noiseonly'):
  q=[r for r in rows('stress') if r['id'].startswith(group+'-')]
  print(group,len(q),[(z['id'].split('-')[-1],z['text'][:12],[(n['target'],n.get('score')) for s in z['segments'] for n in s['notes']]) for z in q])
if __name__=='__main__':inspect()
