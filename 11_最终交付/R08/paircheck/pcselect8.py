"""Select only by allowed training metadata, independent character summaries and durations."""
from pcscope8 import *
from functools import lru_cache
from itertools import combinations,product
def segtool():
 checked('panel/wideseg8.py');checked('panel/widelex8.bin')
 from wideseg8 import boundaries,segmenter
 segment=segmenter()
 return lambda v,w:boundaries(v,w,segment)=='one'
def clash(a,b):
 return (a==b or min(len(a),len(b))>=6 and (a in b or b in a)
    or Leven.normalized_similarity(a,b)>=.8)
def bounds(p,i,n):
 l=max(p[i]-3,math.ceil((p[i-1]+p[i])*.5))
 r=min(p[i+n-1]+4,math.ceil((p[i+n-1]+p[i+n])*.5))
 assert l<=p[i] and r>p[i+n-1]
 return l,r
def lock():
 for k,v in json.loads((D/'prototype8.json').read_text())['private'].items():assert digest(D/k)==v
 assert not torch.cuda.is_available()
class Match:
 def __init__(self,n):
  self.n=n;self.g,self.p,self.d=slots(n);self.get,self.cs,self.rel=sim();self.lex=lexicon()
  self.py=jsondata('models/outline8.json');self.isword=segtool()
  self.raw=[g['ref'] for g in self.g];self.grp=[g['group'] for g in self.g];self.length=[]
  self.cc=Counter()
  for s in self.raw:self.cc.update(set(s[j:j+n] for j in range(len(s)-n+1)))
  self.buckets=Counter()
 @lru_cache(maxsize=200000)
 def span(self,a):
  j,i,_=a
  l,r=bounds(self.p[j],i,self.n)
  return r-l
 @lru_cache(maxsize=500000)
 def hard(self,j,t):
  return clash(self.raw[j],self.raw[t])
 def allok(self,existing,ws,u,w):
  j=u[0]
  return all(t not in self.raw[j] for t in ws) and all(w not in self.raw[v[0]] and not self.hard(j,v[0]) for v in existing)
 def parallels(self,a,b):
  j,u,_=a;t,v,_=b
  return (self.raw[j][u-1]!=self.raw[t][v-1] and self.raw[j][u+self.n]!=self.raw[t][v+self.n]
     and not self.hard(j,t))
 def joint(self,a,b):
  # Pair width close within each source speaker. Anchor distance is in 13 Hz frames.
  return abs(a[2]-b[2])<=2 and abs(self.span(a)-self.span(b))<=2
 def error(self,a,b):
  return int(abs(a[2]-b[2])+2*abs(self.span(a)-self.span(b)))
 def sibling(self,ws,old,w,g):
  vals=self.d[w].get(g,[])
  return [v for v in vals if self.allok(old,ws,v,w)]
 def ab(self,a,b,excluded):
  common=sorted(set(self.d[a])&set(self.d[b]))
  if len(common)<2:return []
  out={}
  for g in common:
   A=[o for o in self.d[a][g] if self.raw[o[0]] not in excluded and b not in self.raw[o[0]]]
   B=[o for o in self.d[b][g] if self.raw[o[0]] not in excluded and a not in self.raw[o[0]]]
   q=[(self.error(x,y),x,y) for x in A for y in B if self.joint(x,y) and not self.hard(x[0],y[0])]
   if q:out[g]=sorted(q)[:6]
  if len(out)<2:return []
  pairs=sorted(combinations(out,2),key=lambda s:(out[s[0]][0][0]+out[s[1]][0][0],horder(a,b,*s)))
  matches=[]
  for g,r in pairs[:60]:
   for (cost1,x,y),(cost2,u,v) in product(out[g],out[r]):
    if not self.parallels(x,u) or not self.parallels(y,v):continue
    if self.hard(x[0],v[0]) or self.hard(u[0],y[0]):continue
    alt=(x,y,u,v)
    err=6*(cost1+cost2)+self.error(x,u)+self.error(y,v)
    matches.append((err,horder(a,b,*alt),alt))
   if len(matches)>=35:break
  return sorted(matches)
 def abc(self,a,b,c,ab,excluded):
  best=None
  for cost,_,alt in ab[:12]:
   x,y,u,v=alt;ws=(a,b);near=[]
   for i,j in [(x,y),(u,v)]:
    z=self.sibling(ws,alt,c,self.grp[i[0]])
    z=[t for t in z if self.raw[t[0]] not in excluded and self.joint(t,i) and self.joint(t,j)]
    near.append(z)
   if not all(near):continue
   for q,w in product(*near):
    if not self.parallels(q,w):continue
    val=cost+6*(self.error(x,q)+self.error(u,w))+3*(self.error(y,q)+self.error(v,w))+self.error(q,w)
    rate=abs(math.log(.5+self.cc[b])-math.log(.5+self.cc[c]))
    val+=round(3*rate)+4*(bool(self.lex(b))!=bool(self.lex(c)))
    record=(val,horder(a,b,c,*alt,q,w),(x,y,q,u,v,w))
    if not best or record<best:best=record
  return best
 def record(self,kind,k,ws,occ):
  n=self.n;g=self.g;raw=self.raw
  assert len(set(raw[j] for j,i,_ in occ))==len(occ)==len({g[j]['sha'] for j,i,_ in occ})
  assert not any(self.hard(j,t) for (j,_,_),(t,_,_) in combinations(occ,2))
  assert all(self.parallels(x,y) for x,y in zip(occ,occ[len(ws):]))
  labels=[];locs=[];grps=[]
  for h,(j,i,_) in enumerate(occ):
   w=ws[h%len(ws)];assert raw[j][i:i+n]==w
   assert [t for t in ws if t in raw[j]]==[w]
   grps.append(g[j]['group'])
   labels.append(self.isword(form(g[j]['text']),w))
   l,r=bounds(self.p[j],i,n);locs.append([j,i,l,r])
  assert len(set(grps[:len(ws)]))==len(set(grps[len(ws):]))==1 and len(set(grps))==2
  assert all(self.joint(u,v) for row in (occ[:len(ws)],occ[len(ws):]) for u,v in combinations(row,2))
  pair=[[self.get(ws[0][k],w[k],m) for m in (0,1)] for w in ws[1:]]
  assert pair[0][0]>=.55 and pair[0][1]>=.5
  if len(ws)==3:assert max(pair[1])<=.2
  return dict(kind=kind,k=k,words=ws,pos=locs,seg=labels,samePY=self.py.get(ws[0][k])==self.py.get(ws[1][k]),
    sim=pair,counts=[self.cc[w] for w in ws],freq=[self.lex(w) for w in ws])
 def make(self,k,omitted,target):
  t0=time.monotonic();n=self.n;get=self.get;lex=self.lex
  edge=defaultdict(list);full=[];near=0;allowed={};catalog=set(self.cs)
  for stem,raw in each(self.d,k):
   options=[w for w in raw if w[k] in catalog]
   if len(options)<2:continue
   allowed[stem]=options
   for a,b in combinations(options,2):
    if get(a[k],b[k])<.55 or get(a[k],b[k],1)<.5:continue
    if len(self.d[a].keys()&self.d[b].keys())<2:continue
    near+=1;edge[stem].append((a,b))
    if not lex(a) or not lex(b):continue
    v=self.ab(a,b,set())
    self.buckets['pre_lex']+=1
    if not v:continue
    full.append(self.record('lex',k,[a,b],v[0][2]))
  print('[LEX]',n,k,near,len(edge),len(full),sum(all(r['seg']) for r in full),round(time.monotonic()-t0,2))
  for r in full:
   omitted['word'].update(r['words']);omitted['script'].update(self.raw[j] for j,i,l,f in r['pos'])
  plans=[];stack=[]
  for stem,l in edge.items():
   # Spread examples over many stems. Rare stems first in each pass.
   for v,(a,b) in enumerate(sorted(l,key=lambda q:horder(*q))):
    stack.append((v,len(l),horder(stem,k),stem,a,b))
  selected=Counter()
  for v,size,h,stem,a,b in sorted(stack):
   if len(plans)>=target:break
   if selected[stem]>=4:continue
   if a in omitted['word'] or b in omitted['word']:continue
   opt=self.ab(a,b,omitted['script'])
   if not opt:continue
   self.buckets['can_AB']+=1
   trials=[]
   for u,w in [(a,b),(b,a)]:
    opt2=opt if u==a else [(c,f,(p[1],p[0],p[3],p[2])) for c,f,p in opt]
    far=[z for z in allowed[stem] if z not in omitted['word'] and get(u[k],z[k])<=.20 and get(u[k],z[k],1)<=.20]
    if not far:continue
    zs=sorted(far,key=lambda z:(abs(math.log(self.cc[z]/self.cc[w])),horder(u,w,z)))
    for z in zs:
     v2=self.abc(u,w,z,opt2,omitted['script'])
     if v2:trials.append((*v2,u,w,z))
     if len(trials)>=16:break
   if not trials:continue
   _,_,alt,u,w,z=min(trials)
   plans.append(self.record('triplet',k,[u,w,z],alt))
   selected[stem]+=1
   omitted['word'].update([u,w,z]);omitted['script'].update(self.raw[j] for j,i,_ in alt)
  print('[TRI]',n,k,len(plans),len(selected),round(time.monotonic()-t0,2))
  return full,plans
def summary(group,g):
 ws={u for r in group for u in r['words']}
 sids=[j for r in group for j,*_ in r['pos']];people={g[j]['group'] for j in sids}
 stems={r['words'][0][:r['k']]+r['words'][0][r['k']+1:] for r in group}
 return dict(n=len(group),words=len(ws),recordings=len(set(sids)),scripts=len({g[j]['ref'] for j in sids}),
  speakers=len(people),stems=len(stems),seg=sum(all(r['seg']) for r in group),
  rareAB=sum(min(r['counts'][:2])<=5 for r in group),bothRare=sum(max(r['counts'][:2])<=5 for r in group),
  samePY=sum(r['samePY'] for r in group),veryNear=sum(min(r['sim'][0])>=.70 for r in group),
  lexAB=sum(all(r['freq'][:2]) for r in group))
def plan():
 lock();out=[];omitted=dict(word=set(),script=set())
 for n in (2,3):
  obj=Match(n)
  for k in [0,n-1]:
   lp,tp=obj.make(k,omitted,240 if n==2 else 100);out+=lp+tp
  print('[COUNTS]',n,obj.buckets)
 g=obj.g
 summary8={}
 groups=Counter()
 for kind in ('lex','triplet'):
  allrows=[r for r in out if r['kind']==kind]
  complete=summary(allrows,g)
  for n in (2,3):
   for k in (0,n-1):
    sel=[r for r in allrows if r['k']==k and len(r['words'][0])==n]
    if sel:summary8[f'{kind}{n}_{k}']=summary(sel,g)
  summary8[kind]=complete
  if kind=='triplet':
   assert complete['recordings']==complete['scripts']==6*len(allrows) and complete['words']==3*len(allrows)
  print('[PLAN]',kind,complete)
 def collision(key):
  a,b=[{v for r in out if r['kind']==kind for v in key(r)} for kind in ('lex','triplet')]
  return len(a&b)
 leak=dict(words=collision(lambda r:r['words']),scripts=collision(lambda r:[g[j]['ref'] for j,*_ in r['pos']]),
   rows=collision(lambda r:[j for j,*_ in r['pos']]))
 print('[INTERSECTION]',leak)
 commit('private_plan.json',out)
 commit('selection8.json',dict(sha=digest(D/'private_plan.json'),sources={k:digest(D/k) for k in ['pcbase8.py','pcselect8.py','pcscope8.py','prototype8.json','protocol8.md']},
    panels=summary8,overlap=leak))
if __name__=='__main__':plan()

