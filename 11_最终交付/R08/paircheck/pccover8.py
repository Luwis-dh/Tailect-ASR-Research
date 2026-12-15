"""Inventory for fixed-query deployment pressure. Does not load or generate challenge scores."""
from pcsource8 import *
from pcselect8 import bounds,clash
def inventory():
 g,tr=train();conv=bridge(g);p=pos()
 q,w,src,d,m=old('proxy')
 tables={};lookup=defaultdict(list)
 for a in w:
  n=len(a)
  for k in range(n):
   lookup[n,k,a[:k]+a[k+1:]].append(a)
 get,_,_=sim();candidate=defaultdict(lambda:defaultdict(list))
 for ix,z in enumerate(g):
  s=z['ref'];b=form(z['text']);x=p[ix]
  if not x or not 6<=len(s)<=55:continue
  for n in (2,3,4,5):
   for i in range(1,len(s)-n):
    word=s[i:i+n]
    if word not in b or s.count(word)!=1 or b.count(word)!=1:continue
    if not all('一'<=c<='鿿' for c in word):continue
    if not n-1<=x[i+n-1]-x[i]<=n*5 or max(x[j+1]-x[j] for j in range(i-1,i+n))>8:continue
    for k,t in enumerate(word):
     alts=lookup.get((n,k,word[:k]+word[k+1:]))
     if not alts:continue
     for a in alts:
      assert a!=word
      if clash(s,src[a]['ref']):continue
      m1=get(t,a[k]);m2=get(t,a[k],1)
      if m1 is None:continue
      near=m1>=.55 and m2>=.5
      far=m1<=.2 and m2<=.2
      l,r=bounds(x,i,n)
      candidate[a,k][conv[z['group']]].append((ix,i,l,r,word,(near,far),m1,m2))
 return g,tr,conv,q,w,src,d,candidate
def main():
 g,tr,conv,q,w,src,d,cand=inventory()
 for typ in ('all','different','teacher'):
  stat=Counter();x=set();y=set();z=set();strong=set();strict=set()
  for (a,k),items in cand.items():
   for group,entries in items.items():
    if typ=='teacher' and src[a]['group']!=group or typ=='different' and src[a]['group']==group:continue
    x.add(a)
    vs=[v for v in entries if v[5][0]]
    us=[v for v in entries if v[5][1]]
    if vs:y.add(a)
    if vs and us:
     z.add(a)
     if any(min(v[-2:])>=.7 for v in vs):strong.add(a)
     if any(v[3]-v[2]==u[3]-u[2] and not clash(g[v[0]]['ref'],g[u[0]]['ref']) for v in vs for u in us):strict.add(a)
  print('[COVER]',typ,len(x),len(y),len(z),len(strong),len(strict))
if __name__=='__main__':main()

