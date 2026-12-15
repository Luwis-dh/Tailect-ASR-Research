"""Inventory for two-word and three-word controls before looking at any detector scores."""
from pcbase8 import *
def lexicon():
 checked('panel/lex8.py');checked('panel/lex8.bin')
 from lex8 import lookup
 return lookup()
def slots(n):
 g,tr=train();pp=pos();data=defaultdict(lambda:defaultdict(list));count=Counter();valid=Counter()
 for j,r in enumerate(g):
  if r['group'] in tr:continue
  raw=r['ref'];p=pp[j]
  if not 7<=len(raw)<=55 or not p:continue
  v=form(r['text'])
  for i in range(1,len(p)-n):
   w=raw[i:i+n]
   if not all('一'<=c<='鿿' for c in w) or w not in v or raw.count(w)!=1 or v.count(w)!=1 or len(set(w))!=n:continue
   gap=p[i+n-1]-p[i]
   if min(p[i+n]-p[i+n-1],p[i]-p[i-1])<1 or max(p[i+n]-p[i+n-1],p[i]-p[i-1])>7:continue
   if not n<=gap<=4*n-1 or max(p[u+1]-p[u] for u in range(i,i+n-1))>7:continue
   count[w]+=1
   data[w][r['group']].append((j,i,gap))
 return g,pp,{w:dict(b) for w,b in data.items() if len(b)>=2}
def each(d,k):
 groups=defaultdict(list)
 for w in d:groups[w[:k]+w[k+1:]].append(w)
 for a,v in groups.items():
  if len(v)>=2:yield a,sorted(v)
def main():
 tic=time.monotonic();get,words,rel=sim();lex=lexicon();py=jsondata('models/outline8.json')
 for n in [2,3]:
  g,p,d=slots(n)
  print('[DATA]',n,len(d),sum(bool(lex(w)) for w in d))
  for k in (0,n-1):
   c=Counter();words=defaultdict(set)
   for stem,options in each(d,k):
    for a,b in itertools.combinations(options,2):
     v=get(a[k],b[k]);u=get(a[k],b[k],1)
     if v is None:continue
     z=set(d[a])&set(d[b])
     if len(z)<2:continue
     flags=['any']
     if v>=.55 and u>=.5:flags.append('near')
     if v>=.7 and u>=.7:flags.append('close')
     if py.get(a[k])==py.get(b[k]):flags.append('mand')
     if v<=.2 and u<=.2:flags.append('far')
     if v>=.55 and u>=.5 and py.get(a[k])!=py.get(b[k]):flags.append('near_other')
     for f in flags:
      c[f]+=1;words[f].add(stem)
      if lex(a) and lex(b):c['dict_'+f]+=1;words['dict_'+f].add(stem)
   print('[SCOPE]',n,k,dict(c),{f:len(v) for f,v in words.items()},round(time.monotonic()-tic,1))
if __name__=='__main__':main()

