from localize import *
from collections import Counter
def banklist():
 xs,ids,ts=training()
 a=items('train');peaks=[]
 for j in range(0,len(xs),1024):peaks.extend(data('peaks'+str(j))[1])
 pos=defaultdict(list)
 for idx,(i,t,p,x) in enumerate(zip(ids,ts,peaks,xs)):
  if not p:continue
  iso='/vocabulary/' in a[i][0]
  if iso:
   if 2<=len(t)<=4:
    l,r=bounds(read(a[i][0]),len(x))
    if r-l>=3:pos[t].append([idx,l,r,1])
   continue
  for n in [2,3]:
   for j in range(len(t)-n+1):
    if any(z[0]<-1.75 for z in p[j:j+n]):continue
    l=int((p[j-1][1]+p[j][1])*.5)+1 if j else max(0,int(p[0][1])-2)
    r=int((p[j+n-1][1]+p[j+n][1])*.5)+1 if j+n<len(t) else min(len(x),int(p[-1][1])+3)
    if 4<=r-l<=6*n and len(set(t[j:j+n]))>1:
     pos[t[j:j+n]].append([idx,l,r,0])
 pool=[(w,g) for w,g in pos.items() if len(g)>=3 and len(set(ts[z[0]] for z in g))>=2]
 rng=random.Random(171)
 vocab=[x for x in pool if any(z[3] for z in x[1])]
 rest=rng.sample([x for x in pool if not any(z[3] for z in x[1])],min(15000,len(pool)-len(vocab)))
 out=[]
 for w,vs in vocab+rest:
  rng.shuffle(vs)
  vs.sort(key=lambda x:-x[-1])
  z=[];seen=set()
  for i,l,r,flag in vs:
   if ts[i] in seen:continue
   seen.add(ts[i]);z.append([i,l,r,flag])
   if len(z)>=4:break
  out.append(z)
 print('[GROUPS]',len(vocab),len(out),sum(map(len,out)))
 (D/'segments.json').write_text(json.dumps(out))
def generate():
 if not (D/'segments.json').exists():banklist()
 groups=json.load(open(D/'segments.json'))
 ids=list(map(int,open(D/'train.ids')));a=items('train')
 pool=ThreadPoolExecutor(5)
 start=time.time()
 net=backbone()
 def sample(t):
  j,n=t
  i,l,r,flag=groups[j][n]
  w=read(a[ids[i]][0])
  if flag:return w
  g=np.random.default_rng(171000+j*2+n)
  left=max(0,int((l-g.uniform(0,1.1))/13*16000))
  right=int((r+g.uniform(0,1.1))/13*16000)
  y=w[left:right].copy()
  k=min(160,len(y)//2)
  ramp=np.linspace(0,1,k,dtype='float32');y[:k]*=ramp;y[-k:]*=ramp[::-1]
  pad=g.integers(400,10500,size=2)
  return np.pad(y,pad)
 for j in range(0,len(groups),800):
  path=CACHE/f'cut{j}.pt'
  if path.exists():continue
  indices=[(k,l) for k in range(j,min(len(groups),j+800)) for l in range(2)]
  out=[]
  for h in range(0,len(indices),64):
   v=list(pool.map(sample,indices[h:h+64]))
   out.extend([x[:,1:4].clone() for x in encode(net,v)])
  save(out,path)
  print('[CUT]',j,len(out),round(time.time()-start,2))
 print('[DONE]')
if __name__=='__main__':generate()
