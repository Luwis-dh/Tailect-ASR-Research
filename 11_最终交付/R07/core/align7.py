from common7 import *
from collections import defaultdict
def hidden(part):
 f=np.load(C/(part+'_ctc.npz'))
 return torch.from_numpy(f['h']),torch.tensor(f['offsets'])
def viterbi(em,y):
 # CTC constrained path, blanks interleaved
 T,L=em.shape; valid=np.zeros(L,bool);valid[3::2]=y[1:]!=y[:-1]
 cost=np.full((3,L+2),-1e8,np.float32);f=np.full(L,-1e8,np.float32);f[0]=0
 bp=np.empty((T,L),np.uint8)
 for i in range(T):
  cost[0,:L]=f;cost[1,1:L+1]=f;cost[2,2:]=f;cost[2,:L][~valid]=-1e8
  bp[i]=cost[:,:L].argmax(0)
  f=cost[:,:L].max(0)+em[i]
 pos=L-1-int(f[-2]>f[-1]);a=[-1]*len(y)
 for t in range(T-1,-1,-1):
  if pos%2==1:a[pos//2]=t
  pos-=int(bp[t,pos])
 return a if min(a)>=0 else None
@torch.no_grad()
def align():
 torch.set_num_threads(2)
 g=learnset();x,off=hidden('learn');v=load(O/'ctc7.pt');idx={c:k for k,c in enumerate(v['chars'])}
 w,b=v['head']['weight'],v['head']['bias']
 cnt=0;good=0;occ=defaultdict(list);tic=time.time();data=[];solo=set(json.load(open(O/'solo.json')))
 for i,z in enumerate(g):
  s=z['ref'];a=x[off[i]:off[i+1]].float();y=np.array([idx[c] for c in s])
  l=np.zeros(len(s)*2+1,np.int64);l[1::2]=y
  logits=F.linear(a,w[l],b[l]).numpy();p=viterbi(logits,y)
  data.append(p)
  if not p:continue
  good+=1
  if z['kind']=='word':continue
  cnt+=len(p)
  for n in [2,3,4]:
   for j in range(len(p)-n+1):
    t=s[j:j+n]
    if min(ord(c) for c in t)<0x4e00 or not 1<=p[j+n-1]-p[j]<=n*6:continue
    occ[t].append((i,p[j],p[j+n-1]))
 occ={w:u for w,u in occ.items() if len(set(i for i,a,b in u))>=2}
 assert not (solo&set(occ))
 print('done',len(g),good,cnt,len(occ),sum(map(len,occ.values())),round(time.time()-tic,2))
 save(dict(occ=occ,pos=data),C/'align.pt')
if __name__=='__main__':align()
