from feat import *
import torch.nn.functional as F
def active(x,n):
 a=np.sqrt(np.mean(np.pad(x,(0,-len(x)%320)).reshape(-1,320)**2,axis=1))
 k=np.flatnonzero(a>max(.00001,np.percentile(a,99)*.14))
 if not len(k):return 0,n
 return max(0,int(k[0]*.26)-1),min(n,int(k[-1]*.26)+2)
def unit(z,mu,sd):
 return F.normalize(((z.float()-mu)/sd).clamp(-4,4),dim=-1)
def fixed(y):
 return F.normalize(F.interpolate(y.transpose(-2,-1),size=6,mode='linear',align_corners=True).flatten(1))
def search(x,bank):
 mu,sd,refs,names,dur=bank
 y=unit(x,mu,sd)
 steps=[i for i in (4,6,8,11,15,20,26,34) if i<=len(y)]
 if not steps:return []
 vec=[];span=[]
 for i in steps:
  vec.append(fixed(y.unfold(0,i,1).transpose(1,2)))
  span.extend([(j,j+i) for j in range(len(y)-i+1)])
 mat=torch.cat(vec)@refs.T
 d=mat.new_tensor([b-a for a,b in span])
 mat=mat-.07*(d[:,None]/dur).log().abs()
 vals,ix=mat.max(0)
 k=vals.topk(5).indices.tolist()
 return [(names[j],round(float(vals[j]),4),*span[ix[j]]) for j in k]
def build(src):
 cat=torch.cat([x for _,x in src]).float()
 mu=cat.mean(0);sd=cat.std(0).clamp_min(.01)
 refs=torch.cat([fixed(unit(x,mu,sd)[None]) for _,x in src])
 return mu,sd,refs,[t for t,x in src],torch.tensor([len(x) for t,x in src])
def trial():
 a=items('train')
 ids=set(map(int,open('runs/R02_audit/train.ids')))
 wanted={i for i in ids if 'yubao_sentence/vocabulary' in a[i][0]}
 pairs=json.load(open(D/'lex/pairs.json'))
 more={j for i,j,t in pairs}
 src={}
 for p in sorted(CACHE.glob('*.pt')):
  g=torch.load(p,weights_only=True,mmap=True)
  for i in (wanted|more)&g.keys():
   x=g[i];lo,hi=active(read(a[i][0]),len(x))
   src[i]=(x.clone(),x[lo:hi].clone())
 use=[i for i in sorted(wanted) if i in src]
 bank=build([(a[i][1],src[i][1]) for i in use])
 out=[]
 for i,j,t in pairs:
  if j in src and i in src:out.append([t,search(src[j][0],bank)])
 print('words',len(use),'queries',len(out))
 for n in (1,3,5):print(n,sum(t in [z[0] for z in q[:n]] for t,q in out))
 for s in (.25,.35,.45,.55,.65,.75,.85):
  r=[t==q[0][0] for t,q in out if q[0][1]>=s]
  print(s,len(r),sum(r))
 if len(use)==998:
  torch.save(bank,D/'bank.pt')
  json.dump(out,open(D/'pairs_result.json','w'),ensure_ascii=False)
if __name__=='__main__':trial()
