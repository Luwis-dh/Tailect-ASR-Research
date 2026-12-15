from base import *
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
def data(key):
 return torch.load(CACHE/(key+'.pt'),weights_only=True,mmap=True)
def bounds(x,n):
 e=np.sqrt(np.mean(np.pad(x,(0,-len(x)%320)).reshape(-1,320)**2,axis=1))
 i=np.flatnonzero(e>max(.0001,np.percentile(e,99)*.14))
 if not len(i):return 0,n
 return max(0,int(i[0]*.26)-1),min(n,int(i[-1]*.26)+2)
def dataset(split):
 q=loadrows((M if split=='mine' else P)/('queries.jsonl' if split=='mine' else split+'.queries.jsonl'))
 xs=data(split+'.inputs')
 qs=data(split+'.queries')
 assert len(qs)==len(q)
 ranges=[bounds(read(i['audio']),len(x)) for i,x in zip(q,qs)]
 return qs,xs,ranges
def scores(s,y):
 ranks=np.argsort(-s,axis=0)
 hits=np.take_along_axis(y,ranks,0).astype(float)
 n=hits.sum(0)
 ap=(hits*hits.cumsum(0)/np.arange(1,len(hits)+1)[:,None]).sum(0)/np.maximum(1,n)
 yflat=y.reshape(-1)[np.argsort(-s.reshape(-1))]
 micro=(yflat*yflat.cumsum()/np.arange(1,len(yflat)+1)).sum()/max(1,yflat.sum())
 top=np.argsort(-s.reshape(-1))[:100]
 return [round(z,4) for z in (ap[n>0].mean(),micro,hits[0,n>0].mean(),yflat[:100].mean())]
def devgold():
 rows=loadrows(P/'dev.gold.jsonl')
 q=loadrows(P/'dev.queries.jsonl')
 return np.array([[z['word'] in r['words'] for z in q] for r in rows])
def dump(name,s,split,yp=None):
 if isinstance(s,torch.Tensor):s=s.detach().cpu().numpy()
 path=D/(split+'.'+name+'.npy')
 np.save(path,s.astype(np.float32))
 if split=='dev':print(name,s.shape,scores(s,devgold() if yp is None else yp))
def interp(y,sz=6):
 return F.interpolate(y.transpose(1,2),size=sz,mode='linear',align_corners=True).transpose(1,2)
def emb(y):
 return F.normalize(interp(y).flatten(1))
def slides(y,lens,q,qlens,windows=(4,6,8,11,15,20)):
 B,T,C=y.shape
 best=y.new_full((B,len(q)),-1.)
 loc=torch.zeros_like(best,dtype=torch.int)
 size=loc.clone()
 for n in windows:
  if n>T:continue
  x=y.unfold(1,n,1).transpose(2,3)
  z=emb(x.flatten(0,1))
  sc=(z@q.T).view(B,-1,len(q))
  sc.masked_fill_((torch.arange(sc.size(1),device='cuda')[None,:,None]+n>lens[:,None,None]),-2)
  s,j=sc.max(1)
  s=s-.06*torch.abs(torch.log(n/qlens))
  loc=torch.where(best<s,j,loc)
  size=torch.where(best<s,n,size)
  best=torch.maximum(best,s)
 return best,loc,size
def zs(s):return (s-s.mean(0))/s.std(0).clamp_min(.001)
@torch.inference_mode()
def baseline(split):
 qs,xs,ranges=dataset(split)
 bg=torch.cat(data('bg')).cuda().float()
 result=[]
 for k in range(5):
  mu=bg[:,k].mean(0);sd=bg[:,k].std(0).clamp_min(.01)
  def norm(x):return F.normalize(((x[:,k].cuda().float()-mu)/sd).clamp(-4,4))
  q=[norm(x)[a:b] for x,(a,b) in zip(qs,ranges)]
  qlens=torch.tensor([len(x) for x in q],device='cuda')
  q=torch.cat([emb(x[None]) for x in q])
  mats=[]
  for j in range(0,len(xs),32):
   g=xs[j:j+32]
   y=pad_sequence([norm(x) for x in g],batch_first=True)
   lens=torch.tensor(list(map(len,g)),device='cuda')
   mats.append(slides(y,lens,q,qlens))
  s,i,n=[torch.cat(z) for z in zip(*mats)]
  dump('layer'+str(k),s,split)
  result.append(zs(s))
 dump('multilayer',sum(result)/len(result),split)
if __name__=='__main__':
 torch.set_float32_matmul_precision('high')
 baseline(sys.argv[1])
