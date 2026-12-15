"""Small CPU assertions for posterior agreement, padding and random background weighting."""
from sensors8 import *
from calibset8 import subset
def trial():
 torch.set_num_threads(1);torch.manual_seed(832419)
 n,t,w=4,81,73
 h=torch.randn(n,t,384);keys=torch.randn(w,16,384)
 masks=torch.arange(t)[None,:]<torch.tensor([1,71,28,81])[:,None]
 head=(torch.randn(425,384),torch.randn(425))
 loc=(torch.rand(n,w)*masks.sum(1,keepdim=True)).long()
 q=descriptor(h,head);r=descriptor(keys,head)
 joint=torch.stack(related(q,r,masks,loc),-1)
 assert torch.isfinite(joint).all() and joint.size()==(n,w,27)
 mono=motion(r);assert len(mono)==9
 out=torch.randn(n,t,w).masked_fill(~masks[...,None],-30.)
 a=torch.stack(aggregate(out,masks,loc),-1)
 assert a.size()==(n,w,8)
 gold=torch.rand(n,w)<.03
 for b in [0,1,2,3]:
  keep,wt=subset(b,out.amax(1),gold)
  assert (keep|~gold).all() and wt[gold].max()==1
  if b%7==1:assert keep.all() and torch.all(wt==1.)
  else:assert (keep.sum(1)>=32).all()
 # No query padding leakage.
 for i,l in enumerate(masks.sum(1)):
  ps=descriptor(h[i:i+1,:l],head)
  a0=torch.stack(related(ps,r,masks[i:i+1,:l],loc[i:i+1]),-1)
  e=(a0-joint[i:i+1]).abs().max().item()
  print('[AGREEMENT]',i,int(l),e)
  assert e<.005
 print('[TEST8] pass',joint.shape)
if __name__=='__main__':trial()

