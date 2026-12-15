from acoustic import *
def spanvec(y,ix,n=8):
 # grid of bilinear samples from individual start/end inclusive; [utterance, start, end].
 a,i,j=ix.T
 k=i[:,None]+torch.linspace(0,1,n,device=y.device)[None,:]*(j-i)[:,None]
 u=k.long().clamp(0,y.shape[1]-1)
 v=(u+1).clamp_max(y.shape[1]-1)
 return torch.lerp(y[a[:,None],u],y[a[:,None],v],(k-u).unsqueeze(-1).to(y.dtype))
def index(lengths,windows):
 b=[];slot=[]
 for i,n in enumerate(lengths):
  spans=[(i,j,j+k-1) for k in windows if k<=n for j in range(n-k+1)]
  if not spans:spans=[(i,0,n-1)]
  b.extend(spans);slot.extend(range(len(spans)))
 return torch.tensor(b,device='cuda'),torch.tensor(slot,device='cuda'),max(slot)+1
def cosine(y):return F.normalize(F.normalize(y.float(),dim=2).flatten(1))
def runsearch(qv,ys,ranges,enc=cosine,windows=(4,6,8,10,13,17,22),factor=.06):
 qix=torch.tensor([[i,a,b-1] for i,(a,b) in enumerate(ranges)],device='cuda')
 q=enc(spanvec(pad_sequence(qv,batch_first=True),qix))
 d=qix[:,2]-qix[:,1]+1
 out=[];loc=[]
 for start in range(0,len(ys),48):
  g=ys[start:start+48]
  ix,slot,h=index(list(map(len,g)),windows)
  y=pad_sequence(g,batch_first=True)
  z=torch.cat([enc(spanvec(y,r)) for r in ix.split(4096)])
  sc=(z@q.T).float()-factor*torch.log((ix[:,2:3]-ix[:,1:2]+1)/d[None]).abs()
  padded=sc.new_full((len(g),h,len(q)),-10.)
  padded[ix[:,0],slot]=sc
  best,j=padded.max(1)
  at=torch.zeros((len(g),h,2),dtype=torch.long,device='cuda');at[ix[:,0],slot]=ix[:,1:]
  out.append(best);loc.append(at[torch.arange(len(g),device='cuda')[:,None],j])
 return torch.cat(out),torch.cat(loc)
def center(y):
 v=torch.cat(y)
 return v.float().mean(0),v.float().std(0).clamp_min(.01)
def normalized(xs,mu,sd):
 return [((t.float()-mu)/sd).clamp(-4,4).half() for t in xs]
def prepare_raw(k,xs):
 z=torch.cat(xs)[:,k].contiguous().cuda()
 return z.split(list(map(len,xs)))
@torch.inference_mode()
def run(split):
 torch.set_float32_matmul_precision('high')
 qs,xs,ranges=dataset(split)
 bg=data('bg')
 result=[]
 for k in range(5):
  m,s=center(prepare_raw(k,bg))
  q=normalized(prepare_raw(k,qs),m,s);y=normalized(prepare_raw(k,xs),m,s)
  mat,l=runsearch(q,y,ranges)
  dump('raw'+str(k),mat,split)
  result.append(mat)
 dump('rawnorm',sum(zs(s) for s in result)/len(result),split)
 m,chars=loadnet()
 q=transform(m,qs);y=transform(m,xs)
 st=center(transform(m,bg))
 mat,l=runsearch(normalized(q,*st),normalized(y,*st),ranges)
 dump('ctcemb',mat,split)
 dump('ctcnorm',zs(mat),split)
 print('[DONE]')
if __name__=='__main__':run(sys.argv[1])
