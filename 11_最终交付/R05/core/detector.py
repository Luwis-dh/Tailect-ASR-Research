from metric import *
def chardp(x,words,chars):
 # free start and end. Match each character with penality for skipping emissions between characters.
 B,T,C=x.shape
 lut={c:i for i,c in enumerate(chars)}
 idx=torch.tensor([[lut.get(c,0) for c in w.ljust(5)[:5]] for w in words],device=x.device)
 missing=torch.tensor([any(c not in lut for c in w) or len(w)>5 for w in words],device=x.device)
 lengths=torch.tensor([min(5,len(w)) for w in words],device=x.device)
 q=len(words)
 v=x.new_full((B,q,5),-100.)
 beg=torch.zeros_like(v,dtype=torch.long)
 best=x.new_full((B,q),-100.)
 at=torch.zeros((B,q,2),dtype=torch.long,device=x.device)
 a=(lengths-1).view(1,-1,1).expand(B,-1,-1)
 for t in range(T):
  s=x[:,t,idx]
  z=torch.cat((torch.zeros_like(v[:,:,:1]),v[:,:,:-1]),dim=2)+s
  u=torch.cat((torch.full_like(beg[:,:,:1],t),beg[:,:,:-1]),dim=2)
  cur=z.gather(2,a).squeeze(-1)
  at[:,:,0]=torch.where(cur>best,u.gather(2,a).squeeze(-1),at[:,:,0])
  at[:,:,1]=torch.where(cur>best,t,at[:,:,1])
  best=torch.maximum(cur,best)
  decay=x[:,t,0].clamp(-1.,0.)[:,None,None]*.8-.12
  beg=torch.where(z>v+decay,u,beg)
  v=torch.maximum(z,v+decay)
 return (best/lengths).masked_fill(missing[None],-20.),at
def packed(y):
 x=F.layer_norm(y.float(),(y.shape[-1],))
 return x.half()
def netproject(net,y):
 # map unique frames once
 return net.frame(y.half())
def spansearch(q,y,net):
 # y list, q is K, Q, D, first is original, rest augments
 K,Q,C=q.shape
 out=[];loc=[];bridge=[];allloc=[]
 for j in range(0,len(y),64):
  g=y[j:j+64]
  ix,slot,mx=index(list(map(len,g)),(3,4,5,6,7,8,10,12,15,18))
  padded=pad_sequence(g,batch_first=True)
  best=torch.full((len(g),Q),-10.,device='cuda')
  idx=torch.zeros((len(g),Q),device='cuda',dtype=torch.long)
  raw=best.clone()
  for k in range(0,len(ix),4096):
   z=ix[k:k+4096]
   f=F.normalize(net.seg(spanvec(padded,z).flatten(1)).float())
   corr=(f.half()@q.flatten(0,1).T.half()).float().view(len(z),K,Q)
   val=corr[:,0]
   avg=.35*val+.65*corr[:,1:].mean(1) if K>1 else val
   raw.scatter_reduce_(0,z[:,0,None].expand(-1,Q),val,reduce='amax')
   cand=torch.full_like(best,-10.)
   cand.scatter_reduce_(0,z[:,0,None].expand(-1,Q),avg,reduce='amax')
   win=torch.nonzero((avg==cand[z[:,0]])&(avg>best[z[:,0]]))
   idx[z[win[:,0],0],win[:,1]]=win[:,0]+k
   best=torch.maximum(best,cand)
  out.append(raw);bridge.append(best);loc.append(ix[idx,1:])
 return torch.cat(out),torch.cat(bridge),torch.cat(loc)
def querybank(net,q,ranges):
 ix=torch.tensor([[i,a,b-1] for i,(a,b) in enumerate(ranges)],device='cuda')
 u=netproject(net,pad_sequence(q,batch_first=True))
 return F.normalize(net.seg(spanvec(u,ix).flatten(1)).float())
def prep(m,xs,k=1):
 y=transform(m,xs)
 return [merge(t,x.cuda(),k+1 if k>=0 else -1) for t,x in zip(y,xs)]
def buildq(net,m,qs,ranges,bridges,k=1):
 q0=querybank(net,prep(m,qs,k),ranges)
 if not bridges:return q0.unsqueeze(0)
 qa=querybank(net,prep(m,bridges,k),[(0,len(x)) for x in bridges]).view(len(qs),-1,q0.shape[1]).transpose(0,1)
 return torch.cat([q0.unsqueeze(0),qa])
def post(m,y,words,chars):
 out=[];loc=[]
 for j in range(0,len(y),64):
  g=y[j:j+64]
  z=m.head(pad_sequence(g,batch_first=True)[:,:,:512].float()).log_softmax(-1)
  z.masked_fill_((torch.arange(z.shape[1],device='cuda')[None]>=torch.tensor(list(map(len,g)),device='cuda')[:,None])[:,:,None],-100)
  val,at=chardp(z,words,chars)
  out.append(val);loc.append(at)
 return torch.cat(out),torch.cat(loc)
def scoreframes(m,chars,net,q,y,words):
 z=netproject(net,torch.cat(y)).split(list(map(len,y)))
 raw,aug,loc=spansearch(q,z,net)
 a,b=post(m,y,words,chars)
 return raw,aug,loc,a,b
def qsinfo(split):
 alias={'freq':'lock','freqdev':'dev'}.get(split,split)
 if alias=='mine':p=M/'queries.jsonl'
 else:p=P/(alias+'.queries.jsonl')
 rows=loadrows(p)
 qs=data(alias+'.queries')
 words=[v.get('word','?') for v in rows]
 ranges=[bounds(read(v['audio']),len(x)) for v,x in zip(rows,qs)]
 return qs,ranges,words,alias
@torch.inference_mode()
def evaluate(split,step=1400,k=1):
 torch.set_num_threads(2)
 m,chars=loadnet()
 net=loadmetric(k,step)
 start=time.time()
 qs,ranges,words,alias=qsinfo(split)
 bg=data('bg')
 xs=data(split+'.inputs')
 aug=data(alias+'.altbridge') if (CACHE/(alias+'.altbridge.pt')).exists() else []
 q=buildq(net,m,qs,ranges,aug,k)
 y=prep(m,bg+xs,k)
 raw,aug,loc,a,b=scoreframes(m,chars,net,q,y,words)
 n=len(bg)
 for key,s,where in [('direct',raw,loc),('context',aug,loc),('label',a,b)]:
  name=key+str(k)+'e'+str(step)
  dump(name,s[n:],split);dump(name+'z',(s[n:]-s[:n].mean(0))/s[:n].std(0).clamp_min(.02),split)
  np.save(D/(split+'.'+name+'.loc.npy'),where[n:].cpu().numpy())
  np.save(D/(alias+'.'+name+'.bg.npy'),s[:n].cpu().numpy())
 print('[DONE]',split,round(time.time()-start,1),torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':
 for s in sys.argv[1:]:evaluate(s)
