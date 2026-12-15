from acoustic import *
def paths(lp,lab,lens,yl):
 # Viterbi over blank,phone,...; best nonblank per label. Padded right.
 B,T,N=lp.shape
 neg=-1e8
 score=lp.new_full((B,N),neg);score[:,0]=0
 jump=(lab!=0)&(lab!=lab.roll(2,1));jump[:,:2]=False
 history=[]
 for t in range(T):
  a=score.roll(1,1);a[:,0]=neg
  b=score.roll(2,1).masked_fill(~jump,neg)
  new,step=torch.stack([score,a,b]).max(0)
  score=torch.where((t<lens)[:,None],new+lp[:,t],score)
  history.append(step.byte())
 end=torch.stack((2*yl,2*yl-1),1)
 v=score.gather(1,end)
 ok=(v.amax(1)>neg/2).cpu().tolist()
 k=end.gather(1,v.argmax(1,keepdim=True))
 best=lp.new_full((B,N),neg);pos=torch.zeros((B,N),device='cuda',dtype=torch.long)
 for t in range(T-1,-1,-1):
  cur=lp[:,t].gather(1,k)
  use=(tensor_t(t,lens))&(cur>best.gather(1,k))
  best.scatter_(1,k,torch.where(use,cur,best.gather(1,k)))
  pos.scatter_(1,k,torch.where(use,t,pos.gather(1,k)))
  k-=history[t].gather(1,k)*tensor_t(t,lens)
 h=torch.stack([best[:,1::2],pos[:,1::2]],-1).cpu().tolist()
 return [z[:l] if good else [] for z,l,good in zip(h,yl.tolist(),ok)]
def tensor_t(t,lens):return (lens>t).unsqueeze(1)
@torch.inference_mode()
def prepare_fast():
 xs,ids,targets=training()
 m,chars=loadnet();lut={c:i for i,c in enumerate(chars)}
 start=time.time()
 for j in range(0,len(xs),1024):
  path=CACHE/f'peaks{j}.pt'
  if path.exists():continue
  yy=transform(m,xs[j:j+1024],False)
  peaks=[]
  for k in range(0,len(yy),128):
   g=yy[k:k+128]
   ts=targets[j+k:j+k+len(g)]
   lens=torch.tensor(list(map(len,g)),device='cuda')
   yl=torch.tensor(list(map(len,ts)),device='cuda')
   labs=torch.zeros((len(g),2*max(map(len,ts))+1),dtype=torch.long)
   for l,t in enumerate(ts):labs[l,1:2*len(t):2]=torch.tensor([lut[c] for c in t])
   labs=labs.cuda()
   lp=m.head(pad_sequence(g,batch_first=True).float()).log_softmax(-1)
   peaks.extend(paths(lp.gather(2,labs[:,None].expand(-1,lp.shape[1],-1)),labs,lens,yl))
  save(([y.cpu() for y in yy],peaks),path)
  print('[ALIGN]',j,round(time.time()-start,1))
 print('[DONE]')
if __name__=='__main__':prepare_fast()
