"""CTC pretext for the episodic learner. Never uses external ASR labels or teacher predictions."""
from native8 import *
from listener8 import Speech,spanmask,padint
from rapidfuzz.distance import Levenshtein as L
import argparse
def schedule(xs,epoch,tokens=5200):
 order=sorted(range(len(xs)),key=lambda j:len(xs[j])*(random.Random(epoch*177171+j).uniform(.84,1.16) if epoch>=0 else 1))
 groups=[]
 while order:
  n=max(1,min(152,tokens//len(xs[order[-1]])))
  groups.append(order[-n:]);del order[-n:]
 if epoch>=0:random.Random(8305+epoch).shuffle(groups)
 return groups
@torch.no_grad()
def evalctc(model,clf,chars,xs,v):
 model.eval();clf.eval()
 a=b=ok=empty=0;ws=MASK;hit=gain=miss=fp=0
 for ix in schedule(xs,-1):
  x,mask=padint([xs[j] for j in ix]);x=x.cuda();mask=mask.cuda()
  with torch.autocast('cuda',dtype=torch.bfloat16):scores=clf(model(x,mask))
  ys=scores.argmax(-1).masked_fill(~mask,0).tolist()
  for j,y in zip(ix,ys):
   pred=''.join(chars[t] for i,t in enumerate(y) if t!=0 and (i==0 or y[i-1]!=t))
   ref=v[j]['ref'];a+=L.distance(ref,pred);b+=len(ref);ok+=pred==ref;empty+=not pred
   for w in ws:
    if w in ref:
     if w in pred:hit+=1
     else:miss+=1
    elif w in pred:fp+=1
 return dict(cer=round(a/max(b,1),5),edits=a,chars=b,exact=ok,empty=empty,hit=hit,pos=hit+miss,fp=fp)
def fit(name,parts,epochs,taps,seed):
 torch.manual_seed(seed);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
 rng=random.Random(seed)
 g,ix=select(parts);xs=getxs(ix);ids=[v['id'] for v in g];h=linesha(ids)
 vocab='~'+''.join(sorted(set(''.join(r['ref'] for r in g))))
 table={c:i for i,c in enumerate(vocab)}
 assert len(vocab)==len(table)
 labels=[torch.tensor([table[c] for c in r['ref']],dtype=torch.int64) for r in g]
 batch=native('dev');v=old_gold('dev')
 assert [z['id'] for z in getpart('dev')]==[z['id'] for z in v]
 print('[START]',name,len(g),h,sum(map(len,xs)),sum(map(len,labels)),len(vocab),Counter(r['kind'] for r in g))
 cfg=dict(d=384,taps=taps)
 model=Speech(**cfg).cuda();clf=nn.Linear(384,len(vocab)).cuda()
 pars=list(model.parameters())+list(clf.parameters())
 print('[PARAM]',sum(p.numel() for p in pars),'anchors',sum(len(x)<len(y)+int((y[1:]==y[:-1]).sum()) for x,y in zip(xs,labels)))
 opt=torch.optim.AdamW(pars,lr=.001,fused=True,weight_decay=.035)
 start=0;best=999.;step=0;tic=time.time()
 params=dict(epochs=epochs,parts=parts,seed=seed,cfg=cfg,ids_sha=h,chars=vocab)
 file=D/(name+'.resume')
 if file.exists():
  state=load(file);assert all(state[k]==a for k,a in params.items())
  model.load_state_dict(state['net']);clf.load_state_dict(state['head']);opt.load_state_dict(state['opt']);start=state['epoch'];best=state['best'];step=state['step']
  print('[RESUME]',start,step,best)
 nbytes=sum(i.numel() for i in xs)
 direct=nbytes<9_000_000_000
 if direct:
  mem=torch.cat(xs).cuda();offs=np.cumsum([0]+list(map(len,xs)));print('[GPU cache]',mem.shape)
 for ep in range(start,epochs):
  model.train();clf.train();torch.manual_seed(ep+seed*13);groups=schedule(xs,ep+seed)
  total=torch.zeros((),device='cuda')
  for k,ii in enumerate(groups):
   sizes=torch.tensor([len(xs[j]) for j in ii],dtype=torch.long)
   target=torch.cat([labels[j] for j in ii]).cuda()
   counts=torch.tensor([len(labels[j]) for j in ii])
   if direct:
    idx=torch.tensor(offs[ii],device='cuda')[:,None]+torch.arange(int(sizes.max()),device='cuda')[None,:]
    mask=spanmask(sizes.cuda(),idx.size(1))
    x=mem[idx.clamp_max(len(mem)-1)].to(torch.bfloat16)/16.
   else:
    x=nn.utils.rnn.pad_sequence([xs[j] for j in ii],batch_first=True).cuda().to(torch.bfloat16)/16.
    mask=spanmask(sizes.cuda(),x.shape[1])
   x=x*mask[...,None]
   # Occasional layer masking deters reliance on any single linguistic representation.
   drop=(torch.rand(len(ii),1,6,1,device='cuda')>.09).to(x.dtype)
   drop[:len(ii)//2]=1
   x=(x.view(len(ii),-1,6,1024)*drop).flatten(-2)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    logits=clf(model(x,mask))
   loss=F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),target,sizes,counts,zero_infinity=True)
   lr=.00165*min(1.,(step+1)/65)*(.09+.91*.5*(1+math.cos(math.pi*(ep+k/len(groups))/epochs)))
   opt.param_groups[0]['lr']=lr
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(pars,3.,error_if_nonfinite=True)
   opt.step();total+=loss.detach();step+=1
   if k%200==0:print('[PROGRESS]',ep,k,len(groups),round(float(total)/(k+1),4),round(time.time()-tic,2))
  a=evalctc(model,clf,vocab,batch,v)
  better=a['cer']<best
  best=min(a['cer'],best)
  state=dict(**params,net=model.state_dict(),head=clf.state_dict(),best=best,epoch=ep+1,step=step,val=a)
  save(dict(**state,opt=opt.state_dict()),file)
  if ep+1 in (2,epochs//2,epochs):save(state,D/f'{name}-e{ep+1}.pt')
  if better:save(state,D/(name+'.pt'))
  print('[METRIC]',ep+1,step,round(float(total)/len(groups),4),a,'best',best,'time',round(time.time()-tic,2),'MiB',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--parts',nargs='+',default=['learn'])
 p.add_argument('--epochs',type=int,default=10);p.add_argument('--taps',type=int,default=1);p.add_argument('--seed',type=int,default=815)
 a=p.parse_args();fit(a.name,a.parts,a.epochs,a.taps,a.seed)

