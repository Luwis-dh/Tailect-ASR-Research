"""Full-rate acoustic search before any matching supervision. Historical detail only."""
import torch,sys,time,numpy as np
from torch.nn import functional as F
from syllable8 import *
from sslfit8 import range8
from factory8 import panel
from banks8 import source as refs_path,readrows,full
from trial8 import source as dev_source,wordlist,normalize,MASK
from hearddev8 import report
from concurrent.futures import ThreadPoolExecutor
from tapes8 import load,save
FOLDER=R/'training'/'ssl'
def enroll(p):
 d={}
 if full(p)['config']['factory']:
  source={r['id']:r for r in panel('learn')}
  d={r['word']:source[r['id']]['audio'] for r in __import__('json').load(open(R.parent/'R07/enrolled7.json'))}
 for row in readrows(refs_path(p)):d[row['word']]=row['audio']
 return [d[w] for w in wordlist(p)]
@torch.inference_mode()
def extract(ssl,paths,reference=False):
 with ThreadPoolExecutor(3) as pool:
  waves=list(pool.map(engine.read_audio,paths))
 out=[None]*len(waves)
 for ids in range8(waves,18,78):
  feats=ssl.embed([waves[i] for i in ids])
  for k,v in zip(ids,feats):
   if reference:
    a,b=nets.wordrange(waves[k])
    i=min(len(v)-1,a//320);j=max(i+1,round(b/320))
    v=resample(v[i:j],16)
   out[k]=v.cpu()
 return out,[len(x)/16000 for x in waves]
def archive(ssl,p):
 assert p in ['cold','proxy']
 FOLDER.mkdir(exist_ok=True)
 out=FOLDER/(p+'.pt');g=dev_source(p)[0]
 if not out.exists():
  r,t=extract(ssl,enroll(p),True)
  q,seconds=extract(ssl,[v['audio'] for v in g])
  ids=[row['id'] for row in g]
  assert len(ids)==len(q)
  save(dict(sha=ssl.digest,refs=torch.stack(r),q=q,seconds=seconds,ids=ids),out)
 data=load(out,mmap=True)
 assert data['sha']==ssl.digest and data['ids']==[row['id'] for row in g]
 print('[EXTRACTED]',p,len(g),len(data['refs']),sha(out))
 return data
@torch.inference_mode()
def sliding(queries,refs,device):
 # For each support compare to a family of monotone temporal paths, with local tolerance ±2 frames.
 # Reverse support is a targeted falsification: keeping timbre while destroying time order.
 n=len(queries);w=len(refs);length=torch.tensor([len(v) for v in queries],device=device)
 a=nn.utils.rnn.pad_sequence(queries,batch_first=True).to(device).float()
 t=a.size(1);nlayer=len(TAPS);k=16
 q=F.normalize(a.view(n,t,nlayer,-1).permute(2,0,1,3).reshape(nlayer,n*t,EIG),dim=-1)
 r=F.normalize(refs.to(device).float().view(w,k,nlayer,-1).permute(2,0,1,3).reshape(nlayer,w*k,EIG),dim=-1)
 v=(q@r.transpose(1,2)).view(nlayer,n,t,w,k).permute(0,1,3,4,2)
 maps=torch.stack([v[:2].mean(0),v[2:4].mean(0),v[4],v.mean(0)])
 mask=torch.arange(t,device=device)[None,:]>=length[:,None]
 maps.masked_fill_(mask[None,:,None,None,:],-2.)
 roads=F.max_pool1d(maps.flatten(0,2),5,1,2).view(4,n,w,k,t)
 u=torch.linspace(-.5,.5,k,device=device)
 outputs=[]
 for flow in [1,-1]:
  best=roads.new_full((4,n,w,t),-1.)
  for size in [7,12,17,23,30,39,51,67]:
   delta=(u*flow*size).round().long()
   ticks=torch.arange(t,device=device)[None,:]+delta[:,None]
   pick=ticks.clamp(0,t-1)
   ans=roads.gather(4,pick[None,None,None].expand(4,n,w,-1,-1))
   allowed=(ticks[None]>=0)&(ticks[None]<length[:,None,None])
   h=ans.masked_fill(~allowed[None,:,None],-.1).mean(3)
   best=torch.maximum(best,h)
  outputs.append(best.amax(-1))
 return torch.cat(outputs,0)
def check(data,p,device):
 words=wordlist(p);q=data['q'];hours=sum(data['seconds'])/3600.
 y=np.asarray([[w in r['ref'] for w in words] for r in dev_source(p)[1]])
 all_scores=[None]*len(q)
 for ii in range(0,len(q),5):
  inds=list(range(ii,min(len(q),ii+5)))
  scores=sliding([q[i] for i in inds],data['refs'],device).cpu().numpy()
  for j,k in enumerate(inds):all_scores[k]=scores[:,j]
 g=np.stack(all_scores,axis=1)
 assert np.isfinite(g).all()
 print('[METRICS]',p,g.shape)
 for j,w in enumerate(g):
  stats=report(y,w,hours,[])
  extra=[]
  if p=='cold':
   ix=np.array([t not in MASK and len(t)==2 for t in words])
   keep=y&ix[None];rank=(-w).argsort(1).argsort(1)+1
   i=words.index('柚子')
   extra=[int((rank[keep]==1).sum()),rank[y[:,i],i].tolist()]
  print('[RESULT]',p,j,stats['ap'],stats['top'],extra)
 dst=FOLDER/(p+'.'+device+'.npz')
 if not dst.exists():
  with open(dst,'xb') as f:np.savez(f,x=g,y=y)
def main():
 torch.set_num_threads(3)
 device=sys.argv[1]
 if device=='cuda':torch.cuda.set_per_process_memory_fraction(.33)
 net=Syllable(device=device);tic=time.monotonic()
 for p in sys.argv[2:]:
  z=archive(net,p)
  print('[ACQUIRED]',p,round(time.monotonic()-tic,2))
  check(z,p,device)
  print('[END]',p,round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
if __name__=='__main__':main()

