"""PCA fitting and spot checks for a second front end with different training history.
No new query or reference banks are opened. Use only the exact clean-list waveforms.
"""
from syllable8 import Syllable,EIG,PROJ,TAPS,REV,R,D,sha,engine,torch,math,np,time
from tapes8 import getfit,fitdata,save
from concurrent.futures import ThreadPoolExecutor
import random,sys
def range8(x,limit=19,cap=94):
 pick=[];cost=0
 for j,v in sorted(enumerate(x),key=lambda e:len(e[1])):
  if pick and (len(pick)>=limit or (len(pick)+1)*len(v)>16000*cap):
   yield pick;pick=[];cost=0
  pick.append(j)
 if pick:yield pick
@torch.inference_mode()
def compare(mod,x):
 vals=mod.raw(x)
 plain=[mod.raw([q],plain=True)[0] for q in x]
 errs=[]
 for v,w in zip(vals,plain):
  assert v.shape==w.shape
  err=1.-torch.nn.functional.cosine_similarity(v.float(),w.float()).mean()
  errs.append(float(err))
 print('[SINGLE / MIXED]',len(errs),max(errs),np.mean(errs))
 assert max(errs)<.015
 return errs
@torch.inference_mode()
def fit(size=1640,device='cuda'):
 assert not PROJ.exists()
 tic=time.monotonic()
 state,g,ix=getfit('hearB')
 rng=random.Random(883001)
 indices=rng.sample([i for i,r in enumerate(g) if r['kind']!='phone'],size)
 with ThreadPoolExecutor(4) as pool:
  waves=list(pool.map(engine.read_audio,[g[j]['audio'] for j in indices]))
 mod=Syllable(project=False,device=device)
 errs=compare(mod,waves[:6])
 # One frame per 80 ms. Eigenspace fit excludes all independent challenges.
 chunks=[]
 for j,r in enumerate(range8(waves)):
  raw=mod.raw([waves[i] for i in r])
  z=torch.cat([x[rng.randrange(min(4,len(x)))::4] for x in raw])
  assert torch.isfinite(z).all()
  chunks.append(z.cpu().half())
  if j%25==0:print('[PCA]',j,len(r),round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
 x=torch.cat(chunks);del chunks
 assert x.shape[1]==5*768
 print('[SAMPLES]',x.size())
 layers=[];fit=[]
 for j,v in zip(TAPS,x.split(768,-1)):
  u=v.float();m=u.double().mean(0).float();u-=m
  cov=(u.T@u).double()/len(u)
  val,vec=torch.linalg.eigh((cov+cov.T)*.5)
  eig=val[-EIG:].flip(0);vec=vec[:,-EIG:].flip(1)
  sign=vec[vec.abs().argmax(0),torch.arange(EIG)].sign()
  v=vec*sign[None,:]/(eig+.055*eig.median()).sqrt()
  layers.append((m,v.float()));fit.append(float(eig.sum()/val.sum()))
 print('[VARIANCE]',fit)
 save(dict(layers=TAPS,size=EIG,model=REV,params=layers,ids=state['ids_sha'],seed=883001,rows=size,n=len(x),vr=fit,
   source=sha(R/'core/syllable8.py'),script=sha(__file__),single_errors=errs,device=device),PROJ)
 print('[READY]',sha(PROJ),round(time.monotonic()-tic,1))
if __name__=='__main__':
 torch.set_num_threads(3)
 if len(sys.argv)>1 and sys.argv[1]=='cpu':fit(device='cpu')
 else:
  torch.cuda.set_per_process_memory_fraction(.37)
  fit()

