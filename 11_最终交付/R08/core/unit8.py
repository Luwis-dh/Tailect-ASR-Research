"""Independent view of speech *before* the CTC adapter. Only training audio fits the PCA.
The saved projection has a fixed eigenvector convention and is used for direct enrollment too.
"""
from native8 import *
from tapes8 import getfit,span
PCA=D/'acoustics8.pt'
PARTS=[1024,1024,1024,1024,2048]
TAPS=[8,12,16,22,'output']
DIM=128
def learn():
 torch.set_num_threads(4)
 tic=time.perf_counter()
 state,g,ix=getfit('hearB')
 # No filename information enters the representation. Sampling is independent of class or group.
 rng=np.random.default_rng(810725);rows_x=[]
 for part,allowed in ix:
  permit=set(allowed)
  for j,rows,p in qchunks(part):
   z=load(p,mmap=True);assert z['ids']==[a['id'] for a in rows]
   indicator=np.repeat(np.array([j+k in permit for k in range(len(rows))]),z['lengths'])
   sel=np.flatnonzero(indicator&(rng.random(len(indicator))<.037))
   rows_x.append(z['x'][torch.from_numpy(sel)])
 X=torch.cat(rows_x)
 assert X.size(1)==6144 and len(X)>50000
 print('[UNSUPERVISED]',len(X),len(g),round(time.perf_counter()-tic,1))
 params=[];coverage=[]
 for i,x in enumerate(X.split(PARTS,-1)):
  v=x.float().mul_(1./16)
  center=v.double().mean(0).float()
  v-=center
  cov=(v.T@v).double()/len(v)
  eig,ev=torch.linalg.eigh((cov+cov.T)*.5)
  lam=eig[-DIM:].flip(0)
  ev=ev[:,-DIM:].flip(1)
  sign=ev[ev.abs().argmax(0),torch.arange(DIM)].sign()
  rot=ev*sign[None,:]/(lam+lam.median()*.02).sqrt()
  coverage.append(float(lam.sum()/eig.sum()))
  params.append(dict(center=center,w=rot.float(),sigma=lam.float()))
  print('[PROJECTION]',TAPS[i],len(v),round(coverage[-1],4),round(time.perf_counter()-tic,2))
 assert not PCA.exists()
 save(dict(ids=state['ids_sha'],taps=TAPS,dim=DIM,fraction=.037,n=len(X),seed=810725,
     parts=PARTS,params=params,coverage=coverage,version='U8-1'),PCA)
 print('[DONE]',digest(PCA),PCA.stat().st_size)
class Project:
 def __init__(self,path=PCA,device='cuda'):
  obj=load(path);self.sha=digest(path)
  assert obj['version']=='U8-1' and obj['parts']==PARTS and obj['dim']==DIM
  self.mean=[x['center'].to(device) for x in obj['params']]
  self.weight=[x['w'].to(device) for x in obj['params']]
  self.keys=obj['ids']
 def __call__(self,q):
  assert q.dtype==torch.int8 and q.shape[-1]==6144
  # Clip infrequent extreme coordinate outliers. Each tap gets equal norm.
  taps=[]
  for z,u,w in zip(q.split(PARTS,-1),self.mean,self.weight):
   t=(z.float().mul_(1./16)-u)@w
   taps.append(F.normalize(t,dim=-1)*math.sqrt(DIM))
  return (torch.cat(taps,-1)*24.).round().clamp_(-127,127).to(torch.int8)
if __name__=='__main__':learn()

