"""CPU MFCC subsequence DTW, independent of ASR and R07. Only reference negatives in this file."""
from pool7 import *
from scipy import fft
import soundfile as sf
import numba,time
# Word boundaries as in R06/episode.py
def speech(y):
 a=np.sqrt(np.mean(np.pad(y,(0,-len(y)%320)).reshape(-1,320)**2,1))
 i=np.flatnonzero(a>max(a.max()*.07,.0005))
 return y[max(0,i[0]*320-640):min(len(y),i[-1]*320+960)] if len(i) else y
def mel(n=36):
 f=np.arange(257)*16000/512
 p=np.geomspace(700+80,700+7600,n+2)-700
 return np.array([np.maximum(0,np.minimum((f-a)/(b-a),(c-f)/(c-b))) for a,b,c in zip(p,p[1:],p[2:])],dtype='f')
B=mel()
def feature(path,word=False):
 y,s=sf.read(path,dtype='float32')
 assert y.ndim==1 and s==16000
 if word:y=speech(y)
 y=y/(y.std()+1e-7)
 y=np.r_[y[0:1],y[1:]-.965*y[:-1]]
 x=np.lib.stride_tricks.sliding_window_view(y,480)[::320]
 x=abs(fft.rfft(x*np.hanning(480).astype('f'),n=512))**2
 b=np.log(x@B.T+1e-3)
 z=fft.dct(b,norm='ortho')[:,1:15]
 z-=z.mean(0)
 dx=np.pad(z,((1,1),(0,0)),mode='edge')
 z=np.column_stack((z,.55*(dx[2:]-dx[:-2])))
 z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-5)
 return np.ascontiguousarray(z,dtype='f')
@numba.njit(cache=False)
def search(sim,ptr):
 # Consecutive paths with slope between 1/2 and 2; normalize by the query length.
 n=sim.shape[1]
 cost=np.zeros((3,n),np.float32)
 left=np.zeros((3,n),np.int32)
 out=np.zeros((len(ptr)-1,3),np.float32)
 for w in range(len(ptr)-1):
  a=ptr[w]
  for j in range(n):
   cost[0,j]=sim[a,j]
   left[0,j]=j
  for i in range(1,ptr[w+1]-a):
   r=i%3; prev=(r+2)%3; earlier=(r+1)%3
   cost[r,0]=-1e6
   for j in range(1,n):
    best=cost[prev,j-1]+sim[a+i,j]
    time0=left[prev,j-1]
    if j>=2:
     alt=cost[prev,j-2]+.5*(sim[a+i,j-1]+sim[a+i,j])
     if alt>best:
      best=alt;time0=left[prev,j-2]
    if i>=2:
     alt=cost[earlier,j-1]+sim[a+i-1,j]+sim[a+i,j]
     if alt>best:
      best=alt;time0=left[earlier,j-1]
    cost[r,j]=best
    left[r,j]=time0
  r=(ptr[w+1]-a-1)%3
  j=np.argmax(cost[r])
  out[w,0]=cost[r,j]/(ptr[w+1]-a)
  out[w,1]=left[r,j]
  out[w,2]=j
 return out
def run():
 env=setup7()
 m=env['m'];g=env['g']
 audio,_,_=vocab()
 audio.update({offset+i:r['audio'] for i,r in enumerate(rows(Path('../tiantai_ready_1214/validation.jsonl')),1)})
 vocab64={x['ref']:x['audio'] for x in rows(P.parent/'learn.jsonl') if x['kind']=='word' and x['ref'] in SOLO}
 assert set(vocab64)==SOLO
 w=sorted(vocab64);q=[feature(vocab64[k],True) for k in w]
 Q=np.vstack(q)
 ptr=np.cumsum([0]+[len(x) for x in q])
 print('reference lengths',min(np.diff(ptr)),max(np.diff(ptr)),Q.shape,flush=True)
 cand=[];by=Counter();text=set();pcm=set()
 for i in sorted(env['pools']['fresh']+env['pools']['seen'],key=lambda i:h('ac7'+str(i))):
  _,s,d,p,t,*_=m[i]
  k='other' if s!='magic' else env['tier'][i]
  if d>16 or by[k]>={'other':700,'fresh':2200,'seen':1100}[k] or p in pcm or t in text:continue
  if any(present(t,z,True) for z in SOLO):continue
  cand.append(i);by[k]+=1;text.add(t);pcm.add(p)
 print('searched',len(cand),by,flush=True)
 raw=[];tic=time.time()
 for j,i in enumerate(cand):
  x=feature(audio[i])
  raw.append(search(Q@x.T,ptr))
  if j%500==0:print('scan',j,round(time.time()-tic,1),flush=True)
 score=np.stack(raw)
 assert np.isfinite(score).all()
 neg={}
 for rank in range(5):
  for k in sorted(range(len(w)),key=lambda k:h('accall'+w[k]+str(rank))):
   for row in np.argsort(-score[:,k,0],kind='stable'):
    idx=cand[row]
    if idx in neg:continue
    v,a,b=score[row,k]
    neg[idx]=dict(word=w[k],rank=rank+1,similarity=round(float(v),5),a=round(float(a)*.02,3),b=round(float(b)*.02+.03,3))
    break
 assert len(neg)==320
 json7('match7.private.json',dict(total=len(cand),pool=by,candidates_sha=h(cand),picked=neg))
 print('selected',len(neg),Counter(m[i][1] for i in neg),sha(D/'match7.private.json'))
if __name__=='__main__':run()
