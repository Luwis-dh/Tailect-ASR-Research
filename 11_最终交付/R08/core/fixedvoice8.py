"""Find an active region relative to an interior acoustic anchor; ignore external digital silence.
All modes preserve input sampling rate, pitch, speed and the selected natural speech samples.
"""
import numpy as np
def center(x):
 x=np.asarray(x,dtype=np.float32)
 assert x.ndim==1 and np.isfinite(x).all()
 if not len(x) or np.max(np.abs(x))<=1.e-5:raise ValueError('没有可定位的示范声音')
 # Align 10 ms energy measurements to the strongest absolute sample.
 # End windows always have a zero halo, including when the utterance is at the file boundary.
 k=int(np.argmax(np.abs(x)))
 m=160;halo=2400;left=halo+(-k+m//2)%m
 right=halo+(-(left+len(x)+halo))%m
 v=np.pad(x,(left,right))
 rms=np.sqrt(np.mean(v.reshape(-1,m).astype('float64')**2,axis=1))
 keep=rms>max(.00048,.052*float(rms.max()))
 if not keep.any():raise ValueError('音量过小')
 # With an impulsive outlier, an isolated leading/transient frame is weak evidence of speech.
 count=np.convolve(keep.astype('int16'),[1,1,1,1,1],'same')
 u=np.flatnonzero(keep&(count>=2))
 if not len(u):u=np.flatnonzero(keep)
 a=int(u[0]*m-640);b=int((u[-1]+1)*m+800)
 assert 0<a<b<len(v)
 body=v[a:b]
 # Preserve valid, quiet margins on both sides. Tiny digital idle values alone contribute zero.
 clip=body.copy()
 active=np.flatnonzero(abs(clip)>max(2/32768.,float(np.max(abs(clip)))*.0001))
 if not len(active):raise ValueError('没有可定位的示范声音')
 clip[:active[0]]=0;clip[active[-1]+1:]=0
 return clip
def pad(x,pre=1920,after=2240):
 v=center(x)
 y=np.pad(v,(pre,after))
 return y,pre,len(v)+pre
def check():
 seed=np.random.default_rng(1729)
 for n in [1600,3200,3563,7002,16000,19999,33516,160000]:
  for typ in range(10):
   a=seed.normal(size=n).astype('float32');m=seed.integers(0,n//4)
   a[:m]=0
   a[-max(1,n//8):]=0
   a[abs(a)<.4]=0
   x=(a*seed.uniform(.01,.2)).astype('float32')
   l,r=seed.integers(0,20001,2)
   v=pad(x);z=pad(np.pad(x,(l,r)))
   assert np.array_equal(v[0],z[0]) and v[1:]==z[1:]
 print('[SIMULATED] 80 pairs distinguish no digital padding')
if __name__=='__main__':check()

