"""Transparent signal checks; no classifier outputs used for filtering."""
import hashlib
import numpy as np
import soundfile as sf
from scipy.signal import correlate
def sound(path,pcm):
    x,s=sf.read(path,dtype='float32',always_2d=True)
    assert s==16000 and x.shape[1]==1 and np.all(np.isfinite(x))
    assert hashlib.sha256(str((s,x.shape)).encode()+x.tobytes()).hexdigest()==pcm
    return x[:,0]
def compare(x,y):
    x=x.astype(float)-x.mean();y=y.astype(float)-y.mean()
    return float(np.abs(correlate(x,y,method='fft')).max()/max(np.linalg.norm(x)*np.linalg.norm(y),1.e-12))
def audit(x):
    x=np.asarray(x,dtype=np.float32)
    y=x-x.mean()
    rms=np.sqrt(np.mean(np.pad(x,(0,-len(x)%320)).reshape(-1,320)**2,1))
    peak=np.max(np.abs(y));active=np.flatnonzero(rms>max(rms.max()*.07,.0005))
    quiet=peak<.01 or np.sqrt(np.mean(y*y))<.001
    density=(rms>max(rms.max()*.08,.002)).sum()
    clip=float(np.mean(np.abs(x)>.995))
    stationary=False
    if len(x)>=16000:
        frames=x[:len(x)//400*400].reshape(-1,400)
        energy=np.mean(frames**2,axis=1)
        if energy.min()>=1.e-9 and energy.max()<=1.9*energy.min():
            bins=np.abs(np.fft.rfft(frames,axis=1))[:,1:]
            stationary=bool(np.median(np.exp(np.log(bins+1.e-9).mean(axis=1))/np.maximum(1.e-10,bins.mean(axis=1)))>.81)
    duration=len(x)/16000
    span=(min(len(x),int(active[-1])*320+960)-max(0,int(active[0])*320-640))/16000 if len(active) else 0.
    ok=.2<=duration<=10 and not quiet and not stationary and clip<=.01 and density>=6 and span>=.08
    return dict(seconds=duration,active_frames=int(density),peak=round(float(peak),6),clip=round(clip,7),stationary=stationary,span=span,eligible=bool(ok))
