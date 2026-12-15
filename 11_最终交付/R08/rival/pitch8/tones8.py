"""Time-domain relative pitch cues. Original audio stays private. No lexicon is read."""
from pathlib import Path
import os,sys,time,hashlib,json,math
import numpy as np
from scipy import signal,fft
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
CORE=HERE.parents[1]/'core'
sys.path.insert(0,str(CORE))
SALT=888241
STEP=.01
SF=4000
FILTER=signal.butter(4,[57.,1320.],btype='bandpass',fs=16000.,output='sos')
HOP=40
LEN=200
MIN,MAX=10,65
def digest8(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save8(name,v):
    p=HERE/name
    b=(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as f:f.write(b)
    return digest8(p)
def st(hz):return 12*np.log2(np.maximum(hz,1)/100.)
def refined(y,ix):
    i=np.arange(len(ix))
    l,a,r=y[i,ix-1],y[i,ix],y[i,ix+1]
    cur=2*a-l-r
    return ix+np.clip(.5*(r-l)/np.maximum(1e-6,cur),-.5,.5)
def wave(x):
    """NCCF plus a secondary cumulative mean normalized difference check.
    The secondary score shares the same frame and filtering. It isn't an independent pitch truth.
    Frequencies reported in semitones relative to 100 Hz. Invalid positions are NaN.
    """
    z=signal.sosfiltfilt(FILTER,x)[::4]
    z=np.pad(z.astype(np.float32),LEN//2)
    frames=np.lib.stride_tricks.sliding_window_view(z,LEN)[::HOP]
    a=np.ascontiguousarray(frames-frames.mean(1,keepdims=True))
    f=fft.rfft(a,n=512,axis=-1,workers=1)
    ac=fft.irfft(f.real**2+f.imag**2,n=512,axis=-1,workers=1)[:,:MAX+2]
    mass=np.concatenate([np.zeros((len(a),1),dtype='f'),np.cumsum(a*a,1)],1)
    lag=np.arange(MAX+2)
    l=mass[:,LEN-lag];r=mass[:,-1,None]-mass[:,lag]
    rms=np.sqrt(mass[:,-1]/LEN)
    active=rms>max(1.e-4,.02*np.quantile(rms,.99))
    corr=np.clip(ac/np.sqrt(np.maximum(1e-15,l*r)),-1.,1.)
    def peaks(z):
        return (z>=np.roll(z,1,axis=1))&(z>np.roll(z,-1,axis=1))&(lag[None,:]>=MIN)&(lag[None,:]<=MAX)
    maxima=peaks(corr)
    high=np.where(maxima,corr,-1.).max(1,keepdims=True)
    can=maxima&(corr>=np.maximum(.56,.90*high))
    k=np.maximum(MIN,can.argmax(1))
    h=st(SF/refined(corr,k))
    idx=np.arange(len(k))
    quality=high[:,0]
    allow=can.any(1)&active
    # Remove isolated octave outliers, without filling invalid or unvoiced gaps.
    jump=(np.abs(h[1:-1]-h[:-2])>8)&(np.abs(h[1:-1]-h[2:])>8)&(np.abs(h[2:]-h[:-2])<2)&allow[:-2]&allow[2:]
    allow[1:-1]&=~jump
    h[~allow]=np.nan
    diff=np.maximum(0.,l+r-2*ac)
    cmnd=np.ones_like(diff)
    cmnd[:,1:]=diff[:,1:]*lag[None,1:]/np.maximum(1.e-12,np.cumsum(diff[:,1:],1))
    can2=peaks(-cmnd)&(cmnd<.28)
    j=np.maximum(MIN,can2.argmax(1))
    alt=st(SF/refined(-cmnd,j))
    alt[~(active&can2.any(1))]=np.nan
    return np.stack([h,alt,quality,rms],axis=1).astype('f')
def segment(track,a,b,which=0,center_bins=9):
    """Pitch samples and independent nuisance fields. Voiced observations only."""
    l=max(0,int(np.ceil(a/STEP)));r=min(len(track),1+int(np.floor(b/STEP)))
    t=track[l:r,which]
    ix=np.flatnonzero(np.isfinite(t))
    cover=len(ix)/max(1,len(t))
    if len(ix)<6 or cover<.38 or ix[-1]-ix[0]<5:return None
    good=np.flatnonzero(np.isfinite(track[:,which]))
    ctx=good[(good<l-3)|(good>r+3)]
    if len(ctx)<16:return None
    mid=np.median(track[ctx,which])
    pos=np.linspace(0,len(t)-1,center_bins)
    hz=np.interp(pos,ix,t[ix])
    h=np.median(hz)
    local=hz-h
    band=np.median(track[l:r,3])
    alllevel=np.median(track[ctx,3])
    return np.r_[local,h-mid,h,cover,np.log(max(1e-5,band)/max(1e-5,alllevel)),np.std(hz),np.median(track[l:r,2])].astype('f')
def tests():
    out={}
    sr=16000
    t=np.arange(int(1.5*sr))/sr
    rng=np.random.default_rng(SALT)
    for key,lo,hi,noisy in [('low',75,75,0),('middle',160,160,0),('high',320,320,0),
          ('rise',90,260,.08),('fall',270,88,.08),('silence',0,0,0),('noise',0,0,1)]:
        hz=np.linspace(lo,hi,len(t))
        theta=np.cumsum(hz)/sr*2.*np.pi
        y=(np.sin(theta)+.6*np.sin(theta*2)+.25*np.sin(theta*3)+noisy*rng.normal(size=len(t)))*.25
        a=wave(y)[4:-4];target=np.interp(4+np.arange(len(a)),np.arange(len(t))/160.,hz)
        def probe(k):
            valid=np.isfinite(a[:,k])
            err=np.abs(a[valid,k]-st(target[valid]))
            return dict(valid=int(valid.sum()),median=round(float(np.median(err)),5) if len(err) else None,
                        p95=round(float(np.quantile(err,.95)),5) if len(err) else None)
        out[key]=dict(n=len(a),main=probe(0),secondary=probe(1))
        if lo:
            assert out[key]['main']['valid']>len(a)*.95 and out[key]['main']['p95']<.4,(key,out[key])
        else:assert out[key]['main']['valid']<4
    print('[TEST]',out)
    print('[DONE]',save8('signal8.json',dict(source=digest8(Path(__file__)),stats=out)))
if __name__=='__main__':tests()
