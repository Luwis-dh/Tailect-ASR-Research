"""Create deterministic acoustic contexts around one word. GPU invocation is reserved to project lead.
No background transcripts in recognition, no generated waveforms written to storage."""
from pathlib import Path
import os,sys,math,time,json
from scipy.signal import resample_poly
import numpy as np
import torch
import soundfile as sf
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
CFG=[(1.,1.),(1.,1.),(1.,1.20),(1.,1.40),(1.13,1.06),(1.23,1.04),(.91,1.31),(.96,1.08)]
def bounds(x):
    a=np.sqrt(np.mean(np.pad(x,(0,-len(x)%160)).reshape(-1,160)**2,axis=1))
    hi=np.quantile(a,.985)
    threshold=max(.000002,hi*.085,min(hi*.25,np.quantile(a,.2)*5))
    active=np.flatnonzero(a>=threshold)
    if len(active)<5:return (0,len(x))
    pieces=np.split(active,np.flatnonzero(np.diff(active)>18)+1)
    pieces=[p for p in pieces if len(p)>=5 or np.max(a[p])>=hi*.5]
    if not pieces:return (0,len(x))
    return max(0,(int(pieces[0][0])-2)*160), min(len(x),(int(pieces[-1][-1])+3)*160)

def compress(x,rate):
    # WSOLA. Search ±12 ms for a coherent overlap on 40 ms segments.
    if abs(rate-1.)<.001 or len(x)<1600:return x
    n=round(len(x)/rate)
    step=320;lim=192
    ramp=np.hanning(2*step)[:step].astype('float32')
    y=np.zeros(n+2*step,dtype='float32');y[:2*step]=x[:2*step]
    for t in range(step,n,step):
        pos=round(t*rate)
        start,end=max(0,pos-lim),min(len(x)-2*step,pos+lim)
        if end<=start:break
        z=x[start:end+step]
        corr=np.correlate(z,y[t:t+step],mode='valid')
        ss=np.r_[0.,np.cumsum(z.astype(np.float64)**2)]
        corr/=np.sqrt(ss[step:]-ss[:-step]+1.e-7)
        j=start+int(corr.argmax())
        y[t:t+step]=y[t:t+step]*(1-ramp)+ramp*x[j:j+step]
        y[t+step:t+2*step]=x[j+step:j+2*step]
    # Keep final coda rather than padding artificial silence.
    if n>step*2:y[n-step:n]=y[n-step:n]*(1-ramp)+ramp*x[-step:]
    return y[:n]
def crop(t,rng):
    a,b=bounds(t)
    if b-a<1600:return t
    n=min(b-a,int(rng.integers(18000,42500)))
    start=int(rng.integers(a,b-n+1))
    return t[start:start+n]
def gain(z):
    normalized=z*(.045/max(float(np.sqrt(np.mean(z*z))),.001))
    k=min(200,len(z)//4)
    ramp=np.linspace(0,1,k,dtype='float32')
    normalized[:k]*=ramp; normalized[-k:]*=ramp[::-1]
    return normalized
def make(x,p,q,rng,i):
    pitch,speed=CFG[i]
    a,b=bounds(x)
    key=x[a:b].copy()
    if pitch!=1:key=resample_poly(key,100,round(100*pitch))
    key=gain(compress(key,speed))
    prefix=gain(crop(p,rng))
    suffix=gain(crop(q,rng))
    gap1=int(rng.integers(0,250 if i else 2400));gap2=int(rng.integers(0,250 if i else 2400))
    left=len(prefix)+gap1;right=left+len(key)
    audio=np.r_[prefix,np.zeros(gap1,np.float32),key,np.zeros(gap2,np.float32),suffix].astype(np.float32)
    audio/=max(1.,float(np.abs(audio).max()*1.02))
    return audio,(left,right)
def main(part):
    from base import backbone,encode,selected,CACHE,save
    assert part in ('dev','lock','mine')
    src,bg,_=selected()
    def get(p):
        x,s=sf.read(p,dtype='float32');assert s==16000 and x.ndim==1
        return x
    backgrounds=[get(src[i][0]) for i in bg]
    file=ROOT/'mine/queries.jsonl' if part=='mine' else ROOT/'panel'/f'{part}.queries.jsonl'
    paths=[json.loads(l)['audio'] for l in open(file)]
    out=[];audit=[]
    start=time.time()
    w=backbone()
    print('[START]',part,len(paths),len(bg),len(CFG))
    for j in range(0,len(paths),4):
        xs=[];pos=[]
        for k,path in enumerate(paths[j:j+4],j):
            x=get(path)
            rng=np.random.default_rng(684582+k)
            for i in range(len(CFG)):
                p,q=map(int,rng.choice(len(bg),size=2,replace=False))
                a,(lo,hi)=make(x,backgrounds[p],backgrounds[q],rng,i)
                pos.append((lo,hi));xs.append(a)
                audit.append((k,i,bg[p],bg[q],lo,hi,len(a)))
        feat=encode(w,xs)
        for (lo,hi),y in zip(pos,feat,strict=True):
            # Qwen3-ASR emits 13 frames per whole second with 8-mel-frame spacing.
            i=lo//16000*13+(lo%16000)//1280
            n=hi//16000*13+math.ceil((hi%16000)/1280)
            out.append(y[i:n].clone())
        if j%16==0:print('[PROGRESS]',len(out),round(time.time()-start,2))
    assert len(out)==len(paths)*len(CFG) and all(len(t)>0 for t in out)
    save(out,CACHE/f'{part}.altbridge.pt')
    (HERE/f'{part}.bridge.json').write_text(json.dumps(dict(config=CFG,records=audit)))
    print('[DONE]',part,len(out),round(time.time()-start,2))
if __name__=='__main__':main(sys.argv[1])
