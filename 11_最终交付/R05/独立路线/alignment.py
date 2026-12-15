"""One exemplified sound per query. No text, metadata, decoder logits or recognizer hypotheses."""
import os
from pathlib import Path
import json, math, time, sys
import torch, numba
import numpy as np
import soundfile as sf
from scipy.special import logsumexp
HERE=Path(__file__).resolve().parent
PANEL=HERE.parent/'panel'
CACHE=Path('/dev/shm/r05')
LAYERS=(6,12,18,21,24)

def boundaries(x,T,split=False,margin=0):
    # Energy on 10ms steps. Do not assume absolute level.
    a=np.sqrt(np.mean(np.pad(x,(0,-len(x)%160)).reshape(-1,160)**2,axis=1))
    hi=np.quantile(a,.985)
    threshold=max(.000002,hi*.085,min(hi*.25,np.quantile(a,.2)*5))
    active=np.flatnonzero(a>=threshold)
    if len(active)<5:return [(0,T)]
    pieces=np.split(active,np.flatnonzero(np.diff(active)>18)+1)
    pieces=[p for p in pieces if len(p)>=5 or np.max(a[p])>=hi*.5]
    if not pieces:return [(0,T)]
    lo,up=pieces[0][0],pieces[-1][-1]
    whole=(lo,up)
    use=[whole]
    if split and (up-lo)>90:
        parts=[(k[0],k[-1]) for k in pieces if len(k)>=14]
        if len(parts)>=2:use+=parts
    ans=[]
    for l,h in use:
        i=max(0,int(l*.13)-margin)
        j=min(T,int((h+1)*.13+1)+margin)
        if j-i>=2:ans.append((i,j))
    return ans or [(0,T)]

def segments(xs,split,margin=0,parts=False):
    bounds=[];index=[]
    with (PANEL/f'{split}.queries.jsonl').open() as f:
        for k,(line,q) in enumerate(zip(f,xs,strict=True)):
            path=json.loads(line)['audio']
            a,sr=sf.read(path,dtype='float32')
            assert sr==16000 and a.ndim==1
            for a,b in boundaries(a,len(q),split=parts,margin=margin):
                bounds.append(q[a:b]);index.append(k)
    return bounds,np.array(index,dtype=np.int32)

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-5)

def at(x,layer):
    ix=LAYERS.index(layer)
    return np.concatenate([z[:,ix].float().numpy() for z in x],axis=0)

def transform(q,b,t,layer,mode):
    # q enrolled bank, b label-free speech calibration bank, t target frames.
    q,b,t=at(q,layer),at(b,layer),at(t,layer)
    mu=b.mean(0);sd=b.std(0).clip(.0001)
    if mode=='global':
        return tuple(unit(((x-mu)/sd).clip(-4,4)) for x in [q,b,t])
    if mode=='none':return tuple(unit(x) for x in (q,b,t))
    qq=unit(((q-q.mean(0))/sd).clip(-4,4))
    bb=unit(((b-mu)/sd).clip(-4,4))
    tt=unit(((t-mu)/sd).clip(-4,4))
    if mode.startswith('pca'):
        # Estimate only from calibration bank.
        vals,vec=np.linalg.eigh((bb.T@bb)/len(bb))
        power=float(mode[3:])
        w=vec*(np.maximum(vals,.0002)**(-power))
        return tuple(unit(x@w) for x in (qq,bb,tt))
    return qq,bb,tt

@numba.njit(cache=True)
def aligned(sim,qcuts,tcuts):
    # Return max mean emission over monotone paths. Each time step in target
    # may consume 1 to 3 query frames. A distinct baseline records the best peak.
    nq,nt=len(qcuts)-1,len(tcuts)-1
    out=np.empty((nt,nq,5),np.float32)
    for n in range(nt):
        left,right=tcuts[n],tcuts[n+1]
        w=right-left
        prev=np.empty(w,np.float32);one=prev.copy();two=prev.copy()
        ip=np.zeros(w,np.int32);i1=ip.copy();i2=ip.copy()
        for k in range(nq):
            lo,hi=qcuts[k],qcuts[k+1]
            h=hi-lo
            peak=-1e9
            for j in range(w):
                prev[j]=sim[lo,left+j]
                ip[j]=j
                peak=max(peak,prev[j])
            one[:]=prev[:];two[:]=prev[:];i1[:]=ip[:];i2[:]=ip[:]
            for i in range(1,h):
                for j in range(w-1,-1,-1):
                    y=sim[lo+i,left+j];peak=max(peak,y)
                    # Limit slowdowns to one skipped target frame, and speedups to 3.
                    new=-1e9;ix=j
                    if j>0:new=prev[j-1];ix=ip[j-1]
                    if j>1 and prev[j-2]-.03>new:new=prev[j-2]-.03;ix=ip[j-2]
                    alt=one[j]-.012;ia=i1[j]
                    if two[j]-.04>alt:alt=two[j]-.04;ia=i2[j]
                    two[j]=one[j]+y;i2[j]=i1[j]
                    one[j]=new+y;i1[j]=ix
                    if new>=alt:prev[j]=one[j];ip[j]=ix
                    else:prev[j]=alt+y;ip[j]=ia
            best=-1e9;aa=0;zz=1
            for j in range(w):
                value=prev[j]/h
                if value>best:best=value;aa=ip[j];zz=j+1
            # Degenerate shorter-than-query inputs have no plausible path.
            out[n,k,0]=max(-1.,best)
            out[n,k,1]=peak
            out[n,k,2]=aa
            out[n,k,3]=zz
            out[n,k,4]=(zz-aa)/h
    return out

def cuts(xs):return np.r_[0,np.cumsum([len(x) for x in xs])].astype(np.int32)

def engine(q,b,x,layers=(18,),mode='split',bias=0.,chunk=100):
    # Fixed bank corpus used only for background statistics; no query labels.
    assert len(q) and len(x) and len(b)
    qcuts=cuts(q)
    bg=[];mx=[];trans=[]
    for layer in layers:
        qq,bb,tt=transform(q,b,x,layer,mode)
        bg.append(qq@bb.T);trans.append((qq,tt))
    m=np.add.reduce(bg)/len(layers)
    def debias(s):
        if not bias:return s
        # Discount frames that are similar to many queries irrespective of content.
        t=logsumexp(s*18.,axis=0,keepdims=True)/18
        return (s-bias*(t-base)).astype(np.float32)
    if bias:base=(logsumexp(m*18.,axis=0)/18).mean()
    cal=aligned(debias(m),qcuts,cuts(b))
    tc=cuts(x)
    for j in range(0,len(x),chunk):
        k=min(len(x),j+chunk)
        a=[r@t[tc[j]:tc[k]].T for r,t in trans]
        z=debias(np.add.reduce(a)/len(a))
        mx.append(aligned(z,qcuts,tc[j:k+1]-tc[j]))
    return cal,np.concatenate(mx)

def collapse(z,index):
    a=np.full((len(z),index.max()+1),-np.inf,np.float32)
    np.maximum.at(a.T,index,z.T)
    return a

def scores(cal,t,idx,xb,xt,weight=.25):
    suffix={};cols=[cal,t]
    for name,j in [('path',0),('peak',1)]:
        c,x=[collapse(z[:,:,j],idx) for z in cols]
        suffix[name]=x
        # Center each enrolled query by its accidental matches to unrelated speech.
        mu=np.median(c,axis=0);sd=np.median(np.abs(c-mu),axis=0)*1.4826
        z=(x-mu)/(.5*sd+.5*np.median(sd)+1e-6)
        suffix[name+'z']=z
    suffix['mix']=suffix['pathz']*(1-weight)+suffix['peakz']*weight
    suffix['time']=suffix['mix']-.48*np.log(np.maximum(3,np.array([len(i) for i in xt]))[:,None]/np.median([len(i) for i in xb]))
    return suffix

def read(part,kind):return torch.load(CACHE/f'{part}.{kind}.pt',map_location='cpu',weights_only=True)
def background():return torch.load(CACHE/'bg.pt',map_location='cpu',weights_only=True)
def smoke():
    # Warped path should dominate an order-reversed copy and an unrelated longer segment.
    rng=np.random.default_rng(57)
    q=unit(rng.normal(size=(10,96)).astype(np.float32))
    noise=unit(rng.normal(size=(4,96)).astype(np.float32))
    x=[np.r_[noise,q[::-1],noise],np.r_[noise,q,noise],np.r_[noise,noise,noise,noise]]
    z=aligned(q@np.concatenate(x).T,cuts([q]),cuts(x))
    print(z[:,0])
    assert np.argmax(z[:,0,0])==1 and tuple(z[1,0,2:4])==(4,14)
    assert z[0,0,1]>.99 and z[0,0,0]<.6
    assert abs(z[1,0,0]-1)<1e-5
if __name__=='__main__':smoke()
