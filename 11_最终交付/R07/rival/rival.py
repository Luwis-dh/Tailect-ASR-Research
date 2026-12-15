"""Audio-only word detector. Dictionary size and order are dynamic. No decoder, words, or transcript required."""
import numpy as np
from scipy.ndimage import uniform_filter1d

def calibrate(templates, background):
    """Run once per vocabulary update. Each input is unit-normalized, one query per row."""
    k=np.asarray(templates,dtype=np.float32)
    bg=np.asarray(background,dtype=np.float32) @ k.T
    mu=bg.mean(0)
    sd=bg.std(0).clip(.02,None)
    gram=k@k.T
    bg0=bg-mu
    cov=bg0.T@bg0/len(bg)
    def filt(shrink):
        # Matched filter for a target response profile across the vocabulary.
        # Ridge shrinkage protects near-synonymous or duplicate templates.
        p=np.linalg.solve(cov+np.eye(len(k))*cov.trace()/len(k)*shrink, (gram-mu).T)
        scale=(bg0@p).std(0).clip(1e-4,None)
        return (p/scale).astype(np.float32)
    return {"mean":mu,"sd":sd,"cut":np.quantile(bg,.999,axis=0).astype(np.float32),"gram":gram,
            "f1":filt(.05),"f2":filt(.5),"f3":filt(2.)}

def top_other(x):
    if x.shape[1]==1: return np.zeros_like(x)
    t=np.partition(x,-2,axis=1)
    return np.where(x==t[:,-1:],t[:,-2:-1],t[:,-1:])

def frame_features(s,bank):
    mu,sd,cut=bank["mean"],bank["sd"],bank["cut"]
    z=(s-mu)/sd
    z0=(s-cut)/sd
    w1=(s-mu)@bank["f1"]
    w2=(s-mu)@bank["f2"]
    w3=(s-mu)@bank["f3"]
    r=s-top_other(s)
    return dict(raw=s, norm=z, cut=z0, white1=w1, white2=w2, white3=w3,
                margin=r,rel=s+.4*r,cal=s+.05*z0,rel2=z-.5*top_other(z),mix=2*s+.15*w2+.3*r,
                blend=s+.08*w1+.1*r,rowz=s-s.mean(1,keepdims=True))

def aggregate(a,bank):
    ofs=a["offsets"]
    s=a["scores"]
    f=frame_features(s,bank)
    return {k:np.maximum.reduceat(v,ofs[:-1],axis=0) for k,v in f.items()}

def original_bank():
    import torch
    k,cut,sd=torch.load("R06/tutor64.pt",map_location="cpu",weights_only=True)["bank"]
    bg=torch.load("R06/cuebg.pt",map_location="cpu",weights_only=True)
    bank=calibrate(k.numpy(),bg.numpy())
    assert np.allclose(cut.numpy(),bank["cut"],atol=.001)
    return bank
