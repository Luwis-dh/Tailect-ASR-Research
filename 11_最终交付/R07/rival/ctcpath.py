"""Query bank spotting via CTC suffix dynamic programming. No transcript extraction."""
import numpy as np
from scipy.special import softmax

def head():
    import torch
    m=torch.load("R06/ctc7.pt",weights_only=True,map_location="cpu")
    return m["chars"],m["head"]["weight"].numpy(),m["head"]["bias"].numpy()

def encode(words,chars):
    table={c:i for i,c in enumerate(chars)}
    assert all(words)
    return [np.array([table[c] for c in w],dtype=int) for w in words]

def cprobs(h,tokens,clf,temp=1.):
    """Build normalized posteriors only for target characters plus blank."""
    _,W,b=clf
    cols=np.unique(np.concatenate([[0]]+tokens))
    out=np.empty((len(h),len(cols)),np.float32)
    for i in range(0,len(h),1024):
        z=h[i:i+1024].astype(np.float32)@W.T+b
        if temp!=1.: z/=temp
        out[i:i+len(z)]=softmax(z,axis=1)[:,cols]
    return out,[np.searchsorted(cols,tok) for tok in tokens]

def ctcpath(p,offsets,tokens):
    """Expected counts by end frame. Prefix is unrestricted, repeated chars require blank.
    With independent CTC frame draws this counts every occurrence, including overlaps.
    """
    out=np.zeros((len(p),len(tokens)),dtype=np.float32)
    n=np.diff(offsets)
    assert min(n)>0 and offsets[0]==0 and offsets[-1]==len(p)
    # Batch by word length and segment size; ignore padding after recurrence.
    for l in sorted(set(map(len,tokens))):
        col=np.array([i for i,x in enumerate(tokens) if len(x)==l],dtype=int)
        token=np.stack([tokens[i] for i in col])
        allowed=(token[:,1:]!=token[:,:-1])
        order=np.argsort(n)
        for j in range(0,len(n),192):
            rows=order[j:j+192]
            tmax=n[rows].max()
            ix=offsets[rows,None]+np.minimum(n[rows,None]-1,np.arange(tmax))
            vals=p[ix.T]
            u=np.zeros((len(rows),len(col),l),dtype=p.dtype)
            v=np.zeros_like(u)
            go=np.ones_like(u)
            for step,probs in enumerate(vals):
                emit=probs[:,token]
                go[:,:,1:]=v[:,:,:-1]+allowed*u[:,:,:-1]
                score=go[:,:,-1]*emit[:,:,-1]
                valid=(n[rows]>step)
                out[ix[valid,step,None],col[None,:]]=score[valid]
                v=(u+v)*probs[:,0,None,None]
                u=(go+u)*emit
                go[:,:,0]=1.-emit[:,:,0]
    return out

def hidden(part,a):
    z=dict(np.load(f"/dev/shm/r07/{part}_ctc.npz",allow_pickle=False))
    assert np.array_equal(a["offsets"],z["offsets"])
    assert np.array_equal(a["ids"],z["ids"])
    return z["h"]

def path(h,ofs,words,clf,temp=1.):
    cols=encode(words,clf[0])
    p,tok=cprobs(h,cols,clf,temp)
    return ctcpath(p,ofs,tok)
    
def evidence(a,h,clf,temp=1.):
    from scipy.ndimage import maximum_filter1d
    words=a["words"].tolist()
    ofs=a["offsets"]
    q=path(h,ofs,words,clf,temp)
    s=a["scores"]
    ds=(s-a["cut"])/a["sd"]
    def neighborhood(v):
        return np.vstack([maximum_filter1d(v[i:j],size=8,axis=0,origin=2,mode="nearest") for i,j in zip(ofs[:-1],ofs[1:])])
    raw=neighborhood(s)
    rel=neighborhood(ds)
    def sumlog(x):return np.log(np.add.reduceat(x,ofs[:-1],axis=0).clip(min=1e-37))
    def avg(x):return np.maximum.reduceat(x,ofs[:-1],axis=0)
    L=np.array(list(map(len,words)))
    ctc=sumlog(q)
    return dict(ctc=ctc,avg=ctc/L,
                raw=avg(s),broad=.8*ctc+4*avg(s),rel=sumlog(q*np.exp(rel)),
                mix=sumlog(q*np.exp(8*raw+rel)),weak=sumlog(q*np.exp(4*raw+.45*rel)),
                strong=sumlog(q*np.exp(15*raw+2*rel)))

def checkdp():
    from itertools import product
    rng=np.random.default_rng(908)
    p=softmax(rng.normal(size=(9,3)),axis=1)
    toks=[np.array([1]),np.array([1,1]),np.array([1,2]),np.array([1,2,1])]
    q=ctcpath(p,np.array([0,5,9]),toks)
    for start,end in ((0,5),(5,9)):
        x=np.zeros((end-start,len(toks)))
        for seq in product(range(3),repeat=end-start):
            prob=np.prod(p[np.arange(start,end),seq])
            s=[]
            for j,c in enumerate(seq):
                if c and (j==0 or c!=seq[j-1]):
                    s.append(c)
                    for i,w in enumerate(toks):
                        if s[-len(w):]==w.tolist():x[j,i]+=prob
        np.testing.assert_allclose(x,q[start:end],atol=1e-6)
    print("exact path enumeration passed")

if __name__=="__main__":
    from evaluate import DEV,data,truth,combine,compare,actions
    checkdp()
    clf=head()
    for temp in (1.,.75,1.35):
        dev=[];refs=[]
        for part in DEV:
            a=data(part);h=hidden(part,a)
            dev.append(evidence(a,h,clf,temp))
            refs.append(truth(part,a))
        sc,ref=combine(dev,refs)
        print("temp",temp)
        compare(sc,ref)
        if temp==1.:
            for t in (-5,-3,-1.5,-.7,-.2,-.05):
                print(t,actions(sc["ctc"],ref,t))
