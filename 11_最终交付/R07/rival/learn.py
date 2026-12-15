"""Cross-validation doubly held out by word and utterance set. V5.1 text is used only to score misses."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
from rival import frame_features, original_bank

def feats(s,offs,bank):
    """All words and all utterances, no hints about presence, word index, or caller transcript."""
    F=frame_features(s,bank)
    gram=bank["gram"]
    # Matching evidence in other words should agree with the learned template's confusion profile.
    # Decompose uniform/max rival, profile-aligned energy and unexpected energy.
    grp=gram-np.diag(np.diag(gram))
    mu=bank["mean"]
    center=s-mu
    covector=(grp-mu[:,None])*(1.-np.eye(len(mu)))
    proj=(center@covector)/(1e-3+np.square(covector).sum(0))**.5
    residual=(np.square(center).sum(1,keepdims=True)-np.square(center)-np.square(proj)).clip(0,None)**.5
    F["proj"]=proj
    F["dist"]=residual
    out=[]
    for lo,hi in zip(offs[:-1],offs[1:]):
        x=s[lo:hi];t,k=x.shape
        p=x.argmax(0)
        col=np.arange(k)
        peak=x[p,col]
        def value(d):
            return x[(p+d).clip(0,t-1),col]
        def width(w):
            return uniform_filter1d(x,size=w,axis=0,mode="nearest")[p,col]
        # Top rival 0-3 frames away from peak.
        rivals=np.maximum.reduce([x[(p+j).clip(0,t-1)] for j in range(-3,4)])
        np.fill_diagonal(rivals,-2)
        maxother=np.maximum(rivals.max(1),0)
        common=grp[col,rivals.argmax(1)]
        out.append(dict(
            raw=peak,
            cut=F["cut"][lo:hi][p,col],
            white=F["white1"][lo:hi][p,col],
            margin=F["margin"][lo:hi][p,col],
            width3=width(3)-peak,width7=width(7)-peak,width13=width(13)-peak,
            asym3=abs(value(-3)-value(3)),
            valley=np.minimum(peak-value(-5),peak-value(5)),
            dur=np.full(k,np.log(t)),
            edge=np.minimum(p,t-1-p).clip(0,5)/5,
            diff=peak-x.mean(0),
            spread=x.std(0),
            z=F["norm"][lo:hi][p,col],
            margin3=peak-maxother,agreement=peak-maxother*common,
            unpred=maxother-peak*common,
            diffuse=F["dist"][lo:hi][p,col],proj=proj[lo:hi][p,col],
            proj_delta=peak-proj[lo:hi][p,col],
            max_wh=F["white1"][lo:hi].max(0),
            max_marg=F["margin"][lo:hi].max(0),
            wide=uniform_filter1d(x,size=5,axis=0,mode="nearest").max(0)))
    return {k:np.stack([q[k] for q in out]) for k in out[0]}

def fit(x,y,weight=None,C=.1):
    mu=x.mean(0)
    sd=x.std(0).clip(1e-5,None)
    model=LogisticRegression(C=C,max_iter=1000).fit((x-mu)/sd,y,sample_weight=weight)
    w=model.coef_[0]/sd
    b=model.intercept_[0]-mu@w
    return dict(w=w,b=b)

def predict(x,model):
    return x@model["w"]+model["b"]

def holdout(xs,refs,fitfun=fit,split=True):
    # Train only on the complementary speaker/source split and the complementary vocabulary.
    n=xs[0].shape[1]
    folds=4 if split else 1
    order=np.random.default_rng(7007).permutation(n)%folds
    out=[]
    for i in range(2):
        x=xs[1-i]
        y,take,other,*_=refs[1-i]
        pred=np.full(xs[i].shape[:2],np.nan)
        for f in range(folds):
            valid=(y | other) & ((order!=f)[None,:] if split else True)
            model=fitfun(x[valid],y[valid])
            pred[:,order==f]=predict(xs[i][:,order==f],model)
        assert np.isfinite(pred).all()
        out.append(pred)
    return np.vstack(out)

def baselines(dev):
    return {k: np.vstack([d[k] for d in dev]) for k in ["raw","cut","white","margin","wide","max_wh","max_marg"]}

def matrix(dev,cols):
    return [np.stack([d[k] for k in cols.split()],axis=-1) for d in dev]

def run():
    from evaluate import DEV,data,truth,combine,compare,actions
    bank=original_bank()
    dev=[];refs=[]
    for part in DEV:
        a=data(part)
        dev.append(feats(a["scores"],a["offsets"],bank))
        refs.append(truth(part,a))
    _,ref=combine(dev,refs)
    sc=baselines(dev)
    for name,cols in [
        ("ab","raw cut"),("abd","raw cut dur"),("abc","raw cut margin white"),
        ("shape","raw cut width3 width7 width13 dur edge"),
        ("peak","raw cut wide dur width3 margin margin3 white"),
        ("profile","raw cut dur diffuse proj margin3 unpred"),
        ("all"," ".join(dev[0]))]:
        xs=matrix(dev,cols)
        for C in (.01,.1):
            sc[f"{name}{C}"]=holdout(xs,refs,fitfun=lambda x,y:fit(x,y,C=C))
        sc[f"{name}same"]=holdout(xs,refs,split=False)
    compare(sc,ref)
    for k in ("ab0.1","peak0.1","all0.1"):
        for t in (-3.,-2.,-1.,0.,1.):
            print(k,t,actions(sc[k],ref,t))

if __name__=="__main__":
    run()
