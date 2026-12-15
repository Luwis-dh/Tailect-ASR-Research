"""Fit shared scalar weights only on R06 learning data, excluding the bank's 64 target strings."""
from acoustic import *
from learn import fit,predict
from scipy.ndimage import uniform_filter1d
import torch
from torch.nn import functional as F
import sys
sys.path.insert(0,str(Path("R06").resolve()))

def keys(z):
    W=torch.load("R06/relate900.pt",weights_only=True,map_location="cpu")["net"]
    def linear(x,p):return F.linear(x,W[p+".weight"],W.get(p+".bias"))
    def norm(x,p):return F.layer_norm(x,(x.shape[-1],),W[p+".weight"],W[p+".bias"])
    x=torch.as_tensor(z).float()
    y=linear(F.gelu(norm(linear(x,"net.0"),"net.1")),"net.4")+linear(norm(x,"adapter.0"),"adapter.1")
    return F.normalize(y,dim=-1).numpy()

def training():
    g,x,s=train_data()
    solo=set(json.load(open("R06/solo.json")))
    rows=[i for i,r in enumerate(g) if r["kind"]!="word" and len(r["ref"])>=3]
    subset={w:[i for i in rows if w in g[i]["ref"]] for w in s if 2<=len(w)<=4}
    words=sorted(w for w,v in subset.items() if len(v))
    assert not solo.intersection(words)
    rng=np.random.default_rng(703)
    selected=sorted(set(i for w in words for i in rng.choice(subset[w],min(5,len(subset[w])),replace=False))|
            set(rng.choice(rows,350,replace=False)))
    y=np.array([[w in g[i]["ref"] for w in words] for i in selected])
    print("Non-target training corpus",y.shape,"positive",int(y.sum()),flush=True)
    # Foreground trimming by CTC speech activity. No reference segment is needed.
    clf=head()
    def clip(s):
        p=softmax(s.astype(np.float32)@clf[1].T+clf[2],axis=1)
        i=np.flatnonzero(p[:,0]<.75)
        return s[max(0,i[0]-3):i[-1]+4] if len(i) else s
    proto=keys(np.stack([clip(s[w]).astype(np.float32).mean(0) for w in words]))
    bg=torch.load("R06/cuebg.pt",weights_only=True,map_location="cpu").numpy()@proto.T
    cut=np.quantile(bg,.999,axis=0).astype(np.float32)
    sd=bg.std(0).clip(.02)
    v=[x[i] for i in selected]
    h=np.vstack(v)
    # Use R06 average pooling without peeking across sentence boundaries.
    pooled=np.vstack([uniform_filter1d(z.astype(np.float32),7,axis=0,mode="nearest") for z in v])
    score=keys(pooled)@proto.T
    a=dict(scores=score,cut=cut,sd=sd,offsets=np.cumsum([0]+list(map(len,v))),words=np.array(words))
    raw,rep=timed(a,h,clf)
    return rep,y

def train():
    torch.set_num_threads(2)
    f=Path("R07/rival/cached_train.npz")
    if not f.exists():
        d,y=training()
        np.savez(f,**d,y=y)
    else:
        d=dict(np.load(f))
        y=d.pop("y")
    models={}
    for name,columns in [
        ("base","loge raw"),("sat","ctc raw"),("local","ctc wt"),("norm","ctc wt relative"),
        ("time","ctc wt relative peak dur"),("all","loge ctc wt relative peak dur raw z")]:
        cols=columns.split()
        X=np.stack([d[k] for k in cols],axis=-1)
        m=fit(X.reshape(-1,X.shape[-1]),y.ravel(),C=.1)
        print(name,cols,m["w"].round(3),round(float(m["b"]),3))
        models[name]=dict(cols=cols,w=m["w"].tolist(),b=float(m["b"]))
    return models

def score_models(models,d):
    return {k:predict(np.stack([d[c] for c in m["cols"]],axis=-1),m) for k,m in models.items()}

if __name__=="__main__":
    from evaluate import DEV,truth,data,combine,compare,actions
    models=train()
    Path("R07/rival/fitted.json").write_text(json.dumps(models,indent=2))
    dev=[];refs=[]
    for p in DEV:
        d=dict(np.load(f"R07/rival/timing_{p}.npz"))
        dev.append(score_models(models,d))
        refs.append(truth(p,data(p)))
    sc,r=combine(dev,refs)
    compare(sc,r)
    for k,s in sc.items():
        print(k)
        for t in (-3.,-1.,0.,1.,2.):
            m=actions(s,r,t)
            print(t,m["hits"],m["miss_hit"],m["new_fp"],m["natural_hit"],m["natural_new_fp"])
