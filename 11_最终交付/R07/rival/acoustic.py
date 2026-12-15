"""Unprompted CTC keyword verification with known character paths and anonymous exemplars."""
from ctcpath import *
from pathlib import Path
import json

def train_data():
    a=dict(np.load("/dev/shm/r07/learn_ctc.npz",allow_pickle=False))
    g=[r for r in map(json.loads,open("R06/learn.jsonl")) if r["id"] not in (93063,98279,82597)]
    assert a["ids"].tolist()==[str(r["id"]) for r in g]
    slices=[a["h"][i:j] for i,j in zip(a["offsets"][:-1],a["offsets"][1:])]
    supports={r["ref"]:v for r,v in zip(g,slices) if r["kind"]=="word" and len(r["ref"])>1}
    return g,slices,supports

def exemplar_paths(supports,clf):
    """Each hidden support segment produces one token path plus soft alternatives.
    No enrollment text, target ID, word length, or known occurrence time used.
    """
    _,W,b=clf
    out=[]
    for s in supports:
        p=softmax(s.astype(np.float32)@W.T+b,axis=1)
        # Find stable nonblank peaks and choose latent units plus secondary explanations.
        best=p[:,1:].max(1)
        active=[]
        for j in np.argsort(-best):
            if active and (best[j]<.03 or len(active)>=5):break
            if all(abs(j-k)>1 for k in active):active.append(j)
        active.sort()
        z=p[active].copy()
        z[:,0]=0
        out.append(z)
    return out

def anonymous(h,ofs,queries,clf):
    # Construct up to five substitution paths per query based on support evidence.
    tok=[];prior=[];start=[]
    for q in queries:
        q=q/q.sum(1,keepdims=True).clip(1e-10,None)
        start.append(len(tok))
        token=q.argmax(1)
        tok.append(token)
        prior.append(1.)
        rank=np.argsort(-q,axis=1)
        alts=[]
        for j in range(len(q)):
            for c in rank[j,1:4]:
                prob=q[j,c]/max(1e-8,q[j,token[j]])
                if prob>.01:alts.append((prob,j,c))
        for prob,j,c in sorted(alts,reverse=True)[:4]:
            swapped=token.copy();swapped[j]=c
            tok.append(swapped)
            prior.append(prob)
    p,idx=cprobs(h,tok,clf)
    e=ctcpath(p,ofs,idx)
    total=np.add.reduceat(e,ofs[:-1],axis=0)
    weights=np.array(prior)**1.25
    soft=np.add.reduceat(total*weights[None,:],start,axis=1)/np.add.reduceat(weights,start)[None,:]
    return np.log(total[:,start].clip(1e-37)),np.log(soft.clip(1e-37))

def repeated(q,ofs,tok,p,words,raw):
    """A repeated spelling may denote a single spoken syllable.
    Require temporally coincident acoustic and character evidence.
    """
    from scipy.ndimage import maximum_filter1d
    same=[i for i,w in enumerate(words) if len(w)==2 and w[0]==w[1]]
    if not same:return q
    path=ctcpath(p,ofs,[tok[i][:1] for i in same])
    around=np.vstack([maximum_filter1d(raw[i:j,same],7,axis=0,mode="nearest") for i,j in zip(ofs[:-1],ofs[1:])])
    out=q.copy()
    out[:,same]=np.maximum(out[:,same],path/(1.+np.exp(20*(.50-around))))
    return out

def timed(a,h,clf):
    from scipy.ndimage import maximum_filter1d
    ofs=a["offsets"]
    words=a["words"].tolist()
    raw=a["scores"]
    z=(raw-a["cut"])/a["sd"]
    tokens=encode(words,clf[0])
    p,idx=cprobs(h,tokens,clf)
    path=ctcpath(p,ofs,idx)
    rep=repeated(path,ofs,idx,p,words,raw)
    def nearby(x):
        return np.vstack([maximum_filter1d(x[i:j],8,axis=0,origin=2,mode="nearest") for i,j in zip(ofs[:-1],ofs[1:])])
    s=nearby(raw)
    r=nearby(z)
    def mx(x):return np.maximum.reduceat(x,ofs[:-1],axis=0)
    def mass(x):return np.log(np.add.reduceat(x,ofs[:-1],axis=0).clip(min=1e-37))
    def feature(q):
        # Estimate where the path ended, and ask whether a raw template peak is nearby.
        e=mass(q)
        wt=mass(q*np.exp(5*s))-e
        norm=mass(q*np.exp(r))-e
        reg=mass(q*np.exp(9*s+1.4*r))-e
        duration=np.broadcast_to(np.log(np.diff(ofs))[:,None],e.shape)
        return dict(loge=e,ctc=np.clip(e,-12,0),raw=mx(raw),z=mx(z),
                    wt=wt,relative=norm,ext=reg,peak=np.log(mx(q).clip(1e-37))-e,dur=duration,
                    broad=.8*e+4*mx(raw),local=e+wt,active=e+reg)
    return feature(path),feature(rep)

if __name__=="__main__":
    from evaluate import *
    clf=head()
    _,_,supports=train_data()
    dev=[];refs=[]
    for part in DEV:
        a=data(part)
        h=hidden(part,a, )
        words=a["words"].tolist()
        queries=exemplar_paths([supports[w] for w in words],clf)
        print("support token count", np.bincount([len(q) for q in queries]),
              "exact",sum("".join(clf[0][x] for x in q.argmax(1))==w for q,w in zip(queries,words)))
        hard,soft=anonymous(h,a["offsets"],queries,clf)
        normal,repeat=timed(a,h,clf)
        dev.append(dict(raw=normal["raw"],hard=hard,soft=soft,weak=soft+5*normal["raw"],
                    norm=normal["broad"],local=normal["local"],rep=repeat["broad"],rep_local=repeat["local"]))
        refs.append(truth(part,a))
        np.savez(f"R07/rival/timing_{part}.npz",**repeat,**{"orig_"+k:v for k,v in normal.items()},anon=soft)
    sc,ref=combine(dev,refs)
    compare(sc,ref)
    for k in ("rep","rep_local"):
        for t in (-1.,0.,1.,1.5,2.):
            d=actions(sc[k],ref,t)
            print(k,t,d["miss_hit"],d["new_fp"],d["natural_hit"],d["natural_new_fp"])
