"""Diagnostic on permitted development sets only. Separate near-sound examples from literal hits."""
from evaluate import *
from ctcpath import *
from collections import Counter
from scipy.ndimage import maximum_filter1d
from pathlib import Path

def predictors(a,h,clf):
    words=a["words"].tolist()
    chars,W,b=clf
    names=words+list(dict.fromkeys("".join(words)+"大打带戴代袋搭答达"))
    tok=encode(names,chars)
    p,tok=cprobs(h,tok,clf)
    ofs=a["offsets"]
    q=ctcpath(p,ofs,tok)
    k=len(words)
    def col(c): return q[:,names.index(c)]
    total=np.add.reduceat(q,ofs[:-1],axis=0)
    raw=a["scores"]
    def peak(x):return np.maximum.reduceat(x,ofs[:-1],axis=0)
    def near(x,width):
        return np.concatenate([maximum_filter1d(x[i:j],width,axis=0,mode="nearest") for i,j in zip(ofs[:-1],ofs[1:])])
    first=near(np.stack([col(w[0]) for w in words],axis=1),7)
    last=near(np.stack([col(w[-1]) for w in words],axis=1),7)
    log=lambda x:np.log(np.maximum(1e-30,x))
    score=log(total[:,:k])
    broad=.8*score+4*peak(raw)
    minimum=log(peak(np.minimum(first,last)))
    singles=peak(first)
    return dict(score=score,broad=broad,raw=peak(raw),
                minimum=minimum, singles=singles,probs=total,names=names,
                weak=log(np.add.reduceat(q[:,:k]*np.exp(5*near(raw,9)),ofs[:-1],axis=0)))

def diagnose():
    clf=head()
    dev=[];rs=[];kinds=[];meta=[]
    for part in DEV:
        a=data(part);h=hidden(part,a)
        cache=Path(f"R07/rival/diag_{part}.npz")
        if not cache.exists():
            pre=predictors(a,h,clf)
            np.savez(cache,**pre)
        else:pre=dict(np.load(cache))
        dev.append(pre)
        rs.append(truth(part,a))
        meta.extend(rows(D/"panel"/f"{part}.gold.jsonl"))
    names=list(dev[0].pop("names"));dev[1].pop("names")
    sc,ref=combine(dev,rs)
    y,tk,other,*_=ref
    z=sc["broad"]
    rivals=list("大打带戴代袋搭答达")
    w="姐姐";i=names.index(w)
    print("development only")
    pair=lambda tag,p: (tag,int(p.sum()))
    cases=dict(ok=y[:,i]&tk[:,i],miss=y[:,i]&~tk[:,i],
               hard=other[:,i]&np.array([any(c in g["ref"] for c in rivals) for g in meta]),
               rest=other[:,i]&np.array([not any(c in g["ref"] for c in rivals) for g in meta]))
    print([pair(k,p) for k,p in cases.items()])
    props=sc["probs"][:,[names.index(c) for c in rivals]].max(1)
    for key,mask in cases.items():
        print(key, "strongest by one-character score")
        print("raw log_double p_single p_confusable broad")
        for j in np.argsort(-sc["singles"][:,i]*mask)[:min(int(mask.sum()),8)]:
            print(*[round(float(x),4) for x in [sc["raw"][j,i],sc["score"][j,i],sc["singles"][j,i],props[j],z[j,i]]])
    for j in range(len(a["words"])):
        w=names[j]
        if len(set(w))==1:
            print(w, "n/ok/miss/logEmax_miss/logEmax_absent/singlemax_miss/singlemax_absent",y[:,j].sum(),(y[:,j]&tk[:,j]).sum(),(y[:,j]&~tk[:,j]).sum(),
             *[round(float(x[:,j][p].max()),4) if p.any() else None for x in (sc["score"],sc["singles"]) for p in (y[:,j]&~tk[:,j],other[:,j])])
    for limit in [-1.,0.,.5,1.,1.2,1.5,1.8,2.,2.2]:
        q=(z>=limit)&~tk
        print("broad",limit,"miss_hit/new_fp",int((q&y).sum()),int((q&other).sum()),"natural",int((q&y&ref[-1][:,None]).sum()),int((q&other&ref[-1][:,None]).sum()))
    for name,p in (("missed",y&~tk),("absent",other&~tk)):
        jj,ii=np.unravel_index(np.argsort(-np.where(p,z,-999).ravel())[:18],p.shape)
        print(name,[(names[i],round(float(z[j,i]),2)) for j,i in zip(jj,ii)])
    for k in ("score","broad","weak"):
        m=sc[k]
        for alpha in (0.,.25,.50,1.):
            print(k,alpha,*examine(m+alpha*sc["minimum"],ref).values())
if __name__=="__main__":diagnose()
