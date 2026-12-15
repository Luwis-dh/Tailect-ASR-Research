"""Independent CPU-only recovery candidates for newly enrolled words, without reading transcripts."""
from memory import Memory
from ctcpath import cprobs,ctcpath,encode
from detector import proxy
from acoustic import repeated
from scipy.ndimage import maximum_filter1d
from pathlib import Path
import hashlib,json
import torch
from torch.nn import functional as F
import numpy as np
L=Path(__file__).resolve().parent
CACHE=Path("/dev/shm/r07")
PARTS=("field","cold","coldold")
POINTS={
    "raw60":("raw",.60),"anonymous2":("anonymous",2.),
    "blind0":("blind",0.),"blind2":("blind",2.),
    "joint0":("joint",0.),"joint2":("joint",2.),
    "agreed0":("agreed",0.),"guard0":("guard",0.),
    "soft0":("soft",0.),"soft2":("soft",2.),
}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def manifest():
    return {n:sha(L/n) for n in ("register7.py","registerscore7.py","detector.py","ctcpath.py","acoustic.py",
              "prefix.py","memory.py","fitted.json")}|{n:sha(Path("R06")/n) for n in ("tutor64.pt","ctc7.pt","relate900.pt","cuebg.pt")}

def sealed():
    lock=L/"register7.lock.json"
    if not lock.exists():
        with lock.open("x") as f:json.dump(manifest(),f,indent=1,sort_keys=True)
    assert manifest()==json.loads(lock.read_text())

def load_h(part,refs=False):
    assert part in PARTS
    a=dict(np.load(CACHE/(part+("_refs" if refs else "")+"_ctc.npz"),allow_pickle=False))
    assert len(a["ids"])+1==len(a["offsets"]) and a["offsets"][0]==0 and a["offsets"][-1]==len(a["h"])
    assert a["h"].shape[-1]==384 and (np.diff(a["offsets"])>0).all()
    return a

def enroll(a,m):
    supports=[]
    for j,(lo,hi) in enumerate(zip(a["offsets"][:-1],a["offsets"][1:])):
        x=a["h"][lo:hi].astype(np.float32)
        span=None
        if "spans" in a:
            s,e=map(int,a["spans"][j])
            if 0<=s<e<=len(x):span=(s,e)
        word=str(a["words"][j])
        m.enroll(word,x,word,span)
        supports.append(x)
    old=torch.load("R06/tutor64.pt",weights_only=True,map_location="cpu")
    ix=[i for i,w in enumerate(old["words"]) if w not in m.matcher.names]
    extra=old["bank"][0][ix].numpy()
    return supports,np.vstack([np.array(m.keys),extra]),np.array(m.cut),np.array(m.sd)

def smeared_probs(h,p,tok,clf,supports):
    """For each anonymous beam unit, allow a soft acoustic neighbor on the same frame.
    No query text is available. The substitution probability is determined by the enrollment alone.
    """
    _,W,b=clf
    cols=np.unique(np.concatenate([[0]]+tok))
    table=np.zeros((len(cols),len(cols)),np.float32)
    masses=np.zeros(len(cols),np.float32)
    for x,t in zip(supports,tok):
        logits=x@W.T+b
        # Select the enrollment frame most associated with each latent unit independently.
        top=logits[:,t]-np.logaddexp.reduce(logits,axis=1,keepdims=True)
        for c,j in zip(t,top.argmax(0)):
            u=int(np.searchsorted(cols,c))
            # Only allocate mass among supported latent alternatives, never a blank.
            val=logits[j,cols].copy()
            val[0]=-10000.
            weights=np.exp((val-val.max())/1.2)
            table[:,u]+=weights/weights.sum()
            masses[u]+=1
    table=table/np.maximum(1.,masses)[None,:]
    table[0,0]=1.
    # This is evidence, not a normalized CTC head. Keep blank untouched.
    return (.7*p+.3*(p@table)).astype(np.float32)

def family(h,ofs,words,m,raw,supports,allow_soft):
    # For the text-free path words contains only pseudo units selected at enrollment.
    tokens=encode(words,m.clf[0])
    p,idx=cprobs(h,tokens,m.clf)
    vals=[]
    probs=[p]
    if allow_soft:probs.append(smeared_probs(h,p,tokens,m.clf,supports))
    for prob in probs:
        event=ctcpath(prob,ofs,idx)
        adjusted=repeated(event,ofs,idx,prob,words,raw)
        vals.append((event,adjusted))
    return vals

def matches(m,h,ofs,keys,supports):
    k=len(supports)
    h=h.astype(np.float32)
    pool=lambda v:F.avg_pool1d(torch.from_numpy(v).T[None],7,stride=1,padding=3,count_include_pad=False)[0].T.numpy()
    tape=np.concatenate([pool(h[lo:hi]) for lo,hi in zip(ofs[:-1],ofs[1:])])
    sims=m.project(tape)@keys.T
    s=sims[:,:k]
    def window(x):
        return np.concatenate([maximum_filter1d(x[lo:hi],size=8,axis=0,origin=2,mode="nearest") for lo,hi in zip(ofs[:-1],ofs[1:])])
    def mass(x):return np.log(np.add.reduceat(x,ofs[:-1],axis=0).clip(1e-37))
    local=window(s)
    all_peaks=window(sims)
    top=np.partition(all_peaks,-2,axis=1)[:,-2:]
    other=np.where(local==top[:,1:2],top[:,0:1],top[:,1:2])
    best=np.maximum.reduceat(s,ofs[:-1],axis=0)
    def combine(q):
        e=mass(q)
        co=mass(q*np.exp(5.*local))-e
        par=m.matcher.models
        base=par["base"];here=par["local"]
        glob=base["w"][0]*e+base["w"][1]*best+base["b"]
        loc=here["w"][0]*e.clip(-12.,0.)+here["w"][1]*co+here["b"]
        return np.minimum(glob,loc)
    [(ev,q)]=family(h,ofs,m.matcher.spellings,m.matcher,s,supports,False)
    [(anon,q0),(_,qs)]=family(h,ofs,m.matcher.anonymous,m.matcher,s,supports,True)
    joint=combine(q)
    blind=combine(q0)
    agree=np.minimum(joint,blind)
    # A local competitor from either the new list or the old 64-word distractor bank can veto.
    veto=np.minimum(combine(q*(local>other)),combine(q0*(local>other)))
    return dict(raw=best,plain=mass(ev),anonymous=mass(anon)+5.*best,joint=joint,blind=blind,
                soft=combine(qs),agreed=agree,guard=np.minimum(agree,veto))

def scan(part):
    sealed()
    if part in ("cold","coldold"):
        assert all(Path(f"R07/{name}.R07.jsonl").is_file() for name in ("cold","coldold"))
    output=L/f"register-{part}.npz"
    if output.exists():return
    m=Memory()
    train=load_h(part,True)
    supports,keys,cut,sd=enroll(train,m)
    a=load_h(part,False)
    result=[]
    for j in range(0,len(a["ids"]),80):
        bounds=a["offsets"][j:j+81]
        result.append(matches(m,a["h"][bounds[0]:bounds[-1]],bounds-bounds[0],keys,supports))
    scores={k:np.vstack([r[k] for r in result]) for k in result[0]}
    assert all(v.shape==(len(a["ids"]),len(supports)) and np.isfinite(v).all() for v in scores.values())
    with output.open("xb") as f:
        np.savez(f,ids=a["ids"],words=train["words"],**scores)
    print("locked",part,len(a["ids"]),len(supports),sha(output),flush=True)
if __name__=="__main__":
    torch.set_num_threads(2)
    for part in PARTS:scan(part)
    mark=L/"register7.predictions.json"
    if not mark.exists():
        with mark.open("x") as f:json.dump({p:sha(L/f"register-{p}.npz") for p in PARTS},f,indent=1)
