"""Source inventory restricted to previously used R04/R05 data. No test, predictions or new panels."""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,re,unicodedata,os
import numpy as np
import soundfile as sf
os.umask(0o077)
HERE=Path(__file__).resolve().parent
N=Path("R04/natural")
M=Path("R05/mine")
AUD=Path("runs/R02_audit")
def rows(f):return [json.loads(x) for x in Path(f).read_text().splitlines()]
def norm(t):return re.sub(r"[\W_]+","",unicodedata.normalize("NFKC",t.lower()))
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def key(t):return sha(("field-r07/"+str(t)).encode())
def write(name,val):
    f=HERE/name
    if f.exists():
        assert f.read_text()==val,name
    else:
        with f.open("x") as h:h.write(val)
def jdump(name,x):
    write(name,json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
def lines(name,x):
    write(name,"".join(json.dumps(v,ensure_ascii=False,sort_keys=True)+"\n" for v in x))

def learn():
    g=[r for r in rows("R06/learn.jsonl") if r["id"] not in (93063,98279,82597)]
    assert len(g)==15195
    return g

def parent(audio):
    folder=Path(audio).parent.name
    m=re.fullmatch(r"MagicData_CLAM_(S[0-9]+)(?:-(.+))?",folder)
    return key(m[1]) if m else None

def wave(path):
    x,sr=sf.read(path,dtype="float32",always_2d=True)
    assert sr==16000 and x.shape[1]==1
    return x[:,0],sha(str((sr,x.shape)).encode()+x.tobytes())

def anchors(x):
    # Exact 240 ms samples around non-silent block peaks, robust to different clip starts.
    n=1920
    if len(x)<2*n:return ()
    v=np.abs(x[:len(x)//n*n].reshape(-1,n))
    pos=v.argmax(1)
    score=v[np.arange(len(v)),pos]
    pos+=n*np.arange(len(v))
    return (hashlib.blake2b(x[j-n:j+n].tobytes(),digest_size=12).digest()
        for j in pos[(score>.02)&(pos>=n)&(pos+n<=len(x))] if np.std(x[j-n:j+n])>.003)

def inventory():
    legal=set(map(int,(AUD/"train.ids").read_text().split()))
    tr=json.load((AUD/"train_private.json").open())
    va=json.load((AUD/"validation_private.json").open())
    items={}
    def add(tag,source,ident,path,src,sec,pcm,t):
        if source=="train":assert ident in legal
        assert source in ("train","validation","long_train")
        t=norm(t)
        if pcm not in items:
            items[pcm]=dict(record=f"{source}-{ident}",audio=path,src=src,sec=float(sec),ref=t,pcm=pcm,
                            group=parent(path),origins=[])
        item=items[pcm]
        assert t==item["ref"]
        item["origins"].append(tag)
    for r in rows(N/"gold.jsonl"):
        split,i=r["id"].rsplit("-",1)
        assert split in ("validation","long_train")
        add("N"+r["id"],split,int(i),r["audio"],r["src"],r["sec"],r["pcm"],r["ref"])
    for f in ("m0","extra","cash","alias"):
        for r in rows(M/(f+".jsonl")):
            if f=="m0":
                split,i=r["id"].split("-")
                i=int(i)
            else:split,i="train",int(r["id"] if f=="extra" else r["i"])
            i0,src,d,pcm,t,*_=(tr if split=="train" else va)[i-1]
            assert i0==i and norm(r.get("ref",r.get("r")))==t
            add(r.get("blind",r["id"]),split,i,r["audio"],src,d,pcm,t)
    # R05/mine/extra.py enrollment IDs, restricted to three validation originals.
    qm={r["id"]:r for r in rows(M/"queries.jsonl")}
    for name,i,w in [("q02",3079,"公公"),("q04",3789,"零钱"),("q06",3172,"奶奶")]:
        j,s,d,pcm,t,*_=va[i-1]
        assert i==j and t==w
        add(name,"validation",i,qm[name]["audio"],s,d,pcm,t)
    return items

if __name__=="__main__":
    g=learn();src=inventory()
    train={z["sha"] for z in g}
    print("candidates by pcm",len(src),"training pcm collisions",len(train&set(src)),flush=True)
    targets=defaultdict(list)
    wave_matched=defaultdict(set)
    for pcm,r in src.items():
        x,h=wave(r["audio"])
        assert h==pcm
        for sig in set(anchors(x)):
            targets[sig].append(pcm)
    for v in targets.values():
        for h in v:wave_matched[h].update(set(v)-{h})
    print("exact anchors",len(targets),"within inventory",len(wave_matched),sum(bool(v) for v in wave_matched.values()),flush=True)
    collisions=defaultdict(set)
    for j,z in enumerate(g):
        x,h=wave(z["audio"])
        assert z["sha"]==h
        for sig in set(anchors(x)):
            for pcm in targets.get(sig,()):
                collisions[pcm].add(h)
    print("wave reuse with training",len(collisions),"not exact",len(set(collisions)-train))
    jdump("overlap.json",dict(learn=digest("R06/learn.jsonl"),train={h:sorted(v) for h,v in collisions.items()},
            internal={h:sorted(v) for h,v in wave_matched.items() if v},inventory=sorted(src)))
