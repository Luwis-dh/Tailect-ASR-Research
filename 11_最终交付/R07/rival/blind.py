"""Freeze inference on the authorized old R06 panels plus previously opened diagnostic clips.
Does not import evaluation code or read any reference transcripts or ASR predictions.
"""
import numpy as np
import json,hashlib,time
from pathlib import Path
from detector import Matcher
from acoustic import train_data,head,hidden
L=Path(__file__).resolve().parent
SETS=("dev","lock","diag","reserve","transfer","general")
# Key names used for main, broad, and baseline operating points. No per-word overrides.
POINTS={"raw60":("raw",.60),"ctc15":("plain",-1.5),"broad15":("broad",1.5),
        "repeated15":("repeated",1.5),"anonymous2":("anonymous",2.),
        "joint0":("joint",0.),"joint1":("joint",1.),"joint2":("joint",2.)}

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def manifest():
    return {f.name:digest(f) for f in [L/n for n in (
      "blind.py","prefix.py","acoustic.py","ctcpath.py","detector.py","fitted.json","transferfit.py","learn.py","rival.py","evaluate.py","audit.py")]+[
      Path("R06/ctc7.pt"),Path("R06/tutor64.pt"),Path("R06/relate900.pt")]}

def matcher():
    m=Matcher(head())
    _,_,ss=train_data()
    for w in sorted(json.load(open("R06/solo.json"))):m.enroll(w,ss[w],spelling=w)
    return m

def cache():
    before=manifest()
    marker=L/"code-lock.json"
    if not marker.exists():
        with marker.open("x") as f: json.dump(before,f,indent=2)
    if json.loads(marker.read_text())!=before:raise RuntimeError("code lock mismatch")
    m=matcher()
    for part in SETS:
        target=L/f"blind_{part}.npz"
        if target.exists():continue
        t=time.perf_counter()
        a=dict(np.load(f"/dev/shm/r07/{part}.npz",allow_pickle=False))
        assert a["words"].tolist()==m.names
        h=hidden(part,a)
        out=m.scan(h,a["offsets"],a["scores"],a["cut"],a["sd"],controls=True)
        assert all(np.isfinite(v).all() for v in out.values())
        with target.open("xb") as f:
            np.savez(f,**out,words=a["words"],ids=a["ids"],gram=a["keys"])
        print("scored",part,len(a["ids"]),round(time.perf_counter()-t,2),flush=True)
    mark=L/"prediction-lock.json"
    pred={p:digest(L/f"blind_{p}.npz") for p in SETS}
    if not mark.exists():
        with mark.open("x") as f:json.dump(pred,f,indent=2)
    assert pred==json.load(mark.open())

if __name__=="__main__":cache()
