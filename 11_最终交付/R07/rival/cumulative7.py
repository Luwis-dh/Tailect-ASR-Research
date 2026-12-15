"""Adapt cumulative-end offsets to prefix offsets, preserving every frame and the frozen detector."""
import register7 as r
import numpy as np

def read_ends(part,refs=False):
    assert part in r.PARTS
    a=dict(np.load(r.CACHE/(part+("_refs" if refs else "")+"_ctc.npz"),allow_pickle=False))
    if len(a["offsets"])==len(a["ids"]):
        a["offsets"]=np.r_[0,a["offsets"]]
    assert len(a["ids"])+1==len(a["offsets"]) and a["offsets"][0]==0 and a["offsets"][-1]==len(a["h"])
    assert a["h"].shape[-1]==384 and (np.diff(a["offsets"])>0).all()
    return a

if __name__=="__main__":
    r.sealed()
    r.torch.set_num_threads(2)
    r.load_h=read_ends
    for part in r.PARTS:r.scan(part)
    mark=r.L/"register7.predictions.json"
    if not mark.exists():
        with mark.open("x") as f:r.json.dump({p:r.sha(r.L/f"register-{p}.npz") for p in r.PARTS},f,indent=1)
