"""Portable CPU verifier. No transcript or target-of-interest is passed to scan()."""
from pathlib import Path
import json
import numpy as np
from acoustic import timed
from ctcpath import ctcpath,cprobs,encode
from prefix import beams

def proxy(v,clf):
    # One anonymous query code per enrolled word, computed only at enrollment.
    beam=beams(v,clf,penalty=0.,n=12)
    key=max(beam,key=lambda x:x[1]-4.*abs(len(x[0])-2))[0]
    return "".join(clf[0][i] for i in key)

def score_models(models,d):
    return {k:np.stack([d[c] for c in m["cols"]],axis=-1)@m["w"]+m["b"] for k,m in models.items()}

def shared_head(m):
    return m["chars"],m["head"]["weight"].cpu().numpy(),m["head"]["bias"].cpu().numpy()

class Matcher:
    def __init__(self,clf,models=None):
        self.clf=clf
        if models is None:
            models=json.loads(Path(__file__).with_name("fitted.json").read_text())
        self.models=models
        self.names=[]
        self.spellings=[]
        self.anonymous=[]

    def enroll(self,name,support,spelling=None):
        """support is the [frames,384] CTC hidden of the one enrollment.
        Pass a canonical character spelling only if known to the head.
        """
        if name in self.names:raise ValueError("duplicate enrollment")
        latent=proxy(support,self.clf)
        self.names.append(name)
        self.anonymous.append(latent)
        self.spellings.append(spelling if spelling and all(c in self.clf[0][1:] for c in spelling) else latent)

    def scan(self,h,offsets,scores,cut,sd,controls=False):
        """Inputs follow R06 relate900 on the same hidden tape and enrollment order.
        Returns scores for every enrolled entry in every turn. Strict cutoff >=2.
        """
        h=np.asarray(h);offsets=np.asarray(offsets,dtype=np.int64)
        scores=np.asarray(scores,dtype=np.float32)
        if scores.shape!=(len(h),len(self.names)):raise ValueError("query bank shape")
        if not len(self.names) or np.any(np.diff(offsets)<=0):raise ValueError("empty turn or bank")
        if not np.isfinite(scores).all() or not np.isfinite(h).all():raise ValueError("invalid features")
        a=dict(scores=scores,cut=np.asarray(cut),sd=np.asarray(sd),offsets=offsets,words=np.array(self.spellings))
        orig,rep=timed(a,h,self.clf)
        models=score_models(self.models,rep)
        joint=np.minimum(models["base"],models["local"])
        result={"joint":joint}
        if controls:
            result.update(raw=rep["raw"],plain=orig["loge"],broad=orig["broad"],coincidence=orig["local"],
                          repeated=rep["local"],base=models["base"],learned=models["local"])
            t=encode(self.anonymous,self.clf[0])
            p,idx=cprobs(h,t,self.clf)
            e=ctcpath(p,offsets,idx)
            result["anonymous"]=np.log(np.add.reduceat(e,offsets[:-1],axis=0).clip(1e-37))+5*rep["raw"]
        return result
