"""Persistent arbitrary enrollment over existing V5.1 hidden tapes. CPU-only, no recognizer edits."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.ndimage import maximum_filter1d
import torch
from torch.nn import functional as F
from acoustic import repeated
from detector import Matcher,shared_head
from ctcpath import encode,cprobs,ctcpath

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

class Memory:
    def __init__(self,r06=Path("R06")):
        r06=Path(r06)
        files=[r06/k for k in ("ctc7.pt","relate900.pt","cuebg.pt")]
        self.signature=np.array([sha(f) for f in files]+[sha(Path(__file__).with_name("fitted.json"))])
        ctc,metric,bg=[torch.load(f,map_location="cpu",weights_only=True) for f in files]
        self.c=ctc["net"]
        self.m=metric["net"]
        self.bg=bg.numpy()
        self.matcher=Matcher(shared_head(ctc))
        self.keys=[]
        self.cut=[]
        self.sd=[]

    def hidden(self,x):
        """Accept post-Bridge 384D hidden or concatenated V5.1 tape from layers 15,21,output."""
        z=torch.as_tensor(x).detach().float().cpu()
        if z.ndim!=2 or z.shape[0]<1 or not torch.isfinite(z).all():raise ValueError("invalid tape")
        if z.shape[-1]==384:return z.numpy()
        if z.shape[-1]!=4096:raise ValueError("expected 384 or 4096 channels")
        W=self.c
        def linear(y,k):return F.linear(y,W[k+".weight"],W[k+".bias"])
        def norm(y,k):return F.layer_norm(y,(384,),W[k+".weight"],W[k+".bias"])
        a=torch.cat([F.layer_norm(v,(v.size(-1),)) for v in z.split((1024,1024,2048),-1)],-1)
        h=linear(a,"down")
        return norm(h+linear(F.gelu(norm(h,"stem.0")),"stem.3"),"post").numpy()

    def project(self,x):
        W=self.m
        def linear(y,k):return F.linear(y,W[k+".weight"],W.get(k+".bias"))
        def norm(y,k):return F.layer_norm(y,(384,),W[k+".weight"],W[k+".bias"])
        x=torch.as_tensor(x).float()
        y=linear(F.gelu(norm(linear(x,"net.0"),"net.1")),"net.4")+linear(norm(x,"adapter.0"),"adapter.1")
        return F.normalize(y,dim=-1).numpy()

    def enroll(self,name,x,spelling=None,span=None):
        """One enrollment per dictionary entry. Optional span has frame indices [start,end)."""
        h=self.hidden(x)
        if not isinstance(name,str) or not name:raise ValueError("empty label")
        if span is None:
            _,W,b=self.matcher.clf
            p=F.softmax(torch.from_numpy(h@W.T+b),dim=1).numpy()
            ix=np.flatnonzero(p[:,0]<.75)
            span=(max(0,ix[0]-3),min(len(h),ix[-1]+4)) if len(ix) else (0,len(h))
        lo,hi=span
        if not (0<=lo<hi<=len(h)):raise ValueError("invalid support span")
        key=self.project(h[lo:hi].mean(0,keepdims=True))[0]
        bg=self.bg@key
        self.matcher.enroll(name,h,spelling)
        self.keys.append(key)
        self.cut.append(float(np.quantile(bg,.999)))
        self.sd.append(max(.02,float(bg.std())))

    def save(self,path):
        """Never overwrite a previous bank. Keep this private inside the authorized environment."""
        if not self.keys:raise ValueError("empty enrollment")
        m=self.matcher
        with Path(path).open("xb") as f:
            np.savez(f,signature=self.signature,keys=np.array(self.keys),cut=np.array(self.cut),sd=np.array(self.sd),
                     names=np.array(m.names),spellings=np.array(m.spellings),anonymous=np.array(m.anonymous))

    def load(self,path):
        if self.keys:raise ValueError("restore into a fresh instance")
        a=dict(np.load(path,allow_pickle=False))
        if not np.array_equal(a["signature"],self.signature):raise ValueError("incompatible detector weights")
        n=len(a["names"])
        if not n or len(set(a["names"]))!=n or a["keys"].shape!=(n,192):raise ValueError("malformed bank")
        for k in ("cut","sd","spellings","anonymous"):
            if a[k].shape!=(n,):raise ValueError("unaligned enrollment")
        if not all(np.isfinite(a[k]).all() for k in ("keys","cut","sd")) or np.any(a["sd"]<.019):
            raise ValueError("nonfinite or invalid scale")
        encode(a["spellings"].tolist(),self.matcher.clf[0])
        self.keys=list(a["keys"])
        self.cut=list(a["cut"])
        self.sd=list(a["sd"])
        self.matcher.names=a["names"].tolist()
        self.matcher.spellings=a["spellings"].tolist()
        self.matcher.anonymous=a["anonymous"].tolist()
        return self

    def scan(self,x,threshold=2.):
        """One audio segment, dictionary-wide. Scores are evidence, never a command to alter text."""
        if not self.keys:return []
        h=self.hidden(x)
        z=F.avg_pool1d(torch.from_numpy(h).T[None],7,stride=1,padding=3,count_include_pad=False)[0].T
        raw=self.project(z)@np.stack(self.keys).T
        ofs=np.array([0,len(h)],dtype=int)
        values=self.matcher.scan(h,ofs,raw,self.cut,self.sd)["joint"][0]
        ix=np.flatnonzero(values>=threshold)
        if not len(ix):return []
        # For replay only. Reuse the winning paths to localize an approximate end, not a boundary.
        tok=encode([self.matcher.spellings[i] for i in ix],self.matcher.clf[0])
        p,k=cprobs(h,tok,self.matcher.clf)
        q=ctcpath(p,ofs,k)
        q=repeated(q,ofs,k,p,[self.matcher.spellings[i] for i in ix],raw[:,ix])
        w=maximum_filter1d(raw[:,ix],8,axis=0,origin=2,mode="nearest")
        pos=np.argmax(q*np.exp(5*w),axis=0)
        return [dict(label=self.matcher.names[ix[j]],score=float(values[ix[j]]),
                     approximate_end_frame=int(pos[j]),window_frames=[max(0,int(pos[j])-15),min(len(h),int(pos[j])+10)])
                for j in np.argsort(-values[ix])]
