"""Independent acoustic witness. Only audio and proposed strings enter inference.

Public API:
    w = Witness.open("runs/R03_W1", wrapper=existing_qwen_wrapper)
    p = w.listen(wave_16k_mono)
    vote = w.compare(p, left, right)  # positive margin favors left
The wrapper MUST use the same frozen Qwen acoustic tower. Use one caller per
wrapper. No manifests, transcript, ID, language decoder or other ASR are needed.
"""
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file


def check(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


MARK = re.compile(r"\[\s*(?:听不清|不确定)\s*\]")
NEG = re.compile(r"不|没|甭|勿|弗|未(?!来|必)|无(?!锡|论)|别(?=再|动|来|说|去|找|走|给|急|怕|管|问|碰|打|拿|跑|弄)|莫(?=要|说|急|怕|动)")
FIX = re.compile(r"不对|说错|说反|改口|口误|更正|改成|改为|我是说|错了|不是(?=.{0,10}是)")
APPROX = re.compile(r"左右|大概|差不多|大约|上下|将近|约莫|大致|约(?=[0-9零一二三四五六七八九十百千万两])|多一点|不到|多钟")
DIGITS = "零一二三四五六七八九〇两幺"
FACTORS = {"十":10, "百":100, "千":1000, "万":10000, "亿":100000000}
NUMBER = re.compile(r"([0-9零一二三四五六七八九十百千万亿〇两幺]+)\s*"
                    r"(点钟|分钟|小时|公斤|千克|公里|千米|毫升|厘米|块钱|个月|个人|岁|点|时|分|秒|年|月|日|号|天|周|星期|元|块|毛|角|斤|米|里|升|吨|度|层|楼|个|人|位|次|趟|件|台|辆|家|本|张|条|只|份|间|套|瓶|袋|箱|头|户|单|倍|%|成|处)?")
UNITS = {"点钟":"点","时":"点","块钱":"元","块":"元","个人":"人","位":"人","千克":"公斤","千米":"公里","毛":"角"}
LEXICON = ("今天 昨天 明天 后天 前天 早上 上午 中午 下午 晚上 现在 当时 刚才 已经 后来 然后 时候 "
           "以前 以后 还是 所以 因为 如果 这里 那里 这个 那个 里面 外面 前面 后面 上面 下面 旁边 "
           "怎么 为什么 什么 哪里 知道 觉得 听到 看到 听见 看见 回来 回去 出来 出去 过来 过去 "
           "回家 吃饭 电话 事情 地方 东西 自己 一起 需要 真的 家里 朋友 小孩 东西 人家 他们 我们 你们").split()
SKIP_CHARS = set(DIGITS+"十百千万亿不没甭勿弗未无的是了啊呀哎唉呢嘛把就也哦嗯吧吗诶哈那这着过")
CORE = ("key:neg", "key:fix", "key:approx", "key:number")


def clean(s):
    return MARK.sub("",unicodedata.normalize("NFKC",s).casefold())


def norm(s):
    return "".join(c for c in clean(s) if c.isalnum())


def number_value(s):
    t=s.translate(str.maketrans(DIGITS,"0123456789021"))
    if t.isdigit() or len(t)>24:
        return t
    total=section=0
    pending=""
    for c in t:
        if c.isdigit():
            pending+=c
            continue
        f=FACTORS[c]
        if f<=1000:
            section+=int(pending or 1)*f
        elif f==10000:
            section=(section+int(pending or 0) or 1)*f
        else:
            total=(total+section+int(pending or 0) or 1)*f
            section=0
        pending=""
    return str(total+section+int(pending or 0))


def numbers(s):
    for m in NUMBER.finditer(s):
        v,u=m.groups()
        if not u and v in ("一","两","幺"):
            continue
        yield number_value(v),UNITS.get(u,u)


def tags(s):
    """Presence only. No learned label can store a name or a long digit string."""
    t=clean(s)
    z={"char:"+c for c in t if "\u4e00"<=c<="\u9fff" and c not in SKIP_CHARS}
    z.update("word:"+w for w in LEXICON if w in t)
    for pattern,k in ((NEG,"neg"),(FIX,"fix"),(APPROX,"approx")):
        if pattern.search(t):
            z.add("key:"+k)
    for v,u in numbers(t):
        z.add("key:number")
        if len(v)<=2 and v.isdigit():
            z.add("num:"+v)
        if u:
            z.add("unit:"+u)
    return z


def vocabulary(texts, chars=384, min_count=40):
    counts=Counter()
    for t in texts:
        counts.update(tags(t))
    regular=sorted((k for k,v in counts.items() if k.startswith("char:") and v>=min_count),
                   key=lambda k:(-counts[k],k))[:chars]
    special=sorted(k for k,v in counts.items() if not k.startswith("char:") and
                   v>=(min(16,min_count) if k in CORE else min_count))
    labels=special+regular
    check(bool(labels),"empty_vocabulary")
    return labels


def targets(texts,labels):
    lookup={k:i for i,k in enumerate(labels)}
    y=np.zeros((len(texts),len(labels)),dtype=np.uint8)
    for i,t in enumerate(texts):
        for k in tags(t):
            if k in lookup:
                y[i,lookup[k]]=1
    return y


def feature_lengths(lens):
    return (lens//100)*13+((lens%100)+7)//8


def prepare_tower(wrapper):
    # Only for a new, privately owned wrapper. Never switch a shared model's backend.
    import flash_attn  # noqa: F401
    tower=wrapper.model.thinker.audio_tower
    for t in (tower,*(block.self_attn for block in tower.layers)):
        t.config._attn_implementation="flash_attention_2"
    tower.eval().requires_grad_(False)


@torch.inference_mode()
def encode(wrapper,waves):
    """Full signals, no transcription or target prefix. FA2 isolates packed examples."""
    check(0<len(waves)<=80,"audio_batch")
    tower=wrapper.model.thinker.audio_tower
    check(not tower.training and all(b.self_attn.config._attn_implementation=="flash_attention_2"
                                    for b in tower.layers),"need_eval_fa2")
    device=next(tower.parameters()).device
    dtype=next(tower.parameters()).dtype
    check(device.type=="cuda" and dtype==torch.bfloat16,"need_cuda_bf16")
    xs=[]
    for x in waves:
        x=np.asarray(x,dtype=np.float32)
        check(x.ndim==1 and 0<len(x)<=480000 and np.isfinite(x).all(),"audio_16k_mono_30s")
        # Align the final STFT hop without removing any samples.
        xs.append(np.pad(x,(0,max(1600-len(x),(-len(x))%160))))
    mel=wrapper.processor.feature_extractor(xs,sampling_rate=16000,padding=True,truncation=False,
                                           return_attention_mask=True,return_tensors="pt")
    mask=mel["attention_mask"].bool()
    feats=mel["input_features"]
    lens=mask.sum(-1).long()
    check(mask.shape==(len(xs),feats.shape[-1]) and lens.tolist()==[len(x)//160 for x in xs],
          "unexpected_mel_lengths")
    flat=feats.transpose(1,2)[mask].T.contiguous().to(device=device,dtype=dtype)
    captured=[]
    hook=tower.ln_post.register_forward_hook(lambda mod,args,out:captured.append(out))
    try:
        tower(flat,feature_lens=lens.to(device))
    finally:
        hook.remove()
    lengths=feature_lengths(lens).tolist()
    check(len(captured)==1 and captured[0].ndim==2 and len(captured[0])==sum(lengths),
          "encoder_boundaries")
    return list(captured[0].split(lengths))


def quantize(frames):
    check(frames.ndim==2 and torch.isfinite(frames).all().item(),"invalid_frames")
    f=frames.float()
    step=f.abs().amax(1,keepdim=True).clamp_min(1e-4)/127
    q=(f/step).round().clamp(-127,127).to(torch.int8)
    return q,step.half()


class Head(nn.Module):
    """Per-frame evidence with local context and smooth max pooling over valid frames."""
    def __init__(self,dim,n_labels,width=256):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(dim,width),nn.LayerNorm(width),nn.GELU())
        self.ctx=nn.Linear(width,width)
        self.drop=nn.Dropout(.15)
        self.output=nn.Linear(width,n_labels)

    def forward(self,x,valid):
        h=self.inp(x).masked_fill(~valid[...,None],0)
        neigh=(F.pad(h[:,1:],(0,0,0,1))+F.pad(h[:,:-1],(0,0,1,0)))*.5
        logits=self.output(self.drop(h+.5*F.gelu(self.ctx(neigh)))).float()
        n=valid.sum(1,keepdim=True).float()
        lse=torch.logsumexp((logits/.65).masked_fill(~valid[...,None],-torch.inf),dim=1)
        return .65*(lse-n.log())


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-25,25)))


def logit(p):
    p=np.clip(p,1e-5,1-1e-5)
    return np.log(p)-np.log1p(-p)


def precision_recall(y,score):
    """Average precision, counting tied thresholds as a group."""
    n=int(y.sum())
    if not 0<n<len(y):
        return None
    order=np.argsort(-score,kind="stable")
    s=score[order]
    ends=np.flatnonzero(np.r_[s[:-1]!=s[1:],True])
    positives=np.cumsum(y[order],dtype=np.float64)[ends]
    increments=np.diff(np.r_[0,positives])
    return float((increments*positives/(ends+1)).sum()/n)


def quality(y,scores):
    ap=[precision_recall(y[:,j],scores[:,j]) for j in range(y.shape[1])]
    return np.asarray([0 if a is None else a for a in ap])


def calibrate(labels,prior,log_weight,raw,y):
    """Train-internal holdout only. Shrink weak heads and never pick on dev labels."""
    base=logit(prior)
    scores=raw-log_weight
    support=y.sum(0).astype(float)
    spread=scores-base
    scales=np.asarray([.25,.40,.55,.70,.85,1.,1.15,1.3])
    losses=[]
    for a in scales:
        z=base+a*spread
        losses.append((np.logaddexp(0,z)-y*z).mean(0))
    losses=np.array(losses)
    idx=np.argmin(losses,axis=0)
    global_scale=scales[losses.mean(1).argmin()]
    strength=support/(support+25)
    scale=strength*scales[idx]+(1-strength)*global_scale
    z=base+scale*spread
    offset=np.zeros(len(labels))
    for _ in range(5):
        p=sigmoid(z+offset)
        offset+=np.clip(((y-p).sum(0)-8*offset)/((p*(1-p)).sum(0)+8),-.5,.5)
    ap=quality(y,z)
    prevalence=y.mean(0)
    rel=np.clip((ap-prevalence)/np.maximum(.05,1-prevalence),0,1)
    rel=np.sqrt(rel)*np.sqrt(support/(support+8))
    rel[(support<5)|(support>=len(y)-2)]=0
    # Equalize false-positive and omission costs for common classes, be more permissive for rare ones.
    threshold=np.clip(np.sqrt(prior),.08,.5)
    return {k:np.asarray(v,dtype=float).tolist() for k,v in dict(
        bias=base*(1-scale)-scale*log_weight+offset,scale=scale,
        prior=prior,reliability=rel,threshold=threshold,support=support,ap=ap).items()}


class Evidence:
    """Reusable comparison independent of any data split or ID."""
    def __init__(self,labels,calibration):
        self.labels=labels
        self.idx={name:i for i,name in enumerate(labels)}
        self.cal={k:np.asarray(v,dtype=np.float64) for k,v in calibration.items()}
        check(len(self.idx)==len(labels) and all(x.shape==(len(labels),) and np.isfinite(x).all()
              for x in self.cal.values()),"bad_calibration")
        self.threshold=logit(self.cal["threshold"])
        self.weight=np.array([{"key":2.0,"num":1.7,"unit":1.2,"word":1.0,"char":.62}
                              [name.split(":")[0]] for name in labels])*self.cal["reliability"]

    def probabilities(self,raw):
        return sigmoid(raw*self.cal["scale"]+self.cal["bias"])

    def compare(self,prob,left,right):
        p=np.asarray(prob,dtype=np.float64)
        check(p.shape==self.weight.shape and np.isfinite(p).all() and (p>=0).all() and (p<=1).all(),
              "bad_evidence")
        a,b=tags(left),tags(right)
        vals=[(self.idx[k],1 if k in a else -1) for k in sorted(a^b) if k in self.idx]
        # Missing tags and silence are not negative evidence. Shared tokens cancel.
        raw=np.clip(logit(p)-self.threshold,0,3)*self.weight
        active=[(i,s) for i,s in vals if raw[i]>0]
        denom=max(1,math.sqrt(sum(self.weight[i]**2 for i,_ in vals)))
        margin=sum(float(raw[i])*s for i,s in active)/denom
        sign=1 if margin>.32 else -1 if margin<-.32 else 0
        return dict(choice={1:"left",-1:"right",0:"tie"}[sign],margin=float(margin),
                    supported=len(active),different=len(vals),
                    critical_conflict=any(self.labels[i].startswith(("key:","num:","unit:"))
                                          and s*sign<0 for i,s in active))


class Witness(Evidence):
    def __init__(self,head,meta,wrapper=None):
        super().__init__(meta["labels"],meta["calibration"])
        self.head=head.eval().requires_grad_(False)
        self.wrapper=wrapper

    @classmethod
    def open(cls,path,wrapper=None,device="cuda:0"):
        path=Path(path)
        meta=json.loads((path/"witness.json").read_text(encoding="utf8"))
        check(meta["format"]==1 and sha(path/"witness.safetensors")==meta["sha256"],"head_checksum")
        head=Head(meta["dim"],len(meta["labels"]),meta["width"])
        head.load_state_dict(load_file(str(path/"witness.safetensors"),device="cpu"),strict=True)
        return cls(head.to(device),meta,wrapper)

    @torch.inference_mode()
    def from_frames(self,x):
        """Score Qwen audio_tower.ln_post output for exactly one utterance."""
        check(x.ndim==2 and 1<=len(x)<=390,"frame_shape")
        dev=next(self.head.parameters()).device
        q,scale=quantize(x.to(dev))
        valid=torch.ones((1,len(q)),device=dev,dtype=torch.bool)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=dev.type=="cuda"):
            z=self.head((q.float()*scale.float())[None],valid)[0]
        return self.probabilities(z.float().cpu().numpy())

    def listen(self,wave):
        check(self.wrapper is not None,"missing_qwen_wrapper")
        wave=np.asarray(wave,dtype=np.float32)
        check(wave.ndim==1 and 0<len(wave)<=480000 and np.isfinite(wave).all(),"invalid_mono_16k")
        if np.max(np.abs(wave))<=1e-5:
            return np.zeros(len(self.labels))
        return self.from_frames(encode(self.wrapper,[wave])[0])

    def decide(self,wave,left,right):
        return self.compare(self.listen(wave),left,right)
