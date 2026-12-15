"""T02. Inference-only suffix audit for the unmodified R02 Engine.

Single worker, one engine. Neither the trigger nor candidate selection takes a
reference, source, row number, filename, or text hint. Crops never have targets.
"""
from __future__ import annotations
import copy
import math
import re
import time
import unicodedata

import numpy as np

SR = 16000
EOS, PAD = 151645, 151643
EXTRA_S = 4.0
PROBE_BATCH = 8
MARK = re.compile(r"\[(?:听不清|不确定)\]")
END = re.compile(r'[？！。.!?…][“”’」）"\s]*$')
ECHO = re.compile(r"(.)\1{3,}|(.{2,12}?)\2{2,}|(.{5,16}?)\3")
HIGH_RISK = re.compile(r"[不没无别未非否勿莫错改约点时年月日号斤元零一二三四五六七八九十百千万亿两幺\d]")
CLOCK = time.monotonic


def norm(raw):
    return "".join(c for c in unicodedata.normalize("NFKC",MARK.sub("",raw)).casefold() if c.isalnum())


def trigger(x, original):
    if original.get("status")!="ok" or original.get("used_parts") or original.get("check_incomplete"):
        return None
    if not 5.3*SR<=len(x)<=25*SR or not original.get("token_ids") or len(original["token_ids"])>52:
        return None
    raw = original["raw"].strip()
    count = len(norm(raw))
    if not 6<=count<=50 or ECHO.search(norm(raw)):
        return None
    hop = 320
    p = np.pad(x,(0,(-len(x))%hop)).reshape(-1,hop)
    rms = np.sqrt(np.mean(p*p,axis=1))
    active = np.flatnonzero(rms>max(1.e-5,.075*float(np.percentile(rms,95))))
    if len(active)<145:
        return None
    end = min(len(x),int(active[-1]+1)*hop)
    span = (end-int(active[0])*hop)/SR
    if span<4.6 or len(x)-end>SR:
        return None
    # A weak learned prior on output length, never a check on the reference.
    open_ended = not END.search(raw) and 17<=len(raw)<=23 and count/span<=4.2
    sparse = count/span<=2.95
    if not (open_ended or sparse):
        return None
    wide = end-round(min(5.4,.6*span)*SR)
    short = end-round(min(3.4,.36*span)*SR)
    if wide<0 or short-wide<.8*SR or np.sum(active*hop>=short)<42:
        return None
    return dict(wide=wide,short=short,kind="both" if sparse and open_ended else "sparse" if sparse else "open")


def grams(s):
    return {s[i:i+2] for i in range(len(s)-1)}


def anchor(base, wide, short):
    """At least four contiguous new characters near the end of both probes."""
    if any(len(s)<4 or ECHO.search(s) for s in (wide,short)):
        return ""
    # Allow one unmatched final particle or two characters on either probe.
    for size in range(min(24,len(wide),len(short)),3,-1):
        for gap in range(min(2,len(short)-size)+1):
            candidate=short[len(short)-gap-size:len(short)-gap]
            if (len(set(candidate))>=3 and candidate in wide[-size-2:]
                    and len(grams(candidate)-grams(base))>=2 and candidate not in base):
                return candidate
    return ""


def extension(base, wide, short, candidate, shared, sec):
    """Allow only complete natural output candidates, never a splice of text alternatives."""
    if not candidate.startswith(base):
        return "changed_prefix"
    add=candidate[len(base):]
    if not 4<=len(add)<=25 or shared not in add or len(candidate)>7*sec:
        return "weak_agreement"
    if HIGH_RISK.search(add):
        return "sensitive_addition"
    if ECHO.search(candidate) or len(grams(add)-grams(base))<max(3,math.ceil(.65*len(grams(add)))):
        return "repeat_risk"
    if not wide.endswith(add) or not short.endswith(add[-min(5,len(add)):]):
        return "unverified_addition"
    # A longer probe must confirm the transition too. An isolated tail cannot
    # establish the connection between an old prefix and a newly decoded ending.
    if base[-2:]+add not in wide:
        return "uncertain_transition"
    return "verify"


def full_decode(engine, waves, originals, deadline):
    """Re-decode the entire unchanged waveform with one optional EOS veto.

    No prefix is supplied to the decoder. The veto only applies on an exact
    match to the entire original token stream if the next choice is EOS.
    """
    import torch
    import transformers
    w=engine.w
    if CLOCK()>=deadline:
        return None
    prompt=w._build_text_prompt("",engine.cfg["lang"])
    z=w.processor(text=[prompt]*len(waves),audio=waves,padding=True,truncation=False,
                  return_tensors="pt").to(w.model.device).to(w.model.dtype)
    prefix=z.input_ids.shape[1]
    original=[r["token_ids"] for r in originals]
    caps=[min(80,len(ids)+28,math.ceil(len(x)/SR*engine.cfg["per_sec"])+18)
          for x,ids in zip(waves,original)]
    target=torch.full((len(waves),max(map(len,original))),PAD,dtype=torch.long,device=z.input_ids.device)
    for j,ids in enumerate(original):
        target[j,:len(ids)]=torch.tensor(ids,device=target.device)
    lengths=torch.tensor(list(map(len,original)),device=target.device)
    limits=torch.tensor(caps,device=target.device)
    vetoed=torch.zeros(len(waves),dtype=torch.bool,device=target.device)

    class Once(transformers.LogitsProcessor):
        def __call__(self,input_ids,scores):
            n=input_ids.shape[-1]-prefix
            if 0<n<=target.shape[-1]:
                same=(lengths==n) & (input_ids[:,prefix:]==target[:,:n]).all(-1)
                chosen=scores.argmax(-1)
                active=same & ((chosen==EOS)|(chosen==PAD))
                vetoed.logical_or_(active)
                scores[:,EOS].masked_fill_(active,-torch.inf)
                scores[:,PAD].masked_fill_(active,-torch.inf)
            return scores

    class Cap(transformers.StoppingCriteria):
        def __call__(self,input_ids,scores,**kwargs):
            return limits<=input_ids.shape[-1]-prefix

    if CLOCK()>=deadline:
        return None
    head=w.model.thinker.lm_head
    hook=head.register_forward_pre_hook(lambda m,a:(a[0][:,-1:,:],))
    try:
        out=w.model.generate(**z,max_new_tokens=max(caps),pad_token_id=PAD,eos_token_id=[EOS,PAD],
                             do_sample=False,max_time=max(.01,deadline-CLOCK()),
                             logits_processor=transformers.LogitsProcessorList([Once()]),
                             stopping_criteria=transformers.StoppingCriteriaList([Cap()]))
    finally:
        hook.remove()
    seq=out.sequences[:,prefix:].tolist()
    result=[]
    for row,old,cap,veto in zip(seq,original,caps,vetoed.tolist()):
        n=next((i for i,v in enumerate(row) if v in (EOS,PAD)),len(row))
        ids=row[:n]
        status=("cap" if n>=cap else "timeout" if n==len(row) or CLOCK()>=deadline else
                "control" if any(v>=PAD for v in ids) else
                "prefix" if ids[:len(old)]!=old else "ok")
        text=w.processor.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        result.append(dict(raw=text,token_ids=ids,tokens=n,status=status,vetoed=veto))
    return result


def contrast(engine,x,start,old,proposal,deadline):
    """Check full candidate support relative to a matched-duration muted suffix.

    This scores a hypothesis, never a crop label. Both versions keep every
    input position and the same output sequence. No samples are written back.
    """
    import torch
    import torch.nn.functional as F
    if CLOCK()>=deadline:
        return None
    muted=x.copy()
    muted[start:start+160]*=np.linspace(1.,0.,160,dtype=x.dtype)
    muted[start+160:]=0
    w=engine.w
    prompt=w._build_text_prompt("",engine.cfg["lang"])
    z=w.processor(text=[prompt,prompt],audio=[x,muted],padding=True,truncation=False,
                  return_tensors="pt").to(w.model.device).to(w.model.dtype)
    y=torch.tensor(proposal["token_ids"]+[EOS],device=z.input_ids.device,dtype=torch.long)
    inputs=torch.cat([z.input_ids,y[:-1].repeat(2,1)],dim=1)
    t=w.model.thinker
    hook=t.lm_head.register_forward_pre_hook(lambda m,a:(a[0][:,-len(y):,:],))
    try:
        logits=t(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                 input_features=z.input_features,feature_attention_mask=z.feature_attention_mask,
                 use_cache=False).logits
    finally:
        hook.remove()
    losses=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),y.repeat(2),reduction="none")
    loss=losses.view(2,-1).cpu().numpy().astype(float)
    if not np.isfinite(loss).all() or CLOCK()>=deadline:
        return None
    n=len(old["token_ids"])
    d=loss[1,:-1]-loss[0,:-1]
    addition=d[n:]
    if not len(addition):
        return None
    stats=dict(delta=float(addition.mean()),relative=float(addition.mean()-max(0,d[:n].mean())),
               tokens_supported=int((addition>=.2).sum()),added_tokens=len(addition),
               added_nll=float(loss[0,n:-1].mean()),end_nll=float(loss[0,-1]))
    good=(stats["relative"]>=.35 and stats["tokens_supported"]>=max(2,math.ceil(.4*len(addition)))
          and stats["added_nll"]<=1.5 and stats["end_nll"]<=1.5)
    return stats,good,np.exp(-loss[0,:-1]).tolist()


def accepted(original, proposal, probabilities, tokenizer, cfg):
    from engine import render
    hyp,_=render(tokenizer,proposal["token_ids"],probabilities,"ok",cfg)
    if norm(hyp)!=norm(proposal["raw"]) or not proposal["raw"].startswith(original["raw"]):
        return None
    if not hyp.startswith("[不确定]"):
        hyp="[不确定]"+hyp
    return dict(raw=proposal["raw"],token_ids=proposal["token_ids"],tokens=proposal["tokens"],
                hyp=hyp,prob=probabilities,status="ok",empty=False)


def finish(original, data, revised=None):
    # Do not alter the object supplied by the original engine. Preserve all
    # original warnings, IDs, token confidence, raw whole result and pause checks.
    result=dict(original)
    if revised is not None:
        result.update(revised)
        data["decision"]="candidate"
    elif data.get("anchor"):
        if not original["hyp"].endswith("[不确定]"):
            result["hyp"]+="[不确定]"
        data["decision"]="flag"
    else:
        data["decision"]="keep"
    result["suffix"]=dict(data,original=original)
    return result


def one_block(engine, waves, originals, checks):
    deadline=CLOCK()+EXTRA_S
    notes=[dict(trigger=c["kind"],starts=[c["wide"],c["short"]],reason="no_shared_tail") for c in checks]
    slices=[x[c[k]:] for x,c in zip(waves,checks) for k in ("wide","short")]
    # A shallow copy only changes a local decode timeout; weights and tokenizer
    # are shared. No change to the policy of the original Engine.
    probe=copy.copy(engine)
    probe.cfg=dict(engine.cfg,deadline=max(.01,deadline-CLOCK()))
    results=probe.batch(slices,diagnostic=True)
    todo=[]
    for i,(old,d) in enumerate(zip(originals,notes)):
        probes=results[2*i:2*i+2]
        d["probes"]=[{k:p[k] for k in ("status","raw","tokens")} for p in probes]
        if any(p["status"]!="ok" or p.get("empty") for p in probes):
            d["reason"]="probe_failed"
            continue
        wide,short=(norm(p["raw"]) for p in probes)
        d["anchor"]=anchor(norm(old["raw"]),wide,short)
        if d["anchor"]:
            todo.append(i)
            d["reason"]="deadline"
    proposals=full_decode(engine,[waves[i] for i in todo],[originals[i] for i in todo],deadline) if todo else None
    chosen={}
    for i,p in zip(todo,proposals or []):
        old=originals[i]
        d=notes[i]
        d["candidate"]=p
        if p["status"]!="ok":
            d["reason"]="proposal_"+p["status"]
            continue
        probes=[norm(r["raw"]) for r in d["probes"]]
        reason=extension(norm(old["raw"]),*probes,norm(p["raw"]),d["anchor"],len(waves[i])/SR)
        d["reason"]=reason
        if reason!="verify":
            continue
        check=contrast(engine,waves[i],checks[i]["short"],old,p,deadline)
        if check is None:
            d["reason"]="deadline"
            continue
        d["support"],ok,probabilities=check
        if not ok:
            d["reason"]="failed_contrast"
            continue
        alt=accepted(old,p,probabilities,engine.w.processor.tokenizer,engine.cfg)
        if alt is None:
            d["reason"]="raw_prefix"
            continue
        chosen[i]=alt
        d["reason"]="verified"
    result=[]
    for j,(old,d) in enumerate(zip(originals,notes)):
        d["batch_wall_s"]=round(CLOCK()-(deadline-EXTRA_S),5)
        d["batch_size"]=len(originals)
        result.append(finish(old,d,chosen.get(j)))
    return result


def review(engine,xs,originals):
    import torch
    out=list(originals)
    chosen=[(i,c) for i,(x,row) in enumerate(zip(xs,originals,strict=True)) if (c:=trigger(x,row))]
    with torch.inference_mode():
        for k in range(0,len(chosen),PROBE_BATCH):
            block=chosen[k:k+PROBE_BATCH]
            jobs=[i for i,_ in block]
            try:
                new=one_block(engine,[xs[i] for i in jobs],[originals[i] for i in jobs],[c for _,c in block])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                new=[finish(originals[i],dict(trigger=c["kind"],reason="oom")) for i,c in block]
            for i,r in zip(jobs,new,strict=True):
                out[i]=r
    return out


class SuffixMixin:
    def recognize(self,xs,diagnostic=False):
        start=CLOCK()
        rows=super().recognize(xs,diagnostic=True)
        middle=CLOCK()
        output=review(self,xs,rows)
        end=CLOCK()
        self.last_suffix_timing=dict(base_s=round(middle-start,6),extra_s=round(end-middle,6),
                                     segments=len(xs),triggers=sum("suffix" in r for r in output))
        if not diagnostic:
            output=[r if "suffix" in r else {k:v for k,v in r.items() if k not in
                    ("prob","raw","token_ids","whole_hyp")} for r in output]
        return output


def from_engine(engine):
    """No reloading. Exclusive single-worker mode, accept.Engine subclass."""
    from engine import Engine
    if not isinstance(engine,Engine) or isinstance(engine,SuffixMixin):
        raise TypeError("Expected an unmodified R02 Engine")
    class SuffixEngine(SuffixMixin,Engine):
        pass
    instance=SuffixEngine.__new__(SuffixEngine)
    instance.__dict__.update(engine.__dict__)
    return instance


def factory():
    import accept
    return from_engine(accept.make("release",3600,480))
