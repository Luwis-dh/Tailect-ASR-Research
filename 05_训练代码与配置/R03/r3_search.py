"""R03 validation-only, single-request bounded N-best search and acoustic contrast scoring.
No transcript or reference is accepted by search(), beam_candidates(), or choose().
"""
import argparse
from collections import Counter,defaultdict
import difflib
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

for root in (Path.cwd(),Path(__file__).resolve().parents[2]/"03_子Agent研究成果"):
    if (root/"R02_metrics.py").is_file() and str(root) not in sys.path:sys.path.append(str(root))
import R02_metrics as met

SR=16000
STEP,EXTRA=3600,480
EOS,PAD=151645,151643
SEED=39041
MAX_OUTPUT=192
REPEAT=re.compile(r"(.)\1{4,}|(.{2,20}?)\2{2,}|(.{4,24}?)\3")
CRITICAL=re.compile(r"[不没无别未非否勿莫错改约点时年月日号斤元零一二三四五六七八九十百千万亿两幺0-9]")
TIME=time.monotonic


def require(ok,why):
    if not ok:raise ValueError(why)


def from_wrapper(wrapper,cfg=None):
    """Adapt a caller-owned R02 or R03 Qwen wrapper. Exclusive access is required."""
    from engine import Engine
    return Engine(wrapper=wrapper,cfg=cfg)


def clean(raw):
    return met.MARK.sub("",raw).strip()


def sync(engine):
    device=engine.w.model.device
    if torch.device(device).type=="cuda":torch.cuda.synchronize(device)


def encode_inputs(engine,waves):
    w=engine.w
    prompt=w._build_text_prompt("",engine.cfg["lang"])
    z=w.processor(text=[prompt]*len(waves),audio=waves,padding=True,truncation=False,return_tensors="pt")
    return z.to(w.model.device).to(w.model.dtype)


def ablations(x):
    """Keep all frame positions. Suppress one contiguous voice-quantile interval at a time."""
    hop=320
    env=np.sqrt(np.mean(np.pad(x,(0,(-len(x))%hop)).reshape(-1,hop)**2,axis=1))
    active=np.flatnonzero(env>max(1.e-5,.075*float(np.percentile(env,95))))
    if len(active)<18:return [x],[]
    k=min(4,max(2,len(active)//32))
    edges=[int(active[0]*hop)]
    for i in range(1,k):
        j=len(active)*i//k
        edges.append(int((int(active[j-1])+int(active[j])+1)*hop//2))
    edges.append(min(len(x),int(active[-1]+1)*hop))
    samples=[x]
    spans=[]
    for a,b in zip(edges,edges[1:]):
        y=x.copy()
        taper=min(80,(b-a)//4)
        if taper:
            f=np.linspace(1.,0.,taper,dtype=x.dtype)
            y[a:a+taper]*=f
            y[b-taper:b]*=f[::-1]
        y[a+taper:b-taper]=0.
        samples.append(y)
        spans.append([a,b])
    return samples,spans


def decode_beams(tok,seq,cap,expired):
    records=[]
    for j,ids in enumerate(seq):
        n=next((i for i,v in enumerate(ids) if v in (EOS,PAD)),len(ids))
        body=ids[:n]
        text=tok.decode(body,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        # Conservative on forced termination: finalization can append a synthetic EOS.
        status=("timeout" if expired else "cap" if n>=cap or n==len(ids) else
                "empty" if not met.norm(text) else "control" if any(v>=PAD for v in body) else "ok")
        records.append(dict(rank=j+1,hyp=text,status=status,tokens=n))
    return records


@torch.inference_mode()
def beam_candidates(engine,x,width,deadline):
    require(2<=width<=5,"beam width out of range")
    w=engine.w
    z=encode_inputs(engine,[x])
    prefix=z.input_ids.shape[1]
    cap=min(MAX_OUTPUT,max(32,math.ceil(len(x)/SR*engine.cfg["per_sec"])+18))
    remaining=deadline-TIME()
    if remaining<=0:return [],"timeout"
    head=w.model.thinker.lm_head
    hook=head.register_forward_pre_hook(lambda layer,args:(args[0][:,-1:,:],))
    try:
        out=w.model.generate(**z,num_beams=width,num_return_sequences=width,max_new_tokens=cap,
                             do_sample=False,length_penalty=.75,early_stopping=True,
                             pad_token_id=PAD,eos_token_id=[EOS,PAD],max_time=remaining)
    finally:
        hook.remove()
    seq=out.sequences[:,prefix:].tolist()
    expired=TIME()>=deadline
    records=decode_beams(w.processor.tokenizer,seq,cap,expired)
    require(len(records)==width,"beam output size mismatch")
    return records,"timeout" if expired else "ok"


def evidence(nll,content):
    """B rows of token NLLs: unmasked followed by K ablations, including EOS.
    A monotone DP gives each bin and each lexical token at most one unit of credit.
    """
    require(nll.ndim==2 and nll.shape[1]==len(content)+1 and nll.shape[0]>=3 and np.isfinite(nll).all(),"invalid NLL matrix")
    base=nll[0]
    delta=nll[1:,:-1]-base[:-1]
    relative=delta-.5*np.maximum(0,np.median(delta,axis=0,keepdims=True))
    weight=np.tanh(np.clip(relative,0,12)/1.25)
    weight[:,~np.asarray(content,dtype=bool)]=0.
    k,n=weight.shape
    dp=np.zeros((k+1,n+1),dtype=float)
    for i in range(1,k+1):
        for j in range(1,n+1):
            dp[i,j]=max(dp[i-1,j],dp[i,j-1],dp[i-1,j-1]+weight[i-1,j-1])
    support=weight.max(axis=0)
    return dict(coverage=round(float(dp[-1,-1]/k),6),nll=round(float(base.mean()),6),
                eos_nll=round(float(base[-1]),6),support=support.round(5).tolist(),
                per_token_nll=base[:-1].round(5).tolist(),by_bin=weight.max(axis=1).round(5).tolist())


def target_ids(tok,hyp):
    ids=tok.encode(clean(hyp),add_special_tokens=False)
    if not ids or len(ids)>MAX_OUTPUT or any(i>=PAD for i in ids):return None
    return ids


@torch.inference_mode()
def feature_prefix(engine,waves):
    """Encode the K+1 equally long acoustic controls exactly once for all candidates."""
    z=encode_inputs(engine,waves)
    t=engine.w.model.thinker
    ids=z["input_ids"]
    require(bool(z["attention_mask"].bool().all()),"equal-length prefix padding")
    require(bool((ids[:,-1]==151704).all()),"forced-language prompt required")
    prompt=t.get_input_embeddings()(ids)
    audio=t.get_audio_features(z["input_features"],feature_attention_mask=z["feature_attention_mask"])
    mask=ids.eq(t.config.audio_token_id)
    require(int(mask.sum())==len(audio) and audio.ndim==2 and audio.shape[-1]==prompt.shape[-1],"audio feature shape mismatch")
    return prompt.masked_scatter(mask.unsqueeze(-1).expand_as(prompt),audio.to(prompt.device,prompt.dtype))


@torch.inference_mode()
def score_ids(t,prefix,ids,deadline):
    """Causal teacher forcing. Position P-1 predicts token 0, P+N-1 predicts EOS."""
    y=torch.tensor(ids+[EOS],device=prefix.device,dtype=torch.long)
    body=t.get_input_embeddings()(y[:-1]).unsqueeze(0).expand(prefix.shape[0],-1,-1)
    whole=torch.cat([prefix,body],dim=1)
    # No padding in this block. Qwen3-ASR uses the same three increasing positions on all axes.
    states=t.model(inputs_embeds=whole,use_cache=False).last_hidden_state[:,prefix.shape[1]-1:,:]
    require(states.shape[:2]==(len(prefix),len(y)),"teacher-forcing alignment")
    cells=states.reshape(-1,states.shape[-1])
    labels=y.repeat(len(prefix))
    chunks=[]
    for a in range(0,len(cells),128):
        if TIME()>=deadline:return None
        logits=t.lm_head(cells[a:a+128]).float()
        chunks.append(F.cross_entropy(logits,labels[a:a+128],reduction="none"))
    return torch.cat(chunks).view(len(prefix),len(y)).cpu().numpy()


def signals(hyp):
    s=met.norm(hyp)
    nums,facts=met.numbers(hyp)
    return (len(met.NEG.findall(s)),len(met.CORR.findall(s)),len(met.APPROX.findall(s)),nums,facts)


def preserves(source,target):
    return all(a<=b for a,b in zip(source[:3],target[:3])) and all(
        met.lcs_size(a,b)==len(a) for a,b in zip(source[3:],target[3:]))


def gate(base,cand):
    s,u=met.norm(base["hyp"]),met.norm(cand["hyp"])
    if s==u:return "same"
    if not u:return "empty"
    if any(m.group() not in s for m in REPEAT.finditer(u)):return "new_repeat"
    before,after=signals(base["hyp"]),signals(cand["hyp"])
    if not preserves(before,after):return "lost_event"
    if cand["coverage"]+.075<base["coverage"]:return "coverage_down"
    if cand["nll"]>base["nll"]+.15:return "nll_down"
    adds=before!=after
    matcher=difflib.SequenceMatcher(None,base["ids"],cand["ids"],autojunk=False)
    changed=[]
    for op,a,b,c,d in matcher.get_opcodes():
        if op=="equal":continue
        if op=="delete" and (b-a>=3 or max(base["support"][a:b],default=0.)>.32):
            return "supported_deletion"
        if d>c:
            block=cand["support"][c:d]
            changed.extend(block)
            if max(block,default=0.)<(.40 if adds else .20):return "weak_change"
            if adds and any(c<=j<d and cand["support"][j]<.30 for j in cand.get("critical_tokens",[])):
                return "weak_event"
            if d-c>=4 and sum(v>=.2 for v in block)<math.ceil((d-c)/4):return "weak_span"
    if adds and (not changed or cand["coverage"]<base["coverage"]):return "weak_event"
    return "pass"


def choose(entries):
    """Only complete original hypotheses are selectable. No text edits or synthesis."""
    base=entries[0]
    for rec in entries:
        rec["score"]=round(-rec["nll"]+.65*rec["coverage"],6)
        rec["gate"]="baseline" if rec is base else gate(base,rec)
    allowed=[(i,r) for i,r in enumerate(entries) if r["gate"] in ("pass","baseline")]
    best=max(allowed,key=lambda ir:ir[1]["score"])[0]
    # A small margin avoids switching on near ties.
    return best if entries[best]["score"]>base["score"]+.03 else 0


def normalize_entry(x):
    return dict(rank=0,status=x["status"],hyp=x["hyp"],tokens=int(x.get("tokens",0)),
                used_parts=bool(x.get("used_parts")),pause_check=int(x.get("pause_check",0)))


@torch.inference_mode()
def extra_search(engine,x,base,result,width,deadline,begin):
    alt_deadline=begin+.72*(deadline-begin)
    candidates,state=beam_candidates(engine,x,width,alt_deadline)
    result["beams"]=candidates
    result["beam_wall"]=round(TIME()-begin,6)
    if state!="ok":return state
    pool=[base]
    texts={met.norm(base["hyp"])}
    for cand in candidates:
        if cand["status"]!="ok":continue
        key=met.norm(cand["hyp"])
        if key in texts:continue
        texts.add(key)
        pool.append(cand)
    if len(pool)==1:
        return "no_variant" if any(c["status"]=="ok" for c in candidates) else "no_complete_beam"
    if TIME()>=deadline:return "timeout"
    tok=engine.w.processor.tokenizer
    waves,spans=ablations(x)
    result["bins"]=spans
    if len(spans)<2:return "low_activity"
    prefix=feature_prefix(engine,waves)
    items=[]
    t=engine.w.model.thinker
    for cand in pool:
        ids=target_ids(tok,cand["hyp"])
        if ids is None:
            if cand is base:return "invalid_baseline"
            continue
        if TIME()>=deadline:return "timeout"
        nll=score_ids(t,prefix,ids,deadline)
        if nll is None:return "timeout"
        pieces=[tok.decode([i],skip_special_tokens=True,clean_up_tokenization_spaces=False) for i in ids]
        content=[any(c.isalnum() or c=="\ufffd" for c in piece) for piece in pieces]
        critical=[i for i,piece in enumerate(pieces) if CRITICAL.search(piece)]
        items.append(dict(**cand,ids=ids,critical_tokens=critical,**evidence(nll,content)))
    if TIME()>=deadline:return "timeout"
    pick=choose(items)
    result["scored"]=items
    if not pick:return "ok"
    from engine import render
    winner=items[pick]
    probs=np.exp(-np.asarray(winner["per_token_nll"])).tolist()
    hyp,_=render(tok,winner["ids"],probs,"ok",engine.cfg)
    if met.norm(hyp)!=met.norm(winner["hyp"]):return "render_mismatch"
    if (signals(base["hyp"])!=signals(hyp) or met.MARK.search(base["hyp"])) and not met.MARK.search(hyp):
        hyp="[不确定]"+hyp
    result["choice"]=dict(rank=winner["rank"],hyp=hyp,status="ok",tokens=len(winner["ids"]))
    return "ok"


@torch.inference_mode()
def search(engine,x,beam=3,budget=5.0):
    """One isolated 16 kHz float waveform. Budget is additional soft time after baseline."""
    require(2<=beam<=5 and .2<=budget<=15,"invalid search limits")
    require(engine.cfg["lang"]=="Tiantai","fixed Tiantai prompt required")
    x=np.asarray(x,dtype=np.float32)
    require(x.ndim==1 and 0<len(x)<=30*SR and np.isfinite(x).all(),"expected a full 0-30 second waveform")
    sync(engine)
    t0=TIME()
    y=engine.recognize([x],diagnostic=False)[0]
    sync(engine)
    t1=TIME()
    base=normalize_entry(y)
    result=dict(baseline=base,choice=dict(base),beams=[],scored=[],bins=[],beam_wall=0.,
                baseline_wall=round(t1-t0,6),sec=round(len(x)/SR,6))
    if base["status"]!="ok" or not met.norm(base["hyp"]):
        status="baseline_incomplete"
    elif base["tokens"]>MAX_OUTPUT:
        status="baseline_too_long"
    else:
        try:
            status=extra_search(engine,x,base,result,beam,t1+budget,t1)
            sync(engine)
        except torch.cuda.OutOfMemoryError:
            status="oom"
        if status=="oom":
            torch.cuda.empty_cache()
    t2=TIME()
    if t2-t1>budget and status!="oom":status="timeout"
    if status not in ("ok","no_variant"):result["choice"]=dict(base)
    result.update(search_status=status,extra_wall=round(t2-t1,6),total_wall=round(t2-t0,6),
                  rerank_wall=round(max(0.,t2-t1-result["beam_wall"]),6),
                  changed=result["choice"]["rank"]>0,
                  incomplete=bool(status not in ("ok","no_variant") or any(c["status"]!="ok" for c in result["beams"])))
    return result


def choose_subset(rows,n,seed,ids_file=None):
    require(len(rows)==487 and len({r["id"] for r in rows})==487 and all(re.fullmatch(r"validation-[1-9]\d*",r["id"]) for r in rows),"need frozen 487-row development roster")
    kept=[r for r in rows if .5<=r["sec"]<=25]
    if ids_file:
        raw=ids_file.read_text(encoding="utf-8-sig").strip()
        ids=json.loads(raw) if raw.startswith("[") else raw.split()
        require(isinstance(ids,list) and ids,"expected validation IDs")
        ids=[f"validation-{i}" if str(i).isdigit() else str(i) for i in ids]
        index={r["id"]:r for r in kept}
        require(len(set(ids))==len(ids) and set(ids)<=index.keys(),"IDs outside development roster or duration range")
        return [index[k] for k in ids]
    # Source and event stratification before any decoding. No candidate-dependent mining.
    groups=defaultdict(list)
    for r in kept:
        neg,corr,approx,num,_=signals(r["ref"])
        typ="correction" if corr else "approx" if approx else "neg" if neg else "number" if num else "long" if r["sec"]>=8 else "other"
        groups[typ].append(r)
    rng=random.Random(seed)
    for bucket in groups.values():rng.shuffle(bucket)
    result=[]
    counts=Counter()
    require(0<n<=len(kept),"invalid --n")
    while len(result)<n:
        for typ in ("correction","neg","number","approx","long","other","other"):
            if not groups[typ]:continue
            r=min(groups[typ],key=lambda v:counts[v["group"]])
            groups[typ].remove(r)
            counts[r["group"]]+=1
            result.append(r)
            if len(result)==n:break
    return result


def reference_score(ref,c):
    return met.score(dict(ref=ref,hyp=c["hyp"],status=c["status"]))


def assess(result,ref):
    # No decoder or reranker sees this function's reference argument.
    items=[result["baseline"]]+[c for c in result["beams"] if c["status"]=="ok"]
    by_rank={v["rank"]:reference_score(ref,v) for v in items}
    eligible={c["rank"] for c in result["scored"] if c.get("gate")=="pass"}|{0}
    if result["search_status"]!="ok":eligible={0}
    oracle=min(by_rank,key=lambda i:by_rank[i]["errors"])
    valid=min((i for i in by_rank if i in eligible),key=lambda i:by_rank[i]["errors"])
    top=1 if 1 in by_rank else 0
    picked=result["choice"]["rank"]
    require(picked in by_rank,"invalid pick")
    ranks=dict(baseline=0,beam1=top,selected=picked,oracle=oracle,oracle_allowed=valid)
    scores={name:by_rank[i] for name,i in ranks.items()}
    scores["selected"]=reference_score(ref,result["choice"])
    floor={f:min(v[f] for v in by_rank.values()) for f in ("delete","insert","errors","drop6","half","echo","neg_miss","correction_miss","number_miss","fact_miss","approx_miss")}
    return scores,dict(ranks=ranks,per_rank=by_rank,component_min=floor)


def metrics_summary(scores,keys):
    totals={f:sum(scores[k][f] for k in keys) for f in scores[keys[0]]}
    return dict(counts=totals,rates={field:met.ratio(totals[a],totals[b]) for field,(a,b) in met.RATES.items()})


def summarize(rows,outputs,boot,seed):
    keys=[r["id"] for r in rows]
    require(set(keys)==outputs.keys() and len(keys)==len(outputs),"incomplete evaluation")
    system=defaultdict(dict)
    diag={}
    groups=defaultdict(list)
    for r in rows:
        k=r["id"]
        by_model,info=assess(outputs[k],r["ref"])
        for name,metrics in by_model.items():system[name][k]=metrics
        diag[k]=dict(ref=r["ref"],group=r["group"],**info)
        groups[r["group"]].append(k)
    selection=Counter(z["choice"]["rank"] for z in outputs.values())
    summary=dict(n=len(rows),selection_by_rank=dict(selection),
                 baseline_status=dict(Counter(v["baseline"]["status"] for v in outputs.values())),
                 search_status=dict(Counter(v["search_status"] for v in outputs.values())),
                 beam_status=dict(Counter(c["status"] for v in outputs.values() for c in v["beams"])),
                 gate=dict(Counter(c["gate"] for v in outputs.values() for c in v["scored"])),
                 unique_completed=dict(Counter(len({met.norm(c["hyp"]) for c in [z["baseline"]]+z["beams"] if c["status"]=="ok"}) for z in outputs.values())),
                 changed=sum(v["changed"] for v in outputs.values()),incomplete=sum(v["incomplete"] for v in outputs.values()),
                 timings={name:met.tails([v[name] for v in outputs.values()]) for name in ("baseline_wall","extra_wall","beam_wall","rerank_wall","total_wall")},
                 total_over_baseline=met.ratio(sum(v["total_wall"] for v in outputs.values()),sum(v["baseline_wall"] for v in outputs.values())),
                 component_min={k:sum(v["component_min"][k] for v in diag.values()) for k in next(iter(diag.values()))["component_min"]},
                 models={},paired={},groups={},cases=[])
    for i,k in enumerate(keys):
        v=outputs[k]
        bm=system["baseline"][k]
        summary["cases"].append(dict(index=i+1,alias=met.alias(k),sec=v["sec"],status=v["search_status"],
            baseline_status=v["baseline"]["status"],incomplete=v["incomplete"],
            beams=[c["status"] for c in v["beams"]],choice=v["choice"]["rank"],
            **{name:v[name] for name in ("baseline_wall","extra_wall","beam_wall","rerank_wall","total_wall")},
            deltas={model:{f:system[model][k][f]-bm[f] for f in ("errors","delete","insert","neg_miss","number_miss","correction_miss")}
                    for model in ("selected","oracle","beam1")}))
    dummy={name:{r["id"]:dict(group=r["group"]) for r in rows} for name in system}
    for name,scores in system.items():
        summary["models"][name]=metrics_summary(scores,keys)
        if name!="baseline":
            summary["paired"][name+"_minus_baseline"]=met.paired(keys,name,"baseline",dummy,system,boot,seed)
    for source,indices in groups.items():
        summary["groups"][source]={name:dict(n=len(indices),**{k:v for k,v in metrics_summary(system[name],indices)["rates"].items() if k in ("cer","del","ins","neg","number","drop6")}) for name in system}
    return summary,diag


def canonical(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":"))


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def filehash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,obj):
    fd,tmp=tempfile.mkstemp(dir=p.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf8") as f:f.write(canonical(obj)+"\n")
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def feature_model(factory):
    if not factory:return None
    m=re.fullmatch(r"([A-Za-z_][\w.]*)[:]([A-Za-z_]\w*)",factory)
    require(m,"expected --factory module:function")
    fn=getattr(importlib.import_module(m.group(1)),m.group(2))
    require(callable(fn),"callable factory required")
    return fn


def run(args):
    import accept
    os.umask(0o077)
    require(2<=args.beam<=5 and .2<=args.budget<=15 and args.boot>=0,"invalid limits")
    require(not args.out.is_symlink(),"output may not be a symlink")
    args.out.mkdir(parents=True,exist_ok=True,mode=0o700)
    bind=args.out/"binding.json"
    cache=args.out/"candidates_private.json"
    require(bind.is_file() or not list(args.out.iterdir()),"new output must be empty")
    rows=choose_subset(accept.roster("validation","dev",STEP,EXTRA),args.n,args.seed,args.ids)
    fn=feature_model(args.factory)
    if fn:
        require(args.model_id and re.fullmatch(r"[A-Za-z0-9_.-]+",args.model_id),"supply the checkpoint digest as --model-id")
        model=dict(factory=args.factory,source=filehash(inspect.getsourcefile(fn)),model_id=args.model_id)
    else:
        model=dict(model_id="release",release=filehash(accept.DEP/"MODEL.json"),policy=filehash(accept.DEP/"policy.json"))
    cfg=dict(scope="dev",n=len(rows),step=STEP,extra=EXTRA,seed=args.seed,beam=args.beam,budget=args.budget,
             model=model,script=filehash(__file__),metrics=filehash(met.__file__),engine=filehash(inspect.getsourcefile(accept.Engine)),
             accept=filehash(accept.__file__),selection=digest([[r["id"],r["group"],r["sec"],r["ref"]] for r in rows]))
    if bind.exists():require(json.loads(bind.read_text(encoding="utf8"))==cfg,"binding mismatch, use a new directory")
    else:write(bind,cfg)
    write(args.out/"selection_private.json",[x["id"] for x in rows])
    print("[R03 SEARCH]",len(rows),args.beam,args.budget,cfg["selection"],flush=True)
    if args.plan_only:return
    outputs=json.loads(cache.read_text(encoding="utf8")) if cache.exists() else {}
    require(outputs.keys()<={r["id"] for r in rows},"foreign predictions")
    if args.score_only:require(len(outputs)==len(rows),"incomplete cache")
    if len(outputs)<len(rows):
        engine=fn() if fn else accept.make("release",STEP,EXTRA)
        require(hasattr(engine,"recognize") and hasattr(engine,"w"),"R02-like Engine needed")
        warm=min(rows,key=lambda r:abs(r["sec"]-3))
        x=accept.read_audio(warm["a"])
        info=search(engine,x,args.beam,args.budget)
        print("[WARM]",info["baseline_wall"],info["total_wall"],info["search_status"],flush=True)
        torch.cuda.reset_peak_memory_stats()
        start=TIME()
        for i,row in enumerate(rows):
            if row["id"] in outputs:continue
            x=accept.read_audio(row["a"])
            require(abs(len(x)/SR-row["sec"])<.01,"duration mismatch")
            v=search(engine,x,args.beam,args.budget)
            v["peak_mib"]=int(torch.cuda.max_memory_allocated()/2**20)
            v["audio_sha256"]=hashlib.sha256(x.tobytes()).hexdigest()
            outputs[row["id"]]=v
            write(cache,outputs)
            print("[ITEM]",i+1,len(rows),v["baseline_wall"],v["total_wall"],v["choice"]["rank"],v["search_status"],flush=True)
            write(args.out/"progress.json",dict(step=len(outputs),total=len(rows),ts=time.time(),wall=round(TIME()-start,3)))
    summary,diag=summarize(rows,outputs,args.boot,args.seed)
    summary.update(binding=cfg,boot=args.boot,peak_mib=max(v["peak_mib"] for v in outputs.values()),outputs_sha256=filehash(cache))
    write(args.out/"oracle_private.json",diag)
    write(args.out/"summary.json",summary)
    print("[DONE]",summary["changed"],summary["incomplete"],summary["total_over_baseline"],flush=True)


def selftest():
    """Generated data and mock CPU tensors. No corpus, CUDA, network, or weights."""
    from types import SimpleNamespace as NS
    torch.set_num_threads(1)
    x=np.sin(np.arange(2*SR,dtype=np.float32)*.085)*.30
    controls,spans=ablations(x)
    assert len(spans)==3 and all(len(y)==len(x) for y in controls)
    assert all(np.array_equal(y[:a],x[:a]) and np.array_equal(y[b:],x[b:]) and not np.array_equal(y,x)
               for y,(a,b) in zip(controls[1:],spans))
    assert not ablations(np.zeros_like(x))[1]
    # Monotone order gets more coverage than the same peaks in reverse.
    good=np.array([[.1,.2,.3],[4.,.2,.3],[.1,4.,.3]])
    bad=good[[0,2,1]]
    assert evidence(good,[True,True])["coverage"]>evidence(bad,[True,True])["coverage"]
    assert evidence(good,[False,False])["coverage"]==0
    def c(hyp,rank=0,nll=.3,coverage=.45,strength=.9):
        ids=[ord(a) for a in hyp]
        return dict(hyp=hyp,rank=rank,nll=nll,coverage=coverage,ids=ids,support=[strength]*len(ids),
                    critical_tokens=[i for i,u in enumerate(hyp) if CRITICAL.search(u)])
    assert gate(c("我没有来"),c("我来了"))=="lost_event"
    assert gate(c("约三点"),c("约四点"))=="lost_event"
    assert gate(c("三点不对四点"),c("四点"))=="lost_event"
    assert gate(c("等我"),c("等我等我等我"))=="new_repeat"
    assert gate(c("我来了"),c("我没来了",strength=.05))=="weak_change"
    assert choose([c("下午四点"),c("下午四点左右",1,.12,.7)])==1
    assert choose([c("下午四点"),c("下午三点",1,.01,.95)])==0
    assert choose([c("明天开会"),c("明天开会决定下一年度的计划",1,.1,.9,.02)])==0
    assert choose([c("明天开会"),c("明天散会",1,.29,.45)])==0
    class Tokenizer:
        def encode(self,t,**kw):return [ord(u) for u in t]
        def decode(self,ids,**kw):return "".join(chr(i) for i in ids if i<PAD)
    tok=Tokenizer()
    assert [v["status"] for v in decode_beams(tok,[[55,EOS],[66,77],[EOS,PAD]],2,False)]==["ok","cap","empty"]
    assert decode_beams(tok,[[55,EOS]],3,True)[0]["status"]=="timeout"
    class Batch(dict):
        def to(self,*args):return self
        def __getattr__(self,k):return self[k]
    class Processor:
        tokenizer=tok
        def __call__(self,text,audio,**kw):
            b=len(audio)
            return Batch(input_ids=torch.tensor([[7,151676,151676,151704]]*b,dtype=torch.long),
                         attention_mask=torch.ones(b,4,dtype=torch.long),
                         feature_attention_mask=torch.ones(b,2,dtype=torch.long),
                         input_features=torch.ones(b,2,2))
    class Head(torch.nn.Module):
        def forward(self,z):
            logits=torch.zeros(*z.shape[:-1],EOS+1)
            # Arbitrary CPU-only alignment sentinel. Prompt ends with hidden 1.
            logits[...,EOS]=z[...,0]
            logits[...,ord("今")]=z[...,0]*2
            return logits
    class Thinker:
        config=NS(audio_token_id=151676)
        lm_head=Head()
        def get_input_embeddings(self):
            return lambda ids:torch.stack([ids.eq(151704).float(),ids.eq(151676).float()],dim=-1)
        def get_audio_features(self,f,**kw):return torch.full((len(f)*2,2),.5)
        def model(self,inputs_embeds,**kw):return NS(last_hidden_state=inputs_embeds)
    class Model:
        thinker=Thinker()
        device=torch.device("cpu")
        dtype=torch.float32
        def generate(self,input_ids,**kw):
            assert kw["num_return_sequences"]==2
            assert self.thinker.lm_head(torch.ones(1,4,2)).shape[1]==1
            return NS(sequences=torch.tensor([input_ids[0].tolist()+[ord("今"),ord(u),EOS] for u in ("天","夜")]))
    w=NS(processor=Processor(),model=Model(),_build_text_prompt=lambda *a:"fake")
    e=NS(w=w,cfg=dict(lang="Tiantai",per_sec=9),
         recognize=lambda xs,**kw:[dict(hyp="今天",tokens=2,status="ok")])
    prefix=feature_prefix(e,controls)
    assert prefix.shape==(len(controls),4,2)
    assert torch.all(prefix[:,1:3,:]==.5)
    nll=score_ids(w.model.thinker,prefix,tok.encode("今天"),TIME()+15)
    assert nll.shape==(len(controls),3)
    assert nll[0,0]+1.9<nll[0,1] and abs(nll[0,1]-nll[0,2])<.001
    assert score_ids(w.model.thinker,prefix,[22],TIME()-1) is None
    result=search(e,x,beam=2,budget=10)
    assert result["search_status"]=="ok" and not result["changed"]
    assert result["choice"]["hyp"]=="今天" and len(result["scored"])==2
    assert not w.model.thinker.lm_head._forward_pre_hooks
    scores,diag=assess(result,"今夜")
    assert scores["selected"]["errors"]==1 and scores["oracle"]["errors"]==0 and scores["oracle_allowed"]["errors"]==1
    e.recognize=lambda xs,**kw:[dict(hyp="[听不清]",tokens=0,status="timeout")]
    fail=search(e,x,beam=2,budget=10)
    assert fail["incomplete"] and fail["search_status"]=="baseline_incomplete" and not fail["beams"]
    rows=[dict(id=f"validation-{i+1}",ref="今夜",group="generated",sec=2.) for i in range(487)]
    selected=choose_subset(rows,2,SEED)
    data={r["id"]:o for r,o in zip(selected,(result,fail))}
    summary,diag=summarize(selected,data,30,SEED)
    assert summary["n"]==2 and summary["incomplete"]==1
    assert summary["models"]["oracle"]["counts"]["errors"]<summary["models"]["selected"]["counts"]["errors"]
    assert "今夜" not in canonical(summary) and "今天" not in canonical(summary)
    print("[SELFTEST OK] CPU synthetic acoustic contrast, bounded search, event gates, oracle, fallback")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    p.add_argument("--n",type=int,default=32)
    p.add_argument("--ids",type=Path)
    p.add_argument("--beam",type=int,default=3)
    p.add_argument("--budget",type=float,default=5.)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boot",type=int,default=1000)
    p.add_argument("--factory")
    p.add_argument("--model-id")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--score-only",action="store_true")
    mode.add_argument("--plan-only",action="store_true")
    a=p.parse_args()
    if not __debug__:raise RuntimeError("optimized mode disabled")
    if a.self_test:return selftest()
    if not a.out:p.error("--out required")
    run(a)


if __name__=="__main__":
    main()
