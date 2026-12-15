"""EP diagnostic on the fixed training-internal 512 pairs, never fitting on them."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
import r3_probehead as ep
import r3_probehead_plan as plan
from r3_probehead_plan import check
a=ep.a
PAUSE=False


def pause(*args):
    global PAUSE
    PAUSE=True


def teacher(engine,waves,expected,annotations):
    """Condition only on the true common prefix. No conflicting future tokens are supplied."""
    w=engine.w
    prompt=w._build_text_prompt("",engine.cfg["lang"])
    z=w.processor(text=[prompt]*len(waves),audio=waves,padding=True,truncation=False,
                  return_tensors="pt").to(w.model.device).to(w.model.dtype)
    prefixes=[]
    for j,(target,spec) in enumerate(zip(expected,annotations)):
        start=z.input_ids[j][z.attention_mask[j].bool()]
        tail=torch.tensor(target[:spec["pos"]],device=start.device,dtype=torch.long)
        prefixes.append(torch.cat((start,tail)))
    lengths=[len(p) for p in prefixes]
    batch=torch.full((len(waves),max(lengths)),151643,device=z.input_ids.device,dtype=torch.long)
    for row,p in zip(batch,prefixes):
        row[-len(p):]=p
    model=w.model.thinker
    hook=model.lm_head.register_forward_pre_hook(lambda layer,inputs:(inputs[0][:,-1,:],))
    try:
        logits=model(input_ids=batch,attention_mask=batch.ne(151643).long(),input_features=z.input_features,
                     feature_attention_mask=z.feature_attention_mask,use_cache=False).logits
    finally:
        hook.remove()
    check(logits.ndim==2 and logits.shape[0]==len(waves),"last_token_projection")
    targets=[seq[d["pos"]] for seq,d in zip(expected,annotations)]
    foils=[d["competitor"] if d["competitor"] is not None else 0 for d in annotations]
    j=torch.arange(len(waves),device=logits.device)
    margin=logits[j,targets].float()-logits[j,foils].float()
    check(torch.isfinite(margin).all().item(),"nonfinite_margin")
    return margin.cpu().tolist()


def pair_score(pair,byid,margin,valid,generated,score):
    arm_a,arm_b=pair
    kind=arm_a[0][:-1]
    flag=dict(kind=kind)
    if valid:
        x,y=margin
        flag.update(teacher_both=int(x>0 and y>0),teacher_swapped=int(x<0 and y<0),
                    teacher_gap=round((x+y)/2,5))
    refs=[plan.assemble(unit,byid) for unit in pair]
    expected=[plan.norm(t) for t in refs]
    hyps=[plan.norm(ep.rp.mt.MARK.sub("",p["hyp"])) for p in generated]
    target=plan.norm(byid[arm_a[1][1]][3])
    clean=all(p["status"]=="ok" for p in generated)
    flag["completed"]=int(clean)
    flag["short"]=int(len(target)<=5)
    counts=Counter()
    for p,t in zip(generated,refs):
        c=score(dict(hyp=p["hyp"],ref=t,status=p["status"]))
        for k in ("chars","errors","delete","insert","neg_miss","neg_extra","number_miss","number_extra"):
            counts[k]+=c[k]
    flag.update(counts)
    # Whole-expression literal controls, not semantic truth. Keep ambiguous
    # cases in teacher-forced analysis but out of ambiguous literal scoring.
    counts_ab=[r.count(target) for r in expected]
    if counts_ab!=([2,1] if kind=="repeat" else [1,0]):
        return flag
    if kind=="voice":
        alt=plan.norm(byid[arm_b[1][1]][3])
        if [r.count(alt) for r in expected]!=[0,1]:
            return flag
        ok=hyps[0].count(target)==1 and hyps[1].count(alt)==1
        wrong=alt in hyps[0] or target in hyps[1]
    elif kind=="repeat":
        ok=hyps[0].count(target)==2 and hyps[1].count(target)==1
        wrong=hyps[1].count(target)>=2
    else:
        ok=hyps[0].count(target)==1
        wrong=target in hyps[1]
    flag.update(free_specific=int(clean and ok and not wrong),free_intrusion=int(wrong),
                free_present=int(clean and target in hyps[0]))
    return flag


def subset(rows):
    return dict(all=rows,voice=[r for r in rows if r["kind"]=="voice"],
                short=[r for r in rows if r["short"]],mid=[r for r in rows if r["kind"]=="mid"],
                end=[r for r in rows if r["kind"]=="end"],repeat=[r for r in rows if r["kind"]=="repeat"])


def aggregate(rows):
    out={}
    for key,group in subset(rows).items():
        names=sorted(set().union(*(r.keys() for r in group))-{"kind","short"})
        d={}
        for name in names:
            values=[r[name] for r in group if name in r]
            d[name]=dict(n=len(values),total=round(sum(values),6),mean=round(sum(values)/len(values),6))
        out[key]=dict(pairs=len(group),scores=d)
    return out


def compare(rows,other):
    check([(r["kind"],r["short"]) for r in rows]==[(r["kind"],r["short"]) for r in other],"arm_order")
    out={}
    rng=np.random.default_rng(plan.SEED)
    for name,group in subset(rows).items():
        peers=subset(other)[name]
        d={}
        for field in ("teacher_both","teacher_swapped","free_present","free_intrusion",
                      "free_specific","completed","errors","delete","insert","neg_miss","neg_extra",
                      "number_miss","number_extra"):
            check(all((field in x)==(field in y) for x,y in zip(group,peers)),"paired_population")
            delta=np.array([x[field]-y[field] for x,y in zip(group,peers) if field in x])
            if not len(delta):
                continue
            draws=rng.integers(len(delta),size=(3000,len(delta)))
            ci=np.quantile(delta[draws].mean(1),[.025,.975])
            d[field]=dict(n=len(delta),plus=int((delta>0).sum()),minus=int((delta<0).sum()),
                          delta=round(float(delta.mean()),6),ci95=np.round(ci,6).tolist())
        out[name]=d
    return out


def dataset(root):
    cfg=a.read_obj(root/"config.json")
    d=cfg["data"]
    check(d["parent"]==ep.PARENT and d["pointer"]["step"]==1280 and
          d["extension"]["parent"]==ep.PARENT_SHA and d["extension"]["planner"]==a.sha(plan.__file__) and
          d["extension"]["train_source"]==a.sha(ep.__file__),"parent_or_training_code")
    check(a.sha(a.DATA/"train.jsonl")==d["manifest"]["train"]==ep.e.TRAIN_SHA,"train_version")
    check(a.sha(root/"schedule.json")==d["schedule"],"schedule")
    audit=a.read_obj(root/"diagnostic_private.json")
    check(ep.stamp(audit)==d["extension"]["diagnostic"] and len(audit)==512,"diagnostic_binding")
    eligible=a.read_ids(ep.e.A/"train.ids")
    check(ep.stamp(sorted(eligible))==a.read_obj(ep.e.BASE/"config.json")["data"]["hashes"]["train_allowlist"],
          "allowlist")
    requested={i for pair in audit for item in pair for i in item[1]}
    fitted={i for item in a.read_obj(root/"schedule.json") for i in item[1]}
    check(requested<=eligible and not requested&fitted,"diagnostic_leak")
    lookup={}
    with (a.DATA/"train.jsonl").open("rb") as f:
        for i,raw in enumerate(f,1):
            if i not in requested:
                continue
            x=json.loads(raw)
            check(x["text"].startswith(a.TAG) and a.source(x["audio"]) in plan.ELIGIBLE,"input_source")
            text=x["text"][len(a.TAG):]
            check(plan.hidden(text),"holdout_membership")
            lookup[i]=(i,a.source(x["audio"]),x["audio"],text)
    check(set(lookup)==requested,"missing_audio_rows")
    return audit,lookup,d["extension"]


@torch.inference_mode()
def run(args):
    import fcntl
    import r3_dev as dev
    os.umask(0o077)
    signal.signal(signal.SIGUSR1,pause)
    signal.signal(signal.SIGTERM,pause)
    check(Path.cwd().resolve()==ep.ROOT.resolve(),"root")
    tag="R03_"+args.branch
    root=Path("runs")/tag
    holder=Path("runs")/(tag+"_probe_"+args.step)
    holder.mkdir(exist_ok=True,mode=0o700)
    handle=(holder/"run.lock").open("a+")
    fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit,db,design=dataset(root)
    _,identity=dev.checkpoint(tag,args.step)
    binding=dict(script=a.sha(__file__),design=design,identity=identity,batch_pairs=args.pairs,
                 engine=a.sha("engine.py"),policy=a.sha("policy.json"),metrics=a.sha(ep.rp.mt.__file__))
    ep.bind(holder/"binding.json",binding)
    model=dev.factory(tag,args.step)
    units=[u for pair in audit for u in pair]
    expected,annotations,_=plan.annotations(model.w.processor.tokenizer,db,units,{i:i^1 for i in range(len(units))})
    check(ep.stamp([expected,annotations])==a.read_obj(root/"targets.json")["diagnostic_target_sha"],
          "token_binding")
    path=holder/"metrics_private.json"
    rows=a.read_obj(path) if path.exists() else []
    check(len(rows)<=len(audit) and (len(rows)==len(audit) or len(rows)%args.pairs==0),"cursor")
    start=time.monotonic()
    printed=-30.
    while len(rows)<len(audit):
        if PAUSE or (holder/"PAUSE").exists():
            print("[EP PROBE PAUSED]",len(rows),flush=True)
            return
        i=len(rows)
        batch=audit[i:i+args.pairs]
        v=slice(i*2,(i+len(batch))*2)
        waves=[ep.waveform(u,db,a.read_audio) for u in units[v]]
        # Keep generation first and blind to labels, anchors and the identity of the intervention.
        predictions=model.recognize(waves,diagnostic=False)
        margins=teacher(model,waves,expected[v],annotations[v])
        for j,pair in enumerate(batch):
            k=2*j
            valid=annotations[2*i+k]["competitor"] is not None
            rows.append(pair_score(pair,db,margins[k:k+2],valid,predictions[k:k+2],ep.rp.mt.score))
        a.atomic(path,rows)
        elapsed=time.monotonic()-start
        if elapsed-printed>=12 or len(rows)==len(audit):
            printed=elapsed
            state=dict(done=len(rows),total=len(audit),session_s=round(elapsed,2),ts=time.time())
            a.atomic(holder/"progress.json",state)
            print("[EP PROBE]",a.encode(state),flush=True)
    summary=dict(binding=binding,metrics=aggregate(rows),
       note="Training-internal compositions. Initial E0 may have seen individual clips. "
            "Literal matches are weak evidence. Pair-bootstrap intervals can be optimistic for reused voices/words.")
    baseline=Path("runs")/("R03_EP0_probe_"+args.step)
    if args.branch!="EP0" and (baseline/"summary.json").is_file():
        cfg=a.read_obj(baseline/"binding.json")
        check({k:v for k,v in cfg.items() if k!="identity"}==
              {k:v for k,v in binding.items() if k!="identity"},"baseline_binding")
        paired=compare(rows,a.read_obj(baseline/"metrics_private.json"))
        summary["minus_EP0"]=paired
        key=paired["voice"].get("teacher_both")
        summary["pilot_signal"]=bool(key and key["delta"]>=.05 and key["ci95"][0]>0
                   and paired["all"].get("free_specific",{}).get("delta",0)>0
                   and paired["all"].get("free_intrusion",{}).get("delta",1)<=0)
    a.atomic(holder/"summary.json",summary)
    print("[EP REPORT]",summary.get("pilot_signal"),flush=True)


def selfcheck():
    rows={1:(1,None,None,"石头"),2:(2,None,None,"夜空"),3:(3,None,None,"花园"),4:(4,None,None,"乘车")}
    q=[["voiceA",[1,2,3]],["voiceB",[1,4,3]]]
    pos=[dict(hyp=t,status="ok") for t in ("石头夜空花园","石头乘车花园")]
    a0=pair_score(q,rows,[1,2],True,pos,ep.rp.mt.score)
    b0=pair_score(q,rows,[-1,2],True,pos[::-1],ep.rp.mt.score)
    d=compare([a0]*2,[b0]*2)
    check(a0["teacher_both"]==a0["free_specific"]==1 and b0["free_intrusion"]==1 and
          d["voice"]["free_specific"]["delta"]==1,"paired_contrast")
    check(aggregate([a0,b0])["voice"]["scores"]["teacher_both"]["mean"]==.5,"counts")
    print("[EP PROBE PASS] synthetic paired teacher/free controls")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("branch",nargs="?",choices=ep.ARMS)
    p.add_argument("--selfcheck",action="store_true")
    p.add_argument("--step",default="320",choices=("80","160","240","320","best","latest"))
    p.add_argument("--pairs",type=int,default=8,choices=(1,2,4,8))
    args=p.parse_args()
    if args.selfcheck:
        return selfcheck()
    check(args.branch in ep.ARMS,"branch")
    return run(args)


if __name__=="__main__":
    main()
