"""T02 development protocol. No training. No holdout/test switch exists.

Remote project root: python -B -u r3_suffix_dev.py --work runs/R03_T02
Only summary.json, progress.json and binding.json are suitable for syncing.
"""
from __future__ import annotations
import argparse
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import signal
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
import numpy as np
import torch
import r3_suffix as sx

SR=sx.SR
BASE=Path("/root/autodl-tmp")
OLD=Path("runs/R03_retain_dev")
R01_PLAN="f7c426a0da93417ad69a88c29cf8f44c7b4969f4e59d7a21e7038be67cfffa70"
R01_RELEASE="b8053dbe0ce311ee29ee0d102240397354e65ff38dc7d3e143ba852b70863a0d"
DEV="5290fba0bbd5fe210391e39492738666172ceaa3229a28798ecd1fe83ce9e8ae"
PAUSE=False


def check(cond,message):
    if not cond:
        raise ValueError(message)


def pause(*args):
    global PAUSE
    PAUSE=True


def get(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def setup(ac,ret,args):
    binding=get(OLD/"binding.json")
    check(binding["plan"]==R01_PLAN and binding["batch"]==8 and binding["n"]==24
          and binding["scope"]==dict(scope="dev",id_digest=DEV) and binding["seed"]==ret.SEED,
          "R01_binding")
    check(ac.digest(OLD/"release_private.json")==R01_RELEASE,"R01_prior")
    for k,path in [("script",ret.__file__),("engine","engine.py"),("policy","policy.json"),
                   ("metrics",ret.met.__file__),("accept",ac.__file__)]:
        check(ac.digest(path)==binding[k],"R01_"+k)
    md=get(ac.DEP/"MODEL.json")
    check(md["adapter"]=="381d237960c159adf89d14a66a012520c09c6bd03122b70bceb0cf6efac062ec" and
          all(ac.digest(ac.DEP/"model"/k)==h for k,h in md["model"].items()) and
          ac.digest(ac.DEP/"policy.json")==binding["policy"],"R02_weights")
    rows=ac.roster("validation","dev",3600,480)
    check(len(rows)==487 and ret.digest(sorted(r["id"] for r in rows))==DEV,"dev_only")
    plan,make=ret.prepare(rows,args,ac.read_audio,ac.bounds)
    check(ret.digest(plan)==R01_PLAN and len(plan["jobs"])==246,"counterfactual_changed")
    db={r["id"]:r for r in rows}
    muted={}
    for g in plan["triples"]:
        k=g["case"]+"_tail"
        field,a,b=plan["jobs"][k]["spans"][-1]
        check(field==g["M"] and b==plan["jobs"][k]["samples"],"tail_position")
        muted[g["case"]]=(k,a,b)

    def wave(key):
        kind,index=key.split("/",1)
        if kind=="d":
            return ac.read_audio(db[index]["a"])
        if kind=="r":
            return make(index)
        if kind=="z":
            k,start,end=muted[index]
            x=make(k)
            x[start:end]=0
            return x
        if kind=="s":
            return np.zeros(int(index)*SR,dtype=np.float32)
        raise ValueError("unknown_job")

    # Replicate both historical batchings, including whole utterances across chunk boundaries.
    blocks=[]
    dev=sorted(rows,key=lambda r:r["sec"])
    while dev:
        size=40 if dev[0]["sec"]<8 else 20 if dev[0]["sec"]<16 else 10
        blocks.append(["d/"+r["id"] for r in dev[:size]])
        dev=dev[size:]
    jobs=plan["jobs"]
    keys=list(jobs)
    random.Random(ret.SEED+11).shuffle(keys)
    keys.sort(key=lambda k:jobs[k]["samples"])
    b=[]
    for k in keys:
        if not b or len(b[-1])>=8 or jobs[k]["samples"]>30*SR:
            b.append([])
        b[-1].append("r/"+k)
    blocks.extend(b)
    c=["z/"+key for key in muted]
    blocks.extend(c[i:i+8] for i in range(0,len(c),8))
    blocks.append(["s/"+str(n) for n in (2,6,9,14,24,32)])
    check(sum(map(len,blocks))==763,"jobs")
    history={"r/"+k:r for k,r in get(OLD/"release_private.json").items()}
    path=Path("runs/R02_lastdev/release.jsonl")
    for line in path.open(encoding="utf8"):
        row=json.loads(line)
        history["d/"+row["id"]]=row
    check(set(history)=={k for block in blocks for k in block if k[0] in "dr"},"historical_coverage")
    cfg=dict(design="dev1+R01+24 muted M tails+6 digital silence lengths",step=3600,extra=480,
             seed=args.seed,boot=args.boot,singles=args.singles,dev=DEV,plan=R01_PLAN,prior=R01_RELEASE,
             dev_history=ac.digest(path),blocks=ret.digest(blocks),weights=md["adapter"],
             script=ac.digest(__file__),suffix=ac.digest(sx.__file__),R01=binding)
    return plan,db,wave,blocks,history,cfg


def fold(parts,original):
    text=[]
    selected=[]
    for row,(left,right) in parts:
        value=row.get("suffix",{}).get("original",row) if original else row
        text.append(("[不确定]" if left else "")+value["hyp"]+("[不确定]" if right else ""))
        selected.append(value)
    status=next((p["status"] for p in selected if p["status"] not in ("ok","silent")),"ok")
    return dict(hyp="\n".join(text),status=status,tokens=sum(p["tokens"] for p in selected),
                used_parts=any(p.get("used_parts",False) for p in selected),
                pause_check=sum(p.get("pause_check",0) for p in selected))


def decode(ac,engine,xs):
    # The only values passed into the wrapped engine are the waveforms.
    groups=[ac.parts(engine,x) for x in xs]
    flat=[x for group in groups for x,_ in group]
    torch.cuda.synchronize()
    start=time.monotonic()
    ys=engine.recognize(flat,diagnostic=True)
    torch.cuda.synchronize()
    timing=dict(engine.last_suffix_timing,wall_s=round(time.monotonic()-start,6),batch=len(xs))
    out=[]
    pos=0
    for group in groups:
        parts=[(ys[pos+j],boundary) for j,(_,boundary) in enumerate(group)]
        pos+=len(group)
        original=fold(parts,True)
        revised=fold(parts,False)
        for value in (original,revised):
            value["batch_size"]=len(xs)
        actions=[p["suffix"] for p,_ in parts if "suffix" in p]
        if not actions:
            check(original==revised,"untriggered_changed")
        elif all(v["decision"]!="candidate" for v in actions):
            check(sx.norm(original["hyp"])==sx.norm(revised["hyp"]),"flag_changed_text")
        out.append(dict(before=original,after=revised,audit=actions,
                        original_segments=[p.get("suffix",{}).get("original",p) for p,_ in parts]))
    check(pos==len(ys),"unmatched_segments")
    return out,timing


def rates(items):
    events=[a for row in items for a in row["audit"]]
    return dict(n=len(items),trigger=sum(bool(r["audit"]) for r in items),
                changed=sum(sx.norm(r["before"]["hyp"])!=sx.norm(r["after"]["hyp"]) for r in items),
                flagged=sum(any(a["decision"]=="flag" for a in r["audit"]) for r in items),
                paired_anchor=sum(any(a.get("anchor") for a in r["audit"]) for r in items),
                proposed=sum(any("candidate" in a for a in r["audit"]) for r in items),
                decisions_by_segment=dict(Counter(e["decision"] for e in events)),
                reasons_by_segment=dict(Counter(e["reason"] for e in events)),
                triggers_by_segment=dict(Counter(e["trigger"] for e in events)))


def dev_results(m,db,results):
    keys=sorted(db)
    groups={"all":keys,"luyin20":[],"luyin20_open":[],"luyin20_open_6s":[],"without_luyin20":[],
            "without_20_open_any_source":[],"other_sources":[]}
    scores={}
    for key in keys:
        r=db[key]
        source,t=r["group"],r["ref"].strip()
        by20=len(t)==20
        suspect=by20 and source=="luyin"
        isopen=not sx.END.search(t)
        groups.setdefault("source_"+source,[]).append(key)
        if not (by20 and isopen):
            groups["without_20_open_any_source"].append(key)
        if source!="luyin":
            groups["other_sources"].append(key)
        groups["luyin20" if suspect else "without_luyin20"].append(key)
        if suspect and isopen:
            groups["luyin20_open"].append(key)
            if r["sec"]>=6:
                groups["luyin20_open_6s"].append(key)
        item=results["d/"+key]
        scores[key]={}
        for name in ("before","after"):
            h=item[name]
            row=m.score(dict(ref=t,hyp=h["hyp"],status=h["status"]))
            if suspect:
                # Diagnostic only. Prefix and whole weak-reference costs are both reported.
                ref=m.norm(t)
                hyp=m.norm(h["hyp"])
                row["prefix_error"]=m.score(dict(ref=ref,hyp=hyp[:len(ref)],status=h["status"]))["errors"]
                row["beyond_reference_chars"]=max(0,len(hyp)-len(ref))
            scores[key][name]=row
    out={}
    for g,subset in groups.items():
        items=[results["d/"+k] for k in subset]
        a=rates(items)
        for side in ("before","after"):
            counts=Counter()
            for k in subset:
                counts.update(scores[k][side])
            a[side]=dict(counts)
            a[side]["cer"]=round(counts["errors"]/counts["chars"],6) if counts["chars"] else None
        a["paired"]={}
        for metric in ("errors","delete","insert","neg_miss","number_miss","drop6","correction_miss",
                       "fact_miss","echo","uncertain","prefix_error"):
            d=[scores[k]["after"][metric]-scores[k]["before"][metric] for k in subset if metric in scores[k]["after"]]
            if d:
                a["paired"][metric]=dict(plus=sum(v>0 for v in d),minus=sum(v<0 for v in d),delta=sum(d))
        out[g]=a
    return out


def silence_checks(ret,plan,results):
    m=ret.met
    counts=Counter()
    for g in plan["triples"]:
        normal=results["r/"+g["case"]+"_tail"]
        muted=results["z/"+g["case"]]
        for basis in ("ref","self"):
            anchor={k:m.norm(plan["clips"][g[k]]["ref"] if basis=="ref" else
                             results["r/"+g[k]]["before"]["hyp"]) for k in "LMR"}
            for tag,r in (("positive",normal),("muted",muted)):
                for side in ("before","after"):
                    hit,_=ret.matching(anchor,m.norm(r[side]["hyp"]))
                    value=hit("M")
                    if value is not None:
                        counts[f"{basis}_{tag}_{side}_eligible"]+=1
                        counts[f"{basis}_{tag}_{side}_hit"]+=int(value)
                counts[f"{basis}_{tag}_shared_anchor_in_M"]+=int(any(
                    a.get("anchor") and a["anchor"] in anchor["M"] for a in r["audit"]))
    out={"M_presence":dict(counts)}
    for name,prefix in (("muted_tail","z/"),("silence","s/")):
        items=[r for k,r in results.items() if k.startswith(prefix)]
        out[name]=rates(items)
        for side in ("before","after"):
            out[name][side+"_nonempty"]=sum(bool(sx.norm(r[side]["hyp"])) for r in items)
    return out


def timings(samples):
    if not samples:
        return dict(n=0)
    d=dict(n=len(samples),jobs=sum(x["batch"] for x in samples),triggered_segments=sum(x["triggers"] for x in samples))
    for k in ("wall_s","base_s","extra_s"):
        vals=[s[k] for s in samples]
        d[k]=dict(total=round(sum(vals),5),median=round(float(np.median(vals)),5),
                  p95=round(float(np.percentile(vals,95)),5),max=max(vals))
    return d


def run(args):
    import fcntl
    import accept as ac
    import r3_retention as ret
    os.umask(0o077)
    start=time.monotonic()
    signal.signal(signal.SIGUSR1,pause)
    signal.signal(signal.SIGTERM,pause)
    check(__debug__ and 0<=args.singles<=24 and args.work.resolve().is_relative_to(BASE)
          and args.work.name.startswith(("R03_T02","R03_suffix")) and not args.work.is_symlink(),"run_limits")
    work=args.work
    work.mkdir(exist_ok=True,parents=True)
    lock=(work/"job.lock").open("a+")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    args.n=24
    args.seed=ret.SEED
    args.boot=1000
    plan,db,wave,blocks,history,cfg=setup(ac,ret,args)
    ret.bind(work/"binding.json",cfg)
    private=work/"private"
    private.mkdir(exist_ok=True,mode=0o700)
    engine=sx.from_engine(ac.make("release",3600,480))
    torch.cuda.reset_peak_memory_stats()
    records={}
    wall=[]
    def progress(stage,**kw):
        p=dict(stage=stage,done=len(records),total=763,ts=time.time(),
               session_s=round(time.monotonic()-start,2),peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),**kw)
        ret.write(work/"progress.json",p)
        print("[T02]",ret.canonical(p),flush=True)
    progress("ready")
    decode(ac,engine,[wave("d/validation-4095")])
    previous=time.monotonic()
    for j,block in enumerate(blocks):
        if PAUSE or (work/"PAUSE").exists():
            progress("paused")
            return
        p=private/f"batch_{j:03d}.json"
        if not p.exists():
            rows,seconds=decode(ac,engine,[wave(k) for k in block])
            ret.write(p,dict(keys=block,rows=rows,seconds=seconds))
        payload=get(p)
        check(payload["keys"]==block and len(payload["rows"])==len(block),"block_binding")
        records.update(zip(block,payload["rows"]))
        wall.append(payload["seconds"])
        if j==0 or time.monotonic()-previous>12 or j==len(blocks)-1:
            progress("paired",triggered_segments=sum(t["triggers"] for t in wall),batches=len(wall))
            previous=time.monotonic()
    check(len(records)==763,"complete_roster")
    # These are a deliberately enriched latency check, not a latency distribution.
    selected=[]
    for condition in ("witness","trigger","off"):
        def subset(k):
            x=records[k]["audit"]
            if condition=="witness":
                return any(a.get("anchor") for a in x)
            if condition=="trigger":
                return bool(x)
            return not x
        keys=[k for k in records if k.startswith(("d/","r/")) and k not in selected and subset(k)]
        keys.sort(key=lambda k:ret.digest(["T02-single",k]))
        cap=args.singles if condition=="off" else max(0,args.singles-1)
        selected.extend(keys[:max(0,cap-len(selected))])
    single=[]
    counts=Counter()
    for j,key in enumerate(selected):
        if PAUSE or (work/"PAUSE").exists():
            progress("paused")
            return
        p=private/f"single_{j:03d}.json"
        if not p.exists():
            rows,seconds=decode(ac,engine,[wave(key)])
            ret.write(p,dict(key=key,row=rows[0],seconds=seconds))
        payload=get(p)
        check(payload["key"]==key,"single_binding")
        single.append(payload["seconds"])
        for side in ("before","after"):
            counts[side+"_changed_vs_batch"]+=int(payload["row"][side]["hyp"]!=records[key][side]["hyp"])
    predictions={side:{k:records["r/"+k][side] for k in plan["jobs"]} for side in ("after","before")}
    retention,_=ret.summarize(plan,predictions,args)
    controls=silence_checks(ret,plan,records)
    bymode={}
    for mode in ret.MODES:
        bymode[mode]=rates([records["r/"+g["case"]+"_"+mode] for g in plan["triples"]])
    drift={}
    for label,prefix in [("dev","d/"),("R01","r/")]:
        group=[k for k in history if k.startswith(prefix)]
        drift[label]=dict(n=len(group),different_hyp=sum(history[k]["hyp"]!=records[k]["before"]["hyp"] for k in group),
            changed_norm=sum(sx.norm(history[k]["hyp"])!=sx.norm(records[k]["before"]["hyp"]) for k in group))
    elapsed=dict(batches=timings(wall),enriched_singles=timings(single),single_vs_batch=dict(counts),
                 per_single=single,peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                 session_s=round(time.monotonic()-start,3))
    summary=dict(dev=dev_results(ret.met,db,records),retention=retention,controls=controls,
                 retention_actions=bymode,drift_from_old_batch=drift,cost=elapsed,binding=cfg,
                 note="T02 paired on same first pass. Weak manuscript scoring, not acoustic truth. "
                      "Reference length group luyin20 can be truncated. Controls replace M by exact silence. "
                      "Enriched latency checks report decode only, not I/O or startup. No test access.")
    ret.write(work/"summary.json",summary)
    progress("finished",dev=rates([r for k,r in records.items() if k.startswith("d/")]),
             r01=rates([r for k,r in records.items() if k.startswith("r/")]),controls=controls["muted_tail"])


def selfcheck():
    torch.set_num_threads(1)
    from types import SimpleNamespace
    base="窗外的树叶随着微风轻轻摇晃"
    add="旁边还有几盆鲜花"
    old=dict(raw=base,hyp=base,token_ids=[1,2,3],tokens=3,status="ok")
    rng=np.random.default_rng(44)
    x=rng.normal(size=8*SR).astype("float32")*.03
    check(sx.trigger(x,old) is not None and sx.trigger(x*.0,old) is None,"rms")
    check(sx.trigger(np.r_[x[:5*SR],x[5*SR:]*0],old) is None,"silent_end")
    check(sx.trigger(x,dict(old,used_parts=True)) is None,"no_rewrite_pause_recovery")
    wide=base[-4:]+add
    short=add[-5:]
    same=sx.anchor(base,wide,short)
    check(same==short and not sx.anchor(base,wide,base[-4:]),"probe_overlap")
    check(sx.extension(base,wide,short,base+add,same,8.)=="verify","positive")
    check(sx.extension(base,add,short,base+add,same,8.)=="uncertain_transition","no_bridge")
    check(sx.extension(base,wide,short,base+"不"+add,same,8.)=="sensitive_addition","risk")
    check(sx.extension(base,wide,short,base[:-2]+add,same,8.)=="changed_prefix","rewrite")
    flagged=sx.finish(old,dict(anchor=same,trigger="open",reason="uncertain_transition"))
    check(flagged["hyp"]==base+"[不确定]" and old["hyp"]==base and
          flagged["suffix"]["original"]==old,"untouched_original")
    check(fold([(flagged,(False,False))],True)["hyp"]==base,"paired_fold")
    # Stub generation verifies the first and only possible EOS veto and the
    # absence of reference/old-text forcing. No model files or recordings.
    class Bundle(dict):
        def __getattr__(self,name):
            return self[name]
        def to(self,*args):
            return self
    class Processor:
        tokenizer=SimpleNamespace(decode=lambda ids,**kw:"".join(map(str,ids)))
        def __call__(self,**kwargs):
            return Bundle(input_ids=torch.tensor([[4,5],[4,5]]))
    class Model:
        thinker=SimpleNamespace(lm_head=torch.nn.Identity())
        device="cpu"
        dtype=torch.float32
        def generate(self,input_ids,logits_processor,**kwargs):
            check(input_ids.shape==(2,2),"audio_prompt_only")
            body=torch.tensor([[1,2,3],[1,2,9]])
            seq=torch.cat((input_ids,body),dim=1)
            logits=torch.zeros(2,sx.EOS+1)
            logits[:,sx.EOS]=10
            scores=logits_processor(seq,logits)
            check(scores[0,sx.EOS].isneginf() and scores[1,sx.EOS]==10,"veto_only_exact")
            seq=torch.cat((seq,torch.tensor([[7],[6]])),dim=1)
            check(logits_processor(seq,torch.zeros_like(logits))[0,sx.EOS]==0,"one_step")
            return SimpleNamespace(sequences=torch.cat((seq,torch.full((2,1),sx.EOS)),dim=1))
    w=SimpleNamespace(processor=Processor(),model=Model(),_build_text_prompt=lambda *_:"")
    engine=SimpleNamespace(w=w,cfg=dict(lang="Tiantai",per_sec=9))
    rows=sx.full_decode(engine,[x,x],[old,old],time.monotonic()+30)
    check(rows[0]["vetoed"] and rows[0]["raw"]=="1237" and rows[1]["status"]=="prefix",
          "unaltered_audio_generation")
    print("[T02] PASS synthetic paired inference, triggered silence, prefix, proposal, EOS and abstention")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=Path("runs/R03_T02"))
    p.add_argument("--singles",type=int,default=8)
    p.add_argument("--selfcheck",action="store_true")
    args=p.parse_args()
    return selfcheck() if args.selfcheck else run(args)


if __name__=="__main__":
    main()
