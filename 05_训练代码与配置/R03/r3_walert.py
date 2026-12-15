"""W2: detect a possible missing negative without changing the transcript.

Phase 'lock' only uses the frozen W1 original training holdout and cache.
Phase 'dev' requires an immutable lock, uses the R02 release output and the
original W1 acoustic path on the exact 487 validation rows. No model updates.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from safetensors.torch import load_file
import r3_witness as w
import r3_witness_run as run
from r3_witness import check,sha
from r3_witness_run import read,dump,digest

for folder in (Path.cwd(), Path(__file__).resolve().parents[2]/"03_子Agent研究成果"):
    if (folder/"R02_metrics.py").is_file() and str(folder) not in sys.path:
        sys.path.append(str(folder))
import R02_metrics as met

W1=Path("runs/R03_W1")
R02=run.ROOT/"tt_asr_R01"
PRIOR=Path("runs/R02_lastdev/release.jsonl")
HEAD_SHA="b25c1d7bcd8a5fbd2845a42be080e5e8e3962bc3b5adb7b2a275cc72f8fb7e39"
DEV_SHA="cc4f50f953aa06a2266babf7ba47591b22d2d6a3d6ff93c433621e62ef059b21"
ROSTER_SHA="60fc5486320eb385535b14cbf258f5b38ab43cea2ba1caa013cebb6874a34584"
MIN_SCORE=.90
MIN_TOKEN=.50
MIN_GEOMEAN=.85
MESSAGE="请回听原音，确认是否漏了否定。"


def bind(p,entry):
    if p.exists():
        check(read(p)==entry,"immutable_record_changed")
    else:
        dump(p,entry)


def configuration():
    cfg=read(W1/"config.json")
    md=read(W1/"witness.json")
    verified=read(W1/"verified.json")
    check(cfg["base"]==run.BASE_HASHES and cfg["scripts"]["witness"]==sha(w.__file__) and
          md["signature"]==verified["signature"]==digest(cfg) and
          verified["meta"]==sha(W1/"witness.json") and md["sha256"]==sha(W1/"witness.safetensors")==HEAD_SHA,
          "W1_identity")
    return cfg, dict(script=sha(__file__),witness=sha(w.__file__),runner=sha(run.__file__),
                     metrics=sha(met.__file__),W1_verified=verified,W1_head=HEAD_SHA,
                     primary="unmarked_ok_without_any_negative",strict_subgroup="high_decoder_confidence",
                     min_score=MIN_SCORE,min_token=MIN_TOKEN,min_geomean=MIN_GEOMEAN,
                     rule="score > max(0.90, maximum W1 score on all train-holdout negative-free targets)",
                     thresholds_fixed_on="original W1 calibration set only, not an independent W1 validation set")


def negative(text):
    return bool(w.NEG.search(w.clean(text)))


def calibrate(target,scores):
    target=np.asarray(target,dtype=bool)
    scores=np.asarray(scores,dtype=float)
    check(scores.shape==target.shape and target.any() and (~target).any()
          and np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1,"calibration_shape")
    floor=float(scores[~target].max())
    threshold=max(MIN_SCORE,floor)
    alerts=scores>threshold
    return dict(threshold=threshold,max_score_on_negative_free=floor,n=len(scores),
                negatives_present=int(target.sum()),negative_free=int((~target).sum()),
                present_above=int((alerts&target).sum()),negative_free_above=int((alerts&~target).sum()),
                comparison="strict_gt")


def lock_threshold(head,cfg,identity,dest):
    # Calibrate exclusively on the recorded holdout, not on training fit or dev logits.
    ids=read(W1/"selection.json")
    check(cfg["selection"]==digest(ids),"selection_signature")
    approved=run.read_approved(R02,"train")
    fit,hold=run.train_partition(approved,cfg["seed"],cfg["n_fit"],cfg["n_cal"])
    check([r[0] for r in fit]==ids["fit"] and [r[0] for r in hold]==ids["cal"],"original_holdout")
    check(not set(w.norm(r[3]) for r in fit).intersection(w.norm(r[3]) for r in hold),"group_overlap")
    all_ids=ids["fit"]+ids["cal"]
    nfit=len(fit)
    files=[]
    total=0
    sums=[]
    first=nfit//1024*1024
    for start in range(first,len(all_ids),1024):
        p=W1/"cache"/("block-%04d.safetensors"%(start//1024))
        d=read(p.with_suffix(".json"))
        check(d["ids"]==digest(all_ids[start:start+1024]) and sha(p)==d["sha256"],"cache_receipt")
        files.append(p)
        sums.append(d["sha256"])
        total+=d["frames"]
    store=run.Store((load_file(str(f)) for f in files),total,head.head.inp[0].in_features,torch.device("cuda:0"))
    check(len(store.lens)==len(all_ids)-first,"cache_rows")
    logits=run.predict(head.head,store,range(nfit-first,len(store.lens)))
    j=head.idx["key:neg"]
    target=np.array([negative(r[3]) for r in hold],dtype=bool)
    scores=head.probabilities(logits)[:,j]
    check(int(target.sum())==int(head.cal["support"][j]),"calibration_support")
    cal=calibrate(target,scores)
    cal.update(distinct_texts=len({w.norm(r[3]) for r in hold}),source_counts=dict(Counter(r[1] for r in hold)),
               recorded_w1_threshold=float(head.cal["threshold"][j]))
    locked=dict(config=identity,training_holdout_sha=digest(ids["cal"]),cache_sha=digest(sums),calibration=cal)
    bind(dest/"locked.json",locked)
    print("[W2 locked]",run.compact(cal),flush=True)


def unmarked_ok(row):
    return (row.get("status")=="ok" and not w.MARK.search(row["hyp"])
            and bool(w.norm(row["hyp"])))


def eligible(row):
    return unmarked_ok(row) and not negative(row["hyp"]) and not met.NEG.search(met.norm(row["hyp"]))


def confidence(row):
    """Decoder confidence is a diagnostic stratum, not a calibrated semantic probability."""
    pieces=row.get("pieces") or [row]
    ps=[]
    for piece in pieces:
        if (piece.get("used_parts") or piece.get("status")!="ok" or
            not piece.get("prob") or len(piece["prob"])!=piece.get("tokens")):
            return "unknown"
        ps.extend(piece["prob"])
    if not ps or not all(0<=p<=1 for p in ps):
        return "unknown"
    return ("high" if min(ps)>=MIN_TOKEN and math.exp(sum(math.log(max(1.e-25,p)) for p in ps)/len(ps))
            >=MIN_GEOMEAN else "lower")


def review(row,score,limit):
    """Stateless text-preserving sidecar. Input = ASR result, W1 evidence, training-only threshold."""
    check(math.isfinite(float(score)) and 0<=score<=1 and 0<=limit<=1,"score")
    warn=bool(eligible(row) and score>limit)
    return dict(hyp=row["hyp"],alert=warn,advice=MESSAGE if warn else "")


def listen(head,wave,row,locked):
    """For a Witness opened on the verified original Qwen tower, never an adapted encoder."""
    if not eligible(row):
        return dict(hyp=row["hyp"],alert=False,advice="")
    limit=locked["calibration"]["threshold"]
    return review(row,float(head.listen(wave)[head.idx["key:neg"]]),limit)


def divide(n,d):
    return round(n/d,6) if d else None


def wilson(success,total):
    if not total:
        return None
    z=1.95996398454
    p=success/total
    mid=p+z*z/(2*total)
    diff=z*math.sqrt((p*(1-p)+.25*z*z/total)/total)
    norm=1+z*z/total
    return [round(max(0,(mid-diff)/norm),6),round(min(1,(mid+diff)/norm),6)]


def stats(rows,rule):
    tp=sum(r["positive"] and r[rule] for r in rows)
    fp=sum(not r["positive"] and r[rule] for r in rows)
    positives=sum(r["positive"] for r in rows)
    chances=sum(r["eligible"] for r in rows)
    pos_eligible=sum(r["eligible"] and r["positive"] for r in rows)
    check(not any(r[rule] and not r["eligible"] for r in rows),"alert_out_of_scope")
    return dict(n=len(rows),target=positives,eligible=chances,target_eligible=pos_eligible,alerts=tp+fp,
                tp=tp,fp=fp,unalerted=positives-tp,precision=divide(tp,tp+fp),precision_wilson95=wilson(tp,tp+fp),
                recall=divide(tp,positives),recall_among_eligible=divide(tp,pos_eligible),
                true_negative_no_alert=chances-pos_eligible-fp,
                fp_per_1000_eligible_negative_free=divide(1000*fp,chances-pos_eligible),
                fp_rate_wilson95=wilson(fp,chances-pos_eligible),
                corroborated_by_R02_metric=sum(r["positive"] and r[rule] and r["aligned"] for r in rows))


def summarize(candidates,refs,sources,prior,prob,control,threshold,legacy):
    rows=[]
    score_control=[]
    for i,(old,ref,group,known,probability,wrong) in enumerate(zip(
            candidates,refs,sources,prior,prob,control,strict=True)):
        # Choices must be finalized without using ref, source or manuscript overlap.
        sidecar=review(old,probability,threshold)
        swapped=review(old,wrong,threshold)
        check(sidecar["hyp"]==swapped["hyp"]==old["hyp"],"modified_text")
        original_negative=negative(old["hyp"])
        expected=negative(ref)
        unmarked=unmarked_ok(old)
        missed=expected and not original_negative
        item=dict(source=group,seen=bool(known),confidence=confidence(old),positive=missed and unmarked,
                  eligible=eligible(old),all_missed=missed,old_marked=bool(w.MARK.search(old["hyp"])),
                  aligned=bool(met.NEG.search(met.norm(ref))) and not met.NEG.search(met.norm(old["hyp"])),
                  locked=sidecar["alert"],swapped=swapped["alert"],
                  ordinary=bool(eligible(old) and probability>=legacy),off=False)
        rows.append(item)
        # Artificial stress only. Do not treat masking as a real decoder mistake.
        if expected and original_negative and unmarked:
            masked=dict(old,hyp=w.NEG.sub("",w.clean(old["hyp"])))
            if eligible(masked):
                score_control.append((review(masked,probability,threshold)["alert"],
                                      review(masked,wrong,threshold)["alert"]))
    groups={"all":rows,"high":[r for r in rows if r["confidence"]=="high"],
            "lower":[r for r in rows if r["confidence"]=="lower"],
            "unknown":[r for r in rows if r["confidence"]=="unknown"],
            "not_in_train_text":[r for r in rows if not r["seen"]],
            "in_train_text":[r for r in rows if r["seen"]]}
    for group in sorted(set(sources)):
        groups["source_"+group]=[r for r in rows if r["source"]==group]
    result={k:{name:stats(value,name) for name in ("locked","ordinary","swapped","off")}
            for k,value in groups.items()}
    pool=result["all"]["locked"]
    high=result["high"]["locked"]
    reasons=[]
    if not high["tp"]:
        reasons.append("no_new_high_confidence_hit")
    if pool["fp"]:
        reasons.append("false_alarms")
    if not pool["precision_wilson95"] or pool["precision_wilson95"][0]<.8:
        reasons.append("precision_not_demonstrated")
    if pool["tp"]<=result["all"]["swapped"]["tp"]:
        reasons.append("not_better_than_mismatched")
    if not result["not_in_train_text"]["locked"]["tp"]:
        reasons.append("no_new_script_hit")
    return dict(groups=result,network_text_changes=0,
                missed_before_mark_filter=sum(r["all_missed"] for r in rows),
                missed_already_marked=sum(r["all_missed"] and r["old_marked"] for r in rows),
                artificial_deletion_only=dict(n=len(score_control),matched=sum(v[0] for v in score_control),
                                              mismatched=sum(v[1] for v in score_control)),
                reasons=reasons,eligible_for_independent_followup=not reasons,
                definition="Presence of a negative by W1 weak-text rule and total absence in R02. "
                           "Primary target excludes marked or failed or blank R02. High-confidence subset "
                           "requires every emitted token >=0.50 and geometric mean >=0.85. "
                           "No claim about individual negatives in partly correct sentences. "
                           "Wilson intervals are descriptive, conditional on weak labels, not speaker grouped.")


def evaluate(head,identity,dest):
    import r3_witness_eval as old
    # Verify an existing training-only lock before opening any development input.
    locked=read(dest/"locked.json")
    check(locked["config"]==identity and locked["training_holdout_sha"]==digest(read(W1/"selection.json")["cal"])
          and sha(old.__file__)=="2531501b93a4184681c304dbb97b938a7103ec7ac442f7e7962c9f19534dcc48","lock_or_control")
    lock=locked["calibration"]
    check(lock["threshold"]==max(lock["max_score_on_negative_free"],MIN_SCORE),"changed_threshold")
    check(sha(PRIOR)==DEV_SHA,"dev_output_checksum")
    rows=run.read_approved(R02,"validation")
    check(len(rows)==487 and digest([r[0] for r in rows])==ROSTER_SHA,"dev_roster")
    prior={}
    with PRIOR.open(encoding="utf8") as f:
        for s in f:
            p=json.loads(s)
            check(p["id"] not in prior and p["id"].startswith("validation-"),"unexpected_candidate")
            prior[p["id"]]=p
    check(len(prior)==487,"dev_count")
    candidates=[]
    known=[]
    for n,_,_,ref in rows:
        p=prior["validation-"+str(n)]
        check(p["ref"].strip()==ref,"candidate_ref_mismatch")
        known.append(p["in_source_train"])
        candidates.append({k:p[k] for k in ("status","hyp","pieces")})
    model=run.frozen()
    start=time.monotonic()
    block=run.pack(model,rows,32)
    count,dim=block["q"].shape
    store=run.Store([block],count,dim,torch.device("cuda:0"))
    raw=run.predict(head.head,store,range(len(rows)))
    j=head.idx["key:neg"]
    prob=head.probabilities(raw)[:,j]
    elapsed=time.monotonic()-start
    src=[r[1] for r in rows]
    refs=[r[3] for r in rows]
    control=old.mismatched(src,store.lens)
    legacy=lock["recorded_w1_threshold"]
    expected=np.array([negative(t) for t in refs])
    observed=old.confusion(expected,prob,legacy)
    check(observed["tp"]==87 and observed["fp"]==14 and observed["fn"]==19,"W1_not_reproduced")
    report=summarize(candidates,refs,src,known,prob,prob[control],lock["threshold"],legacy)
    check(report["missed_before_mark_filter"]==7,"R02_target_population")
    report.update(lock=locked,legacy_detector=observed,weights=HEAD_SHA,dev=DEV_SHA,roster=ROSTER_SHA,
                  control="same source nearby duration shuffle, singleton nearest duration",
                  inference_s=round(elapsed,5),peak_MiB=round(torch.cuda.max_memory_allocated()/2**20))
    # Decisions and metrics only. No text, IDs, confidence vectors or waveforms are written.
    dump(dest/"summary.json",report)
    print("[W2 result]",run.compact(report["groups"]["all"]["locked"]),report["reasons"],flush=True)


def selfcheck():
    y=[True,False,False,True,True]
    p=[.95,.93,.1,.94,.9]
    cal=calibrate(y,p)
    check(cal["threshold"]==.93 and cal["present_above"]==2 and not cal["negative_free_above"],"threshold")
    def test(t,c=.93):
        return dict(status="ok",hyp=t,pieces=[dict(prob=[c,c],tokens=2,status="ok")])
    candidates=[test(t) for t in ["今天出门","[不确定]我去","不要出门","明天上班","要喝茶"]]
    refs=["今天不出门","我没去","不要出门","明天上班","要喝茶"]
    original=json.dumps(candidates)
    a=summarize(candidates,refs,["demo"]*5,[False]*5,[.99,.99,.99,.93,.8],[.1,.1,.1,.97,.8],.93,.5)
    check(a["groups"]["all"]["locked"]["tp"]==1 and a["groups"]["all"]["locked"]["fp"]==0,
          "filtered")
    check(a["groups"]["high"]["swapped"]["fp"]==1 and a["missed_already_marked"]==1,"control")
    check(a["artificial_deletion_only"]["matched"]==1,"synthetic_masking")
    check(a["reasons"]==["precision_not_demonstrated"] and original==json.dumps(candidates),"no_overclaim")
    check(wilson(7,7)[0]<.8 and not review(test("没有"),.99,.93)["alert"],"rare_target")
    run.compact(a)
    print("[W2 PASS] synthetic lock, ties, no edits, uncertainty exclusions, high confidence, controls")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("lock","dev","selfcheck"))
    p.add_argument("--work",type=Path,default=Path("runs/R03_W2"))
    args=p.parse_args()
    if args.phase=="selfcheck":
        return selfcheck()
    import fcntl
    os.umask(0o077)
    check(args.work.resolve().is_relative_to(run.ROOT) and args.work.name.startswith("R03_W2")
          and not args.work.is_symlink(),"path")
    args.work.mkdir(exist_ok=True,parents=True)
    guard=(args.work/"job.lock").open("a+")
    fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"CUDA_bfloat16")
    torch.set_num_threads(1)
    cfg,identity=configuration()
    obj=w.Witness.open(W1,device="cuda:0")
    if args.phase=="lock":
        lock_threshold(obj,cfg,identity,args.work)
    else:
        evaluate(obj,identity,args.work)


if __name__=="__main__":
    main()
