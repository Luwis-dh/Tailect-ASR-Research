"""R03 dev1 only. Detect voiced time unsupported by the current transcript.
No training. detect() does not receive transcripts other than the current hypothesis,
target spans, case identity, solo decodes, or downstream labels.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch

for root in (Path.cwd(),Path(__file__).resolve().parents[2]/"03_子Agent研究成果"):
    if (root/"R02_metrics.py").is_file() and str(root) not in sys.path:sys.path.append(str(root))
import R02_metrics as met
import r3_search as search
import r3_retention as retain

SR=16000
HOP=320
MAX_BINS=12
DEV1="16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8"
MODES=("mid","pause","twice","zero")
METHODS=("coverage","nll","rare","marked","sparse")
SEED=121432
LIMIT=.70
NOW=time.monotonic
need=retain.require
write=retain.write
digest=retain.digest
filehash=retain.filehash


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def interval_map(x):
    """Voice approximation from energy only. No construction boundaries."""
    env=np.sqrt(np.mean(np.pad(x,(0,(-len(x))%HOP)).reshape(-1,HOP)**2,axis=1))
    q10,q90=np.percentile(env,[10,90])
    cut=max(1.e-5,min(.28*q90,max(.055*q90,1.8*q10)))
    active=np.flatnonzero(env>cut)
    if not len(active):return []
    pieces=np.split(active,np.flatnonzero(np.diff(active)>14)+1)
    pieces=[p for p in pieces if len(p)>=6]
    if not pieces:return []
    while len(pieces)>MAX_BINS:
        i=min(range(len(pieces)-1),key=lambda j:pieces[j+1][0]-pieces[j][-1])
        pieces[i:i+2]=[np.concatenate(pieces[i:i+2])]
    counts=[1]*len(pieces)
    while sum(counts)<MAX_BINS:
        i=max(range(len(pieces)),key=lambda j:len(pieces[j])/counts[j])
        if len(pieces[i])/counts[i]<=65:break
        counts[i]+=1
    bins=[]
    for p,count in zip(pieces,counts):
        for block in np.array_split(p,count):
            a,b=int(block[0])*HOP,min(len(x),(int(block[-1])+1)*HOP)
            bins.append(dict(a=a,b=b,center=min(len(x)-1,int(block[len(block)//2])*HOP+HOP//2),
                             active=round((len(block)*HOP-max(0,(int(block[-1])+1)*HOP-len(x)))/SR,4)))
    return bins


def waves(x,bins):
    controls=[x]
    for r in bins:
        a,b=r["a"],r["b"]
        y=x.copy()
        taper=min(80,(b-a)//4)
        f=np.linspace(1.,0.,taper,dtype=x.dtype)
        if taper:
            y[a:a+taper]*=f
            y[b-taper:b]*=f[::-1]
        y[a+taper:b-taper]=0.
        controls.append(y)
    return controls


@torch.inference_mode()
def token_odds(thinker,prefix,ids,deadline):
    # A saturated token can lose most of its margin while its probability stays near 1.
    # Explicitly exclude the target in float32; do not subtract two near-unit probabilities.
    y=torch.tensor(ids+[search.EOS],device=prefix.device,dtype=torch.long)
    body=thinker.get_input_embeddings()(y[:-1]).unsqueeze(0).expand(len(prefix),-1,-1)
    full=torch.cat((prefix,body),dim=1)
    outputs=thinker.model(inputs_embeds=full,use_cache=False)
    hidden=outputs.last_hidden_state[:,prefix.shape[1]-1:,:]
    need(hidden.shape[:2]==(len(prefix),len(y)),"target shift")
    features=hidden.reshape(-1,hidden.shape[-1])
    labels=y.repeat(len(prefix))
    chunks=[]
    for i in range(0,len(labels),96):
        if NOW()>=deadline:raise TimeoutError()
        logits=thinker.lm_head(features[i:i+96]).float()
        target=labels[i:i+96,None]
        chosen=logits.gather(1,target).squeeze(-1)
        logits.scatter_(1,target,-float("inf"))
        chunks.append(chosen-logits.logsumexp(1))
    values=torch.cat(chunks).view(len(prefix),len(y)).cpu().numpy()
    need(np.isfinite(values).all(),"nonfinite teacher-forced log odds")
    return values


def assign(weights):
    """Unique monotone token witnesses. An omitted interval must be allowed to remain unmatched."""
    k,n=weights.shape
    val=np.zeros((k+1,n+1),dtype=float)
    act=np.zeros((k+1,n+1),dtype=np.int8)
    for i in range(1,k+1):
        for j in range(1,n+1):
            options=(val[i-1,j],val[i,j-1],val[i-1,j-1]+weights[i-1,j-1]-.12)
            winner=max(range(3),key=options.__getitem__)
            val[i,j]=options[winner]
            act[i,j]=winner
    chosen=[None]*k
    while k and n:
        direction=act[k,n]
        if direction==0:k-=1
        elif direction==1:n-=1
        else:
            chosen[k-1]=n-1
            k-=1;n-=1
    return chosen


def flags(values,bins,threshold):
    usable=[i for i,b in enumerate(bins) if b["active"]>=.18]
    hits=[i for i in usable if values[i]>=threshold]
    peak=max(usable,key=lambda i:values[i]) if usable else None
    return dict(alarm=bool(hits),bins=hits,peak=peak,peak_risk=round(float(values[peak]),6) if peak is not None else 0.,
                seconds=round(sum(bins[i]["active"] for i in hits),4))


def diagnostic(logodds,content,bins,text,ntokens,sec):
    k=len(bins)
    need(logodds.shape==(k+1,len(content)+1),"odds dimensions")
    lexical=np.asarray(content,dtype=bool)
    # Sole negative controls are local mutes. EOS is tracked separately, never a lexical witness.
    body=logodds[:,:-1].astype(float)
    nll=np.logaddexp(0.,-body)
    shifts=body[0]-body[1:]
    prob_change=nll[1:]-nll[0]
    center=np.median(shifts,axis=0) if k>=3 else np.zeros(len(content))
    unique=shifts-.65*np.maximum(center,0)
    weights=np.tanh(np.clip(unique,0,16)/1.80)
    weight_nll=np.tanh(np.clip(prob_change,0,16)/1.25)
    for a in (weights,weight_nll):
        a[:,~lexical]=0.
    chosen=assign(weights)
    aligned=np.array([weights[i,j] if j is not None else 0. for i,j in enumerate(chosen)])
    positive=weights.max(axis=1)
    # A skipped event can make the remaining text easier when that sound is removed.
    improves=np.tanh(np.clip(-prob_change[:,lexical].sum(axis=1),0,15)/2.) if lexical.any() else np.zeros(k)
    risk=np.clip(1.-.73*aligned-.27*positive+.12*improves,0.,1.)
    weak_nll=1.-weight_nll.max(axis=1)
    evidence={name:flags(v,bins,threshold) for name,v,threshold in
              (("coverage",risk,LIMIT),("nll",weak_nll,.75))}
    mean_nll=float(nll[0,lexical].mean()) if lexical.any() else None
    worst=float(nll[0,lexical].max()) if lexical.any() else None
    global_flags(evidence,text,ntokens,sec,worst)
    return dict(status="ok",alarms=evidence,high_confidence=mean_nll is not None and mean_nll<=.35,
                mean_nll=round(mean_nll,6) if mean_nll is not None else None,
                weakest_nll=round(worst,6) if worst is not None else None,
                eos_log_odds=logodds[:,-1].round(4).tolist(),matched=chosen,delta=shifts.round(4).tolist(),
                risk=risk.round(4).tolist(),nll_risk=weak_nll.round(4).tolist(),
                acoustic_deficit=round(float(np.dot(risk,[b["active"] for b in bins])),5))


def global_flags(out,text,ntokens,sec,worst):
    for name,flag in (("rare",worst is not None and worst>-math.log(.12)),
                      ("marked",bool(met.MARK.search(text))),("sparse",sec>=6 and ntokens<sec*.43)):
        out[name]=dict(alarm=bool(flag),bins=None,peak=None,peak_risk=None,seconds=None)


def blank_or_silent(text,bins,sec,empty):
    # A voiced clip and an empty output is an actionable omission alert; no voice gives no local alarm.
    result={name:flags([float(empty)]*len(bins),bins,.5) for name in ("coverage","nll")}
    global_flags(result,text,0 if empty else len(met.norm(text)),sec,None)
    return dict(status="empty" if empty else "no_voice",alarms=result,high_confidence=False,
                acoustic_deficit=round(sum(x["active"] for x in bins) if empty else 0.,5))


@torch.inference_mode()
def measure(engine,x,hypotheses,budget=15.):
    """Batch different independent hypotheses only to reuse fixed acoustic encodings."""
    need(engine.cfg["lang"]=="Tiantai","Tiantai prompt expected")
    need(x.ndim==1 and 0<len(x)<=30*SR and np.isfinite(x).all(),"full 0-30 second waveform expected")
    search.sync(engine)
    start=NOW()
    deadline=start+budget
    sec=len(x)/SR
    bins=interval_map(x)
    tok=engine.w.processor.tokenizer
    traces={}
    prefix=None
    lookup={}
    for key,text in hypotheses.items():
        if text in lookup:
            traces[key]=lookup[text]
            continue
        begin=NOW()
        if not met.norm(text) or not bins:
            value=blank_or_silent(text,bins,sec,not met.norm(text))
        else:
            ids=search.target_ids(tok,text)
            if ids is None:value=dict(status="unsupported")
            else:
                try:
                    if NOW()>=deadline:raise TimeoutError()
                    if prefix is None:
                        prefix=search.feature_prefix(engine,waves(x,bins))
                    odds=token_odds(engine.w.model.thinker,prefix,ids,deadline)
                    symbols=[tok.decode([i],skip_special_tokens=True,clean_up_tokenization_spaces=False) for i in ids]
                    content=[any(c.isalnum() or c=="\ufffd" for c in s) for s in symbols]
                    value=diagnostic(odds,content,bins,text,len(ids),sec)
                    if NOW()>deadline:raise TimeoutError()
                except TimeoutError:value=dict(status="timeout")
        value["wall"]=round(NOW()-begin,6)
        lookup[text]=value
        traces[key]=value
    search.sync(engine)
    return dict(bins=bins,active=round(sum(b["active"] for b in bins),4),traces=traces,wall=round(NOW()-start,6))


def detect(engine,x,hyp,budget=5.):
    """Single-hypothesis inference API, no reference or timestamps needed."""
    return measure(engine,x,{"actual":hyp},budget)


def clean_piece(text):
    return met.MARK.sub("",text).strip()


def manual_controls(left,middle,right,mode):
    # Synthetic string perturbations for diagnosis only. Never feed these to training or use as outputs.
    l,m,r=[clean_piece(v) for v in (left,middle,right)]
    if not all(met.norm(v) for v in (l,m,r)):return {}
    if mode=="zero":return {"full":l+"\n"+r}
    pos=[i for i,c in enumerate(m) if c.isalnum()]
    if not pos:return {}
    center=pos[len(pos)//2]
    replacement=next((c for c in l+r if c.isalnum() and c!=m[center]),None)
    copies=2 if mode=="twice" else 1
    def wrap(fragment):
        return "\n".join([l]+[m]*(copies-1)+([fragment] if fragment else [])+[r])
    result=dict(full=wrap(m),drop=wrap(""))
    if replacement is not None:result["sub"]=wrap(m[:center]+replacement+m[center+1:])
    if len(pos)>=4:
        a=len(pos)//4
        b=a+len(pos)//2
        result["half"]=wrap(m[:pos[a]]+m[pos[b-1]+1:])
    return result


def contains_target(left,target,right,actual,mode):
    l,m,r,h=[met.norm(v) for v in (left,target,right,actual)]
    copies=2 if mode=="twice" else 1
    if mode=="zero":return None
    if not m or m in l+r:return None
    if len(m)<4 or mode=="short":return h.count(m)>=copies
    ordered,_=retain.matching(dict(L=l,M=m,R=r),h)
    found=ordered("M"*copies)
    return bool(found) if found is not None else None


def coverage_label(trace,bins,target):
    if "alarms" not in trace:return None
    locations=[i for i,b in enumerate(bins) if any(a<=b["center"]<z for a,z in target)]
    flags={}
    for key,v in trace["alarms"].items():
        local=v["bins"] is not None and bool(target)
        flags[key]=dict(alarm=v["alarm"],local=bool(set(v["bins"])&set(locations)) if local else None,
                        peak_local=(v["peak"] in locations) if local and v["alarm"] else False if local else None)
    return dict(methods=flags,deficit=trace["acoustic_deficit"],confident=trace["high_confidence"],
                local_peak=max((trace.get("risk",[])[i] for i in locations if i<len(trace.get("risk",[]))),default=None))


def rate(a,b):
    return round(float(a/b),5) if b else None


def compare(rows,labels):
    yes=[r for r in rows if r.get(labels) is True]
    no=[r for r in rows if r.get(labels) is False]
    methods={}
    for name in METHODS:
        exposed=[r["value"]["methods"][name] for r in yes]
        normal=[r["value"]["methods"][name] for r in no]
        tp=sum(v["alarm"] for v in exposed)
        fp=sum(v["alarm"] for v in normal)
        loc=[v["local"] for v in exposed if v["local"] is not None]
        pk=[v["peak_local"] for v in exposed if v["peak_local"] is not None]
        wrong=[v["local"] for v in normal if v["local"] is not None]
        methods[name]=dict(tp=tp,fp=fp,fn=len(yes)-tp,tn=len(no)-fp,recall=rate(tp,len(yes)),
            fpr=rate(fp,len(no)),precision=rate(tp,tp+fp),localized=sum(loc) if loc else None,
            loc_recall=rate(sum(loc),len(loc)),top1_loc_recall=rate(sum(pk),len(pk)),
            loc_false=rate(sum(wrong),len(wrong)))
    return dict(yes=len(yes),no=len(no),unknown=len(rows)-len(yes)-len(no),methods=methods)


def deletion_capture(rows):
    err=sum(r["delete"] for r in rows)
    out={}
    for name in METHODS:
        flagged=[r for r in rows if r["value"]["methods"][name]["alarm"]]
        n=sum(r["delete"] for r in flagged)
        out[name]=dict(alerts=len(flagged),alert_rate=rate(len(flagged),len(rows)),delete_in_alerts=n,
                       delete_capture=rate(n,err),mean_delete_if_alert=rate(n,len(flagged)),
                       mean_delete_if_quiet=rate(err-n,len(rows)-len(flagged)))
    return dict(n=len(rows),deleted_characters=err,methods=out)


def tie_ranks(x):
    order=np.argsort(x,kind="stable")
    ranks=np.empty(len(x),dtype=float)
    a=0
    while a<len(order):
        b=a+1
        while b<len(order) and x[order[b]]==x[order[a]]:b+=1
        ranks[order[a:b]]=(a+b-1)/2
        a=b
    return ranks


def spearman(a,b):
    if len(a)<3:return None
    x,y=tie_ranks(a),tie_ranks(b)
    if x.std()==0 or y.std()==0:return None
    return round(float(np.corrcoef(x,y)[0,1]),5)


def paired_ranking(rows,x,y):
    vals=[(r[x]["deficit"],r[y]["deficit"]) for r in rows if x in r and y in r]
    loc=[(r[x]["local_peak"],r[y]["local_peak"]) for r in rows if x in r and y in r and
         r[x]["local_peak"] is not None and r[y]["local_peak"] is not None]
    def report(items):
        n=len(items)
        return dict(n=n,higher=sum(a>b for a,b in items),tied=sum(a==b for a,b in items),
                    lower=sum(a<b for a,b in items),mean_delta=rate(sum(a-b for a,b in items),n))
    return dict(deficit=report(vals),local_peak=report(loc))


def aggregate(items):
    available=[r for r in items if "actual" in r["labels"]]
    actual=[dict(value=r["labels"]["actual"],missing=r["missing"],delete=r["delete"],
                 many_deletions=r["delete"]>=4 if r["delete"]==0 or r["delete"]>=4 else None,
                 substitutions=r["sub"]) for r in available]
    no_del_mismatch=[r for r in actual if not r["delete"] and r["substitutions"]>=2]
    strict=[r for r in actual if r["value"]["confident"]]
    known=[r for r in actual if r["missing"] is not None]
    control=[r["labels"] for r in items]
    def synthetic(key):
        pairs=[(q[key],q["full"]) for q in control if key in q and "full" in q]
        cases=[dict(value=x,missing=label) for a,b in pairs for x,label in ((a,True),(b,False))]
        table=compare(cases,"missing")
        return table
    fakes={}
    for key in ("full","sub","half","drop"):
        vals=[r[key] for r in control if key in r]
        fakes[key]=dict(n=len(vals),mean_deficit=rate(sum(v["deficit"] for v in vals),len(vals)),
                        methods={m:dict(alerts=sum(v["methods"][m]["alarm"] for v in vals),
                            rate=rate(sum(v["methods"][m]["alarm"] for v in vals),len(vals)),
                            local_alerts=sum(v["methods"][m]["local"] is True for v in vals) if m in ("coverage","nll") else None)
                            for m in METHODS})
    return dict(n=len(items),actual_scored=len(available),actual_status=dict(Counter(x["traces"]["actual"]["status"] for x in items)),
        generation_status=dict(Counter(x["generation_status"] for x in items)),controls=fakes,
        actual_context=compare(known,"missing"),actual_context_unresolved=len(items)-len(known),
        actual_context_high_confidence=compare(strict,"missing"),
        at_least_four_deleted_vs_zero=compare(actual,"many_deletions"),deletion_capture=deletion_capture(actual),
        no_deletion_two_substitutions=deletion_capture(no_del_mismatch),
        deficit_vs_delete_rho=spearman([r["value"]["deficit"] for r in actual],[r["delete"] for r in actual]),
        controlled_drop_vs_full=synthetic("drop"),controlled_half_vs_full=synthetic("half"),
        paired={a+"_minus_"+b:paired_ranking(control,a,b) for a,b in
                (("drop","full"),("drop","sub"),("half","full"),("drop","half"),("sub","full"))},
        compute_seconds=met.tails([v["wall"] for v in items]),
        actual_first_call_seconds=met.tails([v["traces"]["actual"].get("wall",0.) for v in available]),
        all_trace_status=dict(Counter(t["status"] for x in items for t in x["traces"].values())))


def summarize(results):
    groups=defaultdict(list)
    for v in results.values():
        groups[v["mode"]].append(v)
        if v["mode"] in ("mid","pause","twice","short"):groups["inserted"].append(v)
    return dict(n=len(results),modes={k:aggregate(z) for k,z in groups.items()},
                peak_mib=max((r.get("peak_mib",0) for r in results.values()),default=None),
                total_compute=round(sum(x["wall"] for x in results.values()),4))


def dev_rows(accept,folder):
    raw=(folder/"dev1.ids").read_bytes()
    need(hashlib.sha256(raw).hexdigest()==DEV1,"not frozen development IDs")
    permitted={"validation-"+str(int(i)) for i in raw.split()}
    need(len(permitted)==487,"bad dev1 size")
    rows=accept.roster("validation","dev",3600,480)
    need(len(rows)==487 and {r["id"] for r in rows}==permitted,"roster mismatch")
    return {r["id"]:r for r in rows}


def prepare(args,accept):
    db=dev_rows(accept,args.partition_dir)
    root=args.retention_dir
    bind=read(root/"binding.json")
    need(bind["scope"]["scope"]=="dev" and bind["scope"]["id_digest"]==digest(sorted(db)),"not dev1 retention")
    plan=read(root/"plan_private.json")
    need(digest(plan)==bind["plan"],"retention plan changed")
    need(set(plan["clips"])<=db.keys(),"non-development clip")
    need(all(db[k]["group"] in retain.SAFE_GROUPS and db[k]["ref"]==v["ref"] for k,v in plan["clips"].items()),"clip lineage mismatch")
    need(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,47}",args.tag) and args.tag not in ("v51","base","vguard"),"R02 or new weights only")
    stamp=read(root/(args.tag+"_binding.json"))
    need(stamp["tag"]==args.tag and stamp["plan"]==bind["plan"],"wrong predictor binding")
    if args.tag=="release":
        need(not args.factory and not args.model_id and stamp["release"]==filehash(accept.DEP/"MODEL.json")
             and stamp["policy"]==filehash(accept.DEP/"policy.json"),"release changed")
        factory=None
    else:
        need(args.factory and args.model_id and re.fullmatch(r"[a-zA-Z0-9_.-]+",args.model_id),"candidate factory and digest required")
        factory=retain.factories([args.tag+"="+args.factory],[args.tag])[args.tag]
        need(filehash(inspect.getsourcefile(factory))==stamp["source"] and args.factory==stamp["factory"],"factory changed")
    pfile=root/(args.tag+"_private.json")
    pred=read(pfile)
    need(pred.keys()==plan["jobs"].keys(),"incomplete retention predictions")
    triples=plan["triples"][:args.n or None]
    tasks=[]
    for g in triples:
        for mode in MODES:
            tasks.append(dict(k=g["case"]+"_"+mode,mode=mode,L=g["L"],M=g["M"],R=g["R"]))
    pool=[k for k,v in db.items() if k not in plan["clips"] and v["group"] in retain.SAFE_GROUPS and
          .45<=v["sec"]<=4. and 1<=len(met.norm(v["ref"]))<=4]
    rng=random.Random(SEED)
    rng.shuffle(pool)
    pool.sort(key=lambda k:len(met.norm(db[k]["ref"])))
    for j,m in enumerate(pool[:args.short]):
        l=triples[j%len(triples)]
        tasks.append(dict(k="short_%03d"%(j+1),mode="short",L=l["L"],M=m,R=l["R"]))
    real={}
    cfg=dict(scope="dev1",script=filehash(__file__),metrics=filehash(met.__file__),search=filehash(search.__file__),
             retention=filehash(retain.__file__),retention_plan=bind["plan"],retention_predictions=filehash(pfile),
             tag=args.tag,weights=args.model_id or stamp.get("release"),budget=args.budget,seed=SEED,
             threshold=LIMIT,short_requested=args.short,short_available=len(pool),n=len(triples))
    if args.search_dir:
        src=args.search_dir
        s=read(src/"binding.json")
        need(s["scope"]=="dev" and s["model"]["model_id"]==(args.model_id or "release"),"wrong search model or split")
        if args.tag=="release":
            need(s["model"]["release"]==stamp["release"] and s["model"]["policy"]==stamp["policy"],"search model drift")
        ids=read(src/"selection_private.json")
        need(len(set(ids))==len(ids)==s["n"] and set(ids)<=db.keys(),"search rows outside development")
        need(digest([[k,db[k]["group"],db[k]["sec"],db[k]["ref"]] for k in ids])==s["selection"],"wrong search roster")
        source=src/"candidates_private.json"
        real=read(source)
        need(real.keys()==set(ids),"incomplete search predictions")
        cfg["search_predictions"]=filehash(source)
        for j,k in enumerate(ids):
            tasks.append(dict(k="real_%03d"%(j+1),mode="real",M=k))
    cfg["task_digest"]=digest(tasks)
    @lru_cache(maxsize=64)
    def clip(k):
        need(k in db,"non-development audio request")
        x=np.asarray(accept.read_audio(db[k]["a"]),dtype=np.float32)
        need(abs(len(x)/SR-db[k]["sec"])<.01,"duration changed")
        h=hashlib.sha256(x.tobytes()).hexdigest()
        if k in plan["clips"]:need(h==plan["clips"][k]["sha_f32"],"retention audio changed")
        if k in real:need(h==real[k]["audio_sha256"],"search audio changed")
        return x
    def case(task,engine):
        key=task["k"]
        m=task["M"]
        mode=task["mode"]
        if mode=="real":
            return clip(m),real[m]["baseline"],{},db[m]["ref"],None,[]
        l,r=task["L"],task["R"]
        left,right=pred[l],pred[r]
        if mode=="short":
            gap=np.zeros(retain.SEP,dtype=np.float32)
            a,b=clip(l),clip(m)
            x=np.concatenate([a,gap,b,gap,clip(r)])
            solo=engine.recognize([b],diagnostic=False)[0]
            output=engine.recognize([x],diagnostic=False)[0]
            target=[[len(a)+len(gap),len(a)+len(gap)+len(b)]]
            ids=[l,m,r]
        else:
            job=plan["jobs"][key]
            x=np.concatenate([np.zeros(k,dtype=np.float32) if type(k) is int else clip(k) for k in job["sequence"]])
            need(len(x)==job["samples"],"invalid composition")
            solo=pred[m]
            output=pred[key]
            target_job=plan["jobs"][task["k"].split("_")[0]+"_mid"] if mode=="zero" else job
            target=[[a,b] for k,a,b in target_job["spans"] if k==m]
            ids=[k for k,_,_ in job["spans"]]
        need(len(target)==(2 if mode=="twice" else 1),"target timing absent")
        ref="\n".join(db[k]["ref"] for k in ids)
        valid=all(rec["status"]=="ok" for rec in (left,solo,right))
        controls=manual_controls(left["hyp"],solo["hyp"],right["hyp"],mode) if valid else {}
        hit=contains_target(left["hyp"],solo["hyp"],right["hyp"],output["hyp"],mode) if valid else None
        missing=(not hit) if hit is not None else None
        if mode=="zero":missing=False
        return x,output,controls,ref,missing,target
    return tasks,case,cfg,factory


def assemble_record(mode,measured,ref,actual,missing,target):
    v=met.score(dict(ref=ref,hyp=actual["hyp"],status=actual["status"]))
    labels={}
    for label,trace in measured["traces"].items():
        item=coverage_label(trace,measured["bins"],target)
        if item is not None:labels[label]=item
    return dict(**measured,mode=mode,target=target,missing=missing,generation_status=actual["status"],labels=labels,
                delete=v["delete"],insert=v["insert"],sub=v["sub"],chars=v["chars"])


def run(args):
    import accept
    os.umask(0o077)
    need(args.short>=0 and args.n>=0 and 1<=args.budget<=60,"invalid limits")
    need(not args.out.is_symlink(),"unsafe output")
    args.out.mkdir(parents=True,mode=0o700,exist_ok=True)
    binding=args.out/"binding.json"
    need(binding.is_file() or not list(args.out.iterdir()),"new output must be empty")
    tasks,case,cfg,factory=prepare(args,accept)
    retain.bind(binding,cfg)
    retain.bind(args.out/"tasks_private.json",tasks)
    print("[DESIGN]",len(tasks),dict(Counter(t["mode"] for t in tasks)),args.tag,cfg["task_digest"],flush=True)
    if args.plan_only:return
    folder=args.out/"records_private"
    folder.mkdir(mode=0o700,exist_ok=True)
    def path(task):return folder/(task["k"]+".json")
    results={t["k"]:read(path(t)) for t in tasks if path(t).is_file()}
    if len(results)<len(tasks):
        need(not args.score_only,"missing coverage records")
        engine=retain.load_model(accept,args.tag,{args.tag:factory})
        # Warm tokenizer, feature encoding, and teacher forcing on synthetic audio only.
        fake=np.sin(np.arange(SR,dtype=np.float32)*.081)*.08
        warm=detect(engine,fake,"合成试音",budget=15.)
        need(warm["traces"]["actual"]["status"]=="ok","synthetic warm-up failed")
        torch.cuda.reset_peak_memory_stats()
        start=NOW()
        last=-60.
        for t in tasks:
            k=t["k"]
            if k in results:continue
            job_start=NOW()
            x,actual,controls,ref,missing,target=case(t,engine)
            hyps=dict(actual=actual["hyp"],**controls)
            try:
                measured=measure(engine,x,hyps,budget=args.budget)
            except torch.cuda.OutOfMemoryError:
                measured=None
            if measured is None:
                torch.cuda.empty_cache()
                measured=dict(bins=[],traces={k:dict(status="oom") for k in hyps},wall=round(NOW()-job_start,6))
            record=assemble_record(t["mode"],measured,ref,actual,missing,target)
            record.update(peak_mib=int(torch.cuda.max_memory_allocated()/2**20),
                          total_wall=round(NOW()-job_start,6),inputs_sha256=digest(hyps))
            write(path(t),record)
            results[k]=record
            now=NOW()
            if now-last>=15 or len(results)==len(tasks):
                print("[COVERAGE]",len(results),len(tasks),round(now-start,2),record["peak_mib"],flush=True)
                write(args.out/"progress.json",dict(step=len(results),total=len(tasks),ts=time.time()))
                last=now
    summary=summarize(results)
    summary.update(binding=cfg,records_digest=digest(results),
                   wall_including_short_generation=round(sum(z["total_wall"] for z in results.values()),4))
    write(args.out/"summary.json",summary)
    print("[DONE]",len(results),summary["peak_mib"],summary["total_compute"],flush=True)


def selftest():
    torch.set_num_threads(1)
    # Synthetic, nonidentical tone bursts separated by 0.4 seconds.
    tone=np.sin(np.arange(SR,dtype=np.float32)*.06)*.2
    gap=np.zeros(6400,dtype=np.float32)
    x=np.concatenate([tone,gap,tone*.5,gap,tone*.7])
    bins=interval_map(x)
    assert len(bins)==3 and not interval_map(np.zeros_like(x))
    controls=waves(x,bins)
    assert controls[0] is x
    for w,b in zip(controls[1:],bins):
        assert len(w)==len(x) and np.array_equal(w[:b["a"]],x[:b["a"]])
        assert np.array_equal(w[b["b"]:],x[b["b"]:]) and w[b["center"]]==0.
    assert len(interval_map(np.tile(x,6)))<=MAX_BINS
    # Saturation: raw NLL barely changes, but the local log-odds change is strong.
    intact=np.full((4,4),15.,dtype=float)
    intact[1,0]=intact[2,1]=intact[3,2]=10.
    absent=intact[:,[0,2,3]]
    healthy=diagnostic(intact,[True]*3,bins,"甲乙丙",3,len(x)/SR)
    missed=diagnostic(absent,[True]*2,bins,"甲丙",2,len(x)/SR)
    assert healthy["high_confidence"] and not healthy["alarms"]["coverage"]["alarm"]
    assert healthy["alarms"]["nll"]["alarm"]
    assert missed["high_confidence"] and missed["alarms"]["coverage"]["bins"]==[1]
    assert missed["acoustic_deficit"]>healthy["acoustic_deficit"]
    # One lexical token cannot be used twice even if the two perturbations are identical.
    repeated=assign(np.array([[.98,0],[.97,0],[0,.91]]))
    assert [j for j in repeated if j is not None]==[0,1]
    assert contains_target("别处","下午一点","晚点","下午一点","twice") is False
    assert contains_target("别处","下午一点","晚点","下午一点下午一点","twice") is True
    assert contains_target("别处","买","晚点","没有买","short") is True
    assert contains_target("去买","买","晚点","去买","short") is None
    mixed=manual_controls("今天回家","下午四点左右","明天出发","twice")
    assert mixed["full"].count("下午四点左右")==2 and mixed["drop"].count("下午四点左右")==1
    assert len(met.norm(mixed["sub"]))==len(met.norm(mixed["full"]))
    assert met.score(dict(ref=mixed["full"],hyp=mixed["sub"],status="ok"))["delete"]==0
    assert spearman([1,1,3,5],[2,2,4,6])==1.
    rep=assemble_record("mid",dict(bins=bins,traces=dict(actual=missed,full=healthy,drop=missed),wall=.1),
                        "甲乙丙",dict(hyp="甲丙",status="ok"),True,[[bins[1]["a"],bins[1]["b"]]])
    summary=summarize({"a":rep})
    a=summary["modes"]["mid"]
    assert a["actual_context"]["methods"]["coverage"]["loc_recall"]==1.
    assert a["controlled_drop_vs_full"]["methods"]["coverage"]["fpr"]==0.
    assert a["deletion_capture"]["methods"]["coverage"]["delete_capture"]==1.
    assert "甲乙丙" not in retain.canonical(summary)
    assert blank_or_silent("[听不清]",bins,3.,True)["alarms"]["coverage"]["alarm"]
    # Check tensor alignment and stable log-sum-exp against a CPU double-precision reference.
    class Dummy:
        def get_input_embeddings(self):
            return lambda y:y.float().unsqueeze(-1)
        def model(self,inputs_embeds,use_cache):
            from types import SimpleNamespace
            return SimpleNamespace(last_hidden_state=inputs_embeds)
        def lm_head(self,z):
            t=torch.zeros(len(z),search.EOS+1,dtype=torch.float32)
            t[:,17]=z[:,0]*2.
            t[:,search.EOS]=z[:,0]
            return t
    t=Dummy()
    prefix=torch.tensor([[[0.],[15.]],[[0.],[4.]]],device="cpu")
    got=token_odds(t,prefix,[17],NOW()+60)
    log=t.lm_head(torch.tensor([[15.],[17.],[4.],[17.]])).double()
    expected=[]
    for row,j in zip(log,[17,search.EOS,17,search.EOS]):
        expected.append(float(row[j]-torch.cat([row[:j],row[j+1:]]).logsumexp(0)))
    assert np.allclose(got,np.asarray(expected).reshape(2,2),atol=2e-5)
    print("[SELFTEST OK] CPU-only saturation, local support, repeated words, controls, deletion and odds alignment")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retention-dir",type=Path,default=Path("runs/R03_retain_dev"))
    p.add_argument("--partition-dir",type=Path,default=Path("runs/R03_partition"))
    p.add_argument("--search-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--tag",default="release")
    p.add_argument("--factory")
    p.add_argument("--model-id")
    p.add_argument("--n",type=int,default=0,help="first N frozen triplets, 0 for all")
    p.add_argument("--short",type=int,default=10)
    p.add_argument("--budget",type=float,default=15.)
    actions=p.add_mutually_exclusive_group()
    actions.add_argument("--self-test",action="store_true")
    actions.add_argument("--plan-only",action="store_true")
    actions.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    if not __debug__:raise RuntimeError("optimized mode disabled")
    if args.self_test:return selftest()
    if not args.out:p.error("--out required")
    run(args)


if __name__=="__main__":
    main()
