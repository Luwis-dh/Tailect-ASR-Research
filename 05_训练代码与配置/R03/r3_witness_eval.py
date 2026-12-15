"""Dev1 diagnostics for W1. Candidate choice is computed before reading any reference into metrics."""
import json
import re
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
import r3_witness as w
from r3_witness import check


def load_candidates(path,rows):
    p=Path(path).resolve(strict=True)
    check(p.is_file() and p.suffix==".jsonl" and "runs" in p.parts and
          not re.search(r"(?:test|sealed|acceptance|/train(?:\.|/))",str(p),re.I),"candidate_path")
    expected={"validation-"+str(n):t for n,_,_,t in rows}
    check(len(expected)==len(rows)==487,"dev1_required")
    by_id={}
    with p.open(encoding="utf8") as f:
        for line in f:
            item=json.loads(line)
            k=item["id"]
            check(k in expected and k not in by_id and isinstance(item["hyp"],str),
                  "candidate_requires_unique_dev1_ids")
            if "ref" in item:
                check(item["ref"].strip()==expected[k],"candidate_reference_mismatch")
            # Neither token confidences nor references enter the evidence model.
            by_id[k]=(item["hyp"],item.get("status","ok"))
    check(by_id.keys()==expected.keys(),"incomplete_pair")
    return [by_id[k] for k in expected]


def div(n,d):
    return round(float(n)/float(d),6) if d else None


def confusion(y,p,th):
    target=y.astype(bool);call=p>=th
    tp=int((target&call).sum());tn=int((~target&~call).sum())
    fp=int((~target&call).sum());fn=int((target&~call).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=div(tp,tp+fp),recall=div(tp,tp+fn),
                f1=div(2*tp,2*tp+fp+fn),brier=round(float(np.mean((p-y)**2)),6))


def detection(obj,y,p):
    ap=w.quality(y,p)
    supported=(y.sum(0)>=3)&(y.sum(0)<len(y))
    result={}
    labels=obj.labels
    families={"all":list(range(len(labels)))}
    for key in w.CORE:
        families[key]=[j for j,k in enumerate(labels) if k==key]
    for family in ("num","unit","char","word"):
        families[family]=[j for j,k in enumerate(labels) if k.startswith(family+":")]
    for k,idx in families.items():
        if not idx:
            result[k]={"available":False}
            continue
        m=confusion(y[:,idx],p[:,idx],obj.cal["threshold"][idx])
        present=np.array(idx)[supported[idx]]
        m.update(available=True,n_labels=len(idx),ap_eligible=len(present),
                 macro_ap=round(float(ap[present].mean()),6) if len(present) else None,
                 used_in_choice=int(np.sum(obj.weight[idx]>0)))
        result[k]=m
    return result


def mismatched(groups,lens):
    """Swap adjacent durations within a source. Mark singleton-source fallback explicitly."""
    b=defaultdict(list)
    for i,g in enumerate(groups):b[g].append(i)
    order=np.arange(len(groups))
    for key,ids in sorted(b.items()):
        ids.sort(key=lambda i:(lens[i],i))
        if len(ids)==1:
            i=ids[0]
            order[i]=min((j for j in range(len(groups)) if i!=j),key=lambda j:abs(lens[i]-lens[j]))
            continue
        while len(ids)>3:
            i,j=ids.pop(),ids.pop()
            order[i],order[j]=j,i
        for i,j in zip(ids,ids[1:]+ids[:1]):order[i]=j
    check((order!=np.arange(len(groups))).all(),"identity_in_control")
    return order


def facts(s):
    t=w.clean(s)
    a={name for pattern,name in ((w.NEG,"neg"),(w.APPROX,"approx"),(w.FIX,"fix")) if pattern.search(t)}
    a.update("number:"+v+"|"+str(u or "") for v,u in w.numbers(t))
    return a


def cost(ref,hyp):
    a=w.norm(ref);b=w.norm(hyp)
    i=d=s=0;prev=None;run=0;longest=0
    for op in Levenshtein.editops(a,b):
        if op.tag=="delete":
            d+=1
            run=run+1 if prev==(op.src_pos-1,op.dest_pos) else 1
            prev=(op.src_pos,op.dest_pos);longest=max(longest,run)
        elif op.tag=="insert":
            i+=1;prev=None
        else:
            s+=1;prev=None
    keys=facts(ref);observed=facts(hyp)
    missed=keys-observed;extra=observed-keys
    drop=int(longest>=6)
    loss=(i+d+s)+d+4*drop+3*len(missed)+2*len(extra)
    o=dict(chars=len(a),errors=i+d+s,deletions=d,insertions=i,drop6=drop,blank=int(not b),
           key_total=len(keys),key_omitted=len(missed),key_added=len(extra),loss=loss)
    for k in ("neg","fix","approx","number"):
        o[k+"_n"]=sum(t.split(":")[0]==k for t in keys)
        o[k+"_miss"]=sum(t.split(":")[0]==k for t in missed)
        o[k+"_fp"]=sum(t.split(":")[0]==k for t in extra)
    return o


def select(obj,p,left,right):
    votes=[obj.compare(prob,a[0],b[0]) for prob,a,b in zip(p,left,right,strict=True)]
    # The left candidate is the incumbent. Never switch to a failed challenger.
    pick=np.array([int(v["choice"]=="right" and not v["critical_conflict"] and b[1]=="ok")
                   for v,b in zip(votes,right,strict=True)],dtype=int)
    return pick,votes


def summarize(ids,scores,picks,left,right):
    origin=[scores[i][0] for i in ids]
    chosen=[scores[i][picks[i]] for i in ids]
    counts={k:sum(c[k] for c in chosen) for k in chosen[0]}
    losses=np.array([c["loss"]-base["loss"] for c,base in zip(chosen,origin)])
    counts.update(n=len(ids),cer=div(counts["errors"],counts["chars"]),
                  del_rate=div(counts["deletions"],counts["chars"]),
                  ins_rate=div(counts["insertions"],counts["chars"]),
                  loss_per_100=div(counts["loss"]*100,counts["chars"]),
                  switched=int(picks[ids].sum()),helped=int((losses<0).sum()),hurt=int((losses>0).sum()),
                  delta_loss_vs_left=int(losses.sum()),
                  failed=sum((right[i] if picks[i] else left[i])[1]!="ok" for i in ids))
    return counts


def paired_intervals(scores,pick,groups):
    # Same source composition, paired within row. Not a speaker-level confidence interval.
    rng=np.random.default_rng(317)
    fields=("errors","deletions","key_omitted","key_added","loss")
    changes=np.array([[r[j][k]-r[0][k] for k in fields]+[r[0]["chars"]]
                     for r,j in zip(scores,pick,strict=True)],dtype=float)
    sample=np.zeros((1500,len(fields)+1))
    for g in sorted(set(groups)):
        ids=np.flatnonzero(np.array(groups)==g)
        sample+=changes[rng.choice(ids,size=(len(sample),len(ids)))].sum(axis=1)
    diff=100*sample[:,:-1]/sample[:,-1:].clip(min=1)
    return {k:np.round(np.quantile(diff[:,j],[.025,.975]),5).tolist() for j,k in enumerate(fields)}


def report(obj,prob,rows,lens,left,right):
    groups=[r[1] for r in rows]
    n=len(rows)
    p0=np.broadcast_to(obj.cal["prior"],prob.shape)
    swap=mismatched(groups,lens)
    pm=prob[swap]
    pick,votes=select(obj,prob,left,right)
    controls={"always_left":np.zeros(n,dtype=int),"always_right":np.ones(n,dtype=int),
              "longer":np.array([int(len(w.norm(b[0]))>len(w.norm(a[0]))) for a,b in zip(left,right)]),
              "prior":select(obj,p0,left,right)[0],"mismatched":select(obj,pm,left,right)[0],"witness":pick}
    # Only now access references. Oracles are descriptive ceilings, never candidate policies.
    refs=[r[3] for r in rows]
    scores=[(cost(t,a[0]),cost(t,b[0])) for t,a,b in zip(refs,left,right,strict=True)]
    for k in ("loss","errors"):
        controls["oracle_"+k]=np.array([int(b[k]<a[k]) for a,b in scores])
    target=w.targets(refs,obj.labels)
    results={}
    for g in ["all",*sorted(set(groups))]:
        ids=[i for i in range(n) if g=="all" or groups[i]==g]
        results[g]=dict(policies={name:summarize(ids,scores,p,left,right) for name,p in controls.items()},
                        votes=dict(Counter(votes[i]["choice"] for i in ids)),
                        has_supported=sum(votes[i]["supported"]>0 for i in ids),
                        conflict=sum(votes[i]["critical_conflict"] for i in ids),
                        string_difference=sum(w.norm(left[i][0])!=w.norm(right[i][0]) for i in ids))
    return dict(n=n,utility=results,
                proxy_cost="edit_distance + deleted_chars + 4*I(consecutive_deletions>=6) + 3*missing_keys + 2*extra_keys",
                delta_per_100_proxy_chars_ci95=paired_intervals(scores,pick,groups),
                negative_control=dict(cross_source=sum(groups[i]!=groups[j] for i,j in enumerate(swap)),
                                      median_length_diff_frames=float(np.median(abs(lens-lens[swap])))),
                detection={key:detection(obj,target,p) for key,p in
                           (("matched",prob),("prior",p0),("mismatched",pm))})


def synthetic_check():
    labels=["key:neg","key:fix","key:approx","key:number","num:3","num:4"]
    texts=(["三点……不对，四点左右。","没有","改口","四点","来过","大概"]*10)
    y=w.targets(texts,labels)
    margin=(2*y.astype(float)-1)*6.
    cal=w.calibrate(labels,y.mean(0),np.zeros(len(labels)),margin,y)
    obj=w.Evidence(labels,cal)
    p=obj.probabilities(margin)
    a,b="没来","来"
    v=obj.compare(p[1],a,b)
    check(v["choice"]=="left" and abs(v["margin"]+obj.compare(p[1],b,a)["margin"])<1e-6,"antisymmetry")
    check(obj.compare(p[1],a,a)["choice"]=="tie" and
          obj.compare(np.zeros(len(labels)),a,b)["choice"]=="tie","abstain")
    check(cost("甲乙丙丁戊己庚辛","甲辛")["drop6"]==1,"span_loss")
    check(np.isclose(w.precision_recall(y[:,0],np.ones(len(y))),float(y[:,0].mean())),"ties")
    rows=[(i,"demo",None,t) for i,t in enumerate(texts)]
    left=[("来了","ok") for _ in texts]
    right=[(t,"ok") for t in texts]
    r=report(obj,p,rows,np.arange(len(texts))+5,left,right)
    check(r["detection"]["matched"]["all"]["f1"]==1 and
          r["utility"]["all"]["policies"]["witness"]["helped"]>0,"synthetic_report")
    json.dumps(r,allow_nan=False)
