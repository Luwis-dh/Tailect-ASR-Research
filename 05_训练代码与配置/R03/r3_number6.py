"""R03 N1. Frozen dev1-only, order/repetition/absence diagnostics on complete audio.
Design uses reference metadata and duration before any prediction file is opened.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
import unicodedata

import numpy as np
import soundfile as sf

for d in (Path.cwd(),Path(__file__).resolve().parents[2]/"03_子Agent研究成果"):
    if (d/"R02_metrics.py").is_file() and str(d) not in sys.path:sys.path.append(str(d))
import R02_metrics as met

SR=16000
SEED=121451
DEV1="16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8"
SOURCES=("magic","luyin","scene","yubao_sentence","yubao_vocabulary","ttrjs","douyin")
SEQUENCES={"a":"A","b":"B","ab":"AB","ba":"BA","aba":"ABA","bab":"BAB","aza":"AbA","bzb":"BaB"}
FAMILIES={"solo":("a","b"),"order":("ab","ba"),"repeat":("aba","bab"),"silence":("aza","bzb")}
TIME_UNITS={"点","分","秒","小时","分钟","年","月","日","号","周","天","星期","个月"}
MEASURES={"元","角","斤","公斤","吨","克","公里","米","厘米","里","升","毫升","岁","%","度","倍","成"}
CLOCK=re.compile(r"(?<![0-9])([01]?[0-9]|2[0-3])[:：]([0-5][0-9])(?::([0-5][0-9]))?(?![0-9])")
HALF=re.compile(r"([0-9零〇一二三四五六七八九十两]+)(?:点钟|点|时)半")
AMBIG=re.compile(r"(?:[0-9]\.[0-9]|[0-9零〇一二三四五六七八九十两]点[0-9零〇一二三四五六七八九十两]+(?![0-9零〇一二三四五六七八九十两分秒])|[一二三四五六七八九十百千万两](?:几|来|多)(?:个|岁|块|元|人|斤|公里)|[一二三四五六七八九十]两(?!个))")
STRATA=("correction","clock","measurement","same_unit","different_unit","approx","multi","plain","uncertain")


def need(ok,msg):
    if not ok:raise ValueError(msg)


def canonical(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def save(path,obj):
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf8") as f:f.write(canonical(obj)+"\n")
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def bind(path,obj):
    if path.exists():need(not path.is_symlink() and read(path)==obj,"changed binding, choose a fresh directory")
    else:save(path,obj)


def clock_fix(m):
    return str(int(m[1]))+"点"+str(int(m[2]))+"分"+(str(int(m[3]))+"秒" if m[3] else "")


def tokens(raw):
    """Return (value, unit) pairs, with explicitly absent units represented by ''."""
    s=met.clear(raw)
    s=CLOCK.sub(clock_fix,s)
    s=HALF.sub(lambda m:m[1]+"点30分",s)
    s=re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))","",s)
    out=[]
    for m in met.NUM.finditer(s):
        num,unit=m.groups()
        if unit is None and num in ("一","两","幺"):continue
        value=met.number_value(num)
        unit=met.UNITS.get(unit,unit or "")
        # Keep serial leading zeros except when a clock context explicitly identifies a minute.
        if unit in ("分","秒") and out and out[-1][1] in ("点","分") and value.isdigit():
            value=str(int(value))
        out.append((value,unit))
    return out


def describe_ref(r):
    t=r["ref"]
    parsed=tokens(t)
    units={u for v,u in parsed if u}
    values={v for v,u in parsed}
    corr=bool(met.CORR.search(met.norm(t))) and len(values)>1
    approx=bool(met.APPROX.search(met.norm(t)))
    weak=bool(AMBIG.search(unicodedata.normalize("NFKC",t))) or all(
        v=="1" and u in ("个","次","条","件","只","人","位","家","块") for v,u in parsed)
    return dict(tokens=parsed,units=units,values=values,corr=corr,approx=approx,weak=weak,
                clock=bool(units&TIME_UNITS),measure=bool(units&MEASURES),sec=r["sec"],source=r["group"])


def stratum(a,b):
    if a["weak"] or b["weak"]:return "uncertain"
    if a["corr"] or b["corr"]:return "correction"
    if a["approx"] or b["approx"]:return "approx"
    if a["clock"] or b["clock"]:return "clock"
    if a["measure"] or b["measure"]:return "measurement"
    if len(a["tokens"])>1 or len(b["tokens"])>1:return "multi"
    if not a["units"] or not b["units"]:return "plain"
    return "same_unit" if a["units"]==b["units"] else "different_unit"


def design(rows,limit,seed=SEED):
    # One row per normalized script. Pair graphs are chosen before decoding.
    rng=random.Random(seed)
    pool=sorted(rows,key=lambda r:r["id"])
    rng.shuffle(pool)
    rejected=Counter();scripts=set();db={};meta={}
    for r in pool:
        if r["group"] not in SOURCES:rejected["source"]+=1;continue
        if not .45<=r["sec"]<=11.7:rejected["duration"]+=1;continue
        info=describe_ref(r)
        if not info["tokens"]:rejected["no_numeric_event"]+=1;continue
        if len(info["tokens"])>6 or any(len(v)>8 for v,u in info["tokens"]):
            rejected["complex_or_long_serial"]+=1;continue
        norm=met.norm(r["ref"])
        if norm in scripts:rejected["duplicate_script"]+=1;continue
        scripts.add(norm)
        db[r["id"]]=r
        meta[r["id"]]=info
    edges=[]
    for i,a in enumerate(sorted(db)):
        for b in sorted(db)[i+1:]:
            p,q=meta[a],meta[b]
            if p["values"]&q["values"]:continue
            dur=p["sec"]+q["sec"]+max(p["sec"],q["sec"])
            if dur+.32>24.95:continue
            level=stratum(p,q)
            signature=tuple(sorted((tuple(p["tokens"]),tuple(q["tokens"]))))
            edges.append((a,b,level,signature))
    # Multiple fixed random traversals improve matching coverage without using recognition quality.
    best=None
    for trial in range(32):
        rng=random.Random(seed+trial+1)
        avail=defaultdict(list)
        for edge in edges:avail[edge[2]].append(edge)
        for z in avail.values():rng.shuffle(z)
        chosen=[];used=set();sigs=set()
        while len(chosen)<limit:
            progressed=False
            for level in STRATA:
                if level=="uncertain" and any(avail[k] for k in STRATA[:-1]):continue
                while avail[level]:
                    a,b,kind,sig=avail[level].pop()
                    if a in used or b in used or sig in sigs:continue
                    if rng.random()<.5:a,b=b,a
                    chosen.append((a,b,kind))
                    used.update([a,b]);sigs.add(sig)
                    progressed=True
                    break
                if len(chosen)==limit:break
            if not progressed:break
        strength=sum(not meta[a]["weak"] and not meta[b]["weak"] for a,b,_ in chosen)
        key=(strength,len(chosen),len({k for a,b,k in chosen}),sum(bool(meta[i]["units"]) for i in used),
             len({v for i in used for v in meta[i]["values"]}),len({meta[i]["source"] for i in used}),
             -sum(meta[i]["sec"] for i in used))
        if best is None or key>best[0]:best=(key,chosen)
    pairs=[]
    for i,(a,b,level) in enumerate(best[1]):
        p,q=meta[a],meta[b]
        dur=p["sec"]+q["sec"]+max(p["sec"],q["sec"])
        gap=1.05 if i%2 and dur+2.10<=24.95 else .16
        groups=[level,"long_gap" if gap>.5 else "short_gap"]
        if p["corr"] or q["corr"]:groups.append("has_correction_marker")
        if p["approx"] or q["approx"]:groups.append("has_approximation")
        if p["clock"] or q["clock"]:groups.append("has_time_or_date")
        if p["measure"] or q["measure"]:groups.append("has_measurement")
        if p["units"] and q["units"]:
            groups.append("both_have_units")
            groups.append("unit_overlap" if p["units"]&q["units"] else "units_disjoint")
        if len(p["tokens"])==len(q["tokens"])==1:groups.append("one_value_each")
        if not (p["weak"] or q["weak"]):groups.append("not_weak")
        pairs.append(dict(case=f"n{i+1:03d}",A=a,B=b,stratum=level,subsets=groups,gap=gap))
    selected={p[k] for p in pairs for k in ("A","B")}
    need(len(selected)==2*len(pairs),"component reuse")
    public=dict(dev1=len(rows),requested_upper_bound=limit,eligible_clips=len(db),eligible_pairs=len(edges),
       eligible_weak=sum(v["weak"] for v in meta.values()),selected_clips=len(selected),
       selected_pairs=len(pairs),remaining_eligible_clips=len(db)-len(selected),excluded=dict(rejected),
       distinct_values=len({x for i in selected for x in meta[i]["values"]}),
       distinct_units=len({x for i in selected for x in meta[i]["units"]}),
       ref_events=sum(len(meta[i]["tokens"]) for i in selected),
       ref_unit_events=sum(sum(bool(u) for _,u in meta[i]["tokens"]) for i in selected),
       sources=dict(Counter(meta[i]["source"] for i in selected)),
       strata={k:sum(p["stratum"]==k for p in pairs) for k in STRATA},
       subset_counts=dict(Counter(z for p in pairs for z in p["subsets"])),seed=seed,
       requests=len(pairs)*len(SEQUENCES),max_pair_membership=int(bool(selected)),
       max_audio_presentations=max((sum(seq.count(k) for seq in SEQUENCES.values()) for k in ("A","B")),default=0) if selected else 0)
    return pairs,public


def render(sequence,a,b,gap):
    bank={"A":a,"B":b}
    result=[]
    for k in sequence:
        if result:result.append(np.zeros(round(SR*gap),dtype=np.float32))
        x=bank[k.upper()]
        result.append(x if k.isupper() else np.zeros_like(x))
    return np.concatenate(result)


def values(seq):
    return [v for v,u in seq]


def classify(expected,observed,other=None):
    """Partition raw counts without inventing an unobservable true cause."""
    target=values(expected)
    got=values(observed)
    ref,obs=Counter(target),Counter(got)
    absent=sum((ref-obs).values())
    novel=sum((obs-ref).values())
    matched=sum((ref&obs).values())
    full_units=sum(bool(u) for v,u in expected)
    unit_ok=unit_change=unit_drop=unit_gain=matched_unit=0
    for value in ref.keys()&obs.keys():
        left=Counter(u for v,u in expected if v==value)
        right=Counter(u for v,u in observed if v==value)
        common=left&right
        same=sum(n for k,n in common.items() if k)
        left-=common;right-=common
        given=sum(n for k,n in left.items() if k)
        actual=sum(n for k,n in right.items() if k)
        changed=min(given,actual)
        dropped=min(given-changed,right[""])
        added=min(actual-changed,left[""])
        unit_ok+=same;unit_change+=changed;unit_drop+=dropped;unit_gain+=added
        matched_unit+=same+changed+dropped
    common=met.lcs_size(target,got)
    if target==got:part="exact"
    elif absent and novel:part="missing_and_extra"
    elif absent:part="missing_only"
    elif novel:part="ordered_extra" if common==len(target) else "wrong_order_extra"
    else:part="same_bag_wrong_order"
    substitutions=min(absent,novel)
    # Stronger, still provisional signal for a one-for-one substitution.
    single_swap=(len(got)==len(target) and sum(v!=w for v,w in zip(target,got))==1 and absent==novel==1)
    swap_unit=single_swap and any(v!=w and u==t and bool(u) for (v,u),(w,t) in zip(expected,observed))
    return dict(requests=1,required=len(target),reported=len(got),matched_bag=matched,missing_raw=absent,extra_raw=novel,
        net_omitted=absent-substitutions,net_added=novel-substitutions,possible_replaced=substitutions,
        one_slot_replaced=int(single_swap),one_slot_same_unit=int(swap_unit),
        exact=int(target==got),ordered=int(common==len(target)),same_bag_bad_order=int(part=="same_bag_wrong_order"),
        displaced_matches=matched-common,opposite_exact=int(other is not None and got==values(other) and target!=got),
        all_units_and_values_exact=int(expected==observed),unit_targets=full_units,
        unit_value_identifiable=matched_unit,unit_kept=unit_ok,unit_changed=unit_change,
        unit_dropped=unit_drop,unit_added_on_matched_value=unit_gain,unmatched_unit_target=full_units-matched_unit,
        **{"partition_"+part:1})


def add_context_metrics(result,refs,hyp,seq):
    ref_parts=[refs[k] for k in seq if k.isupper()]
    fused="".join(ref_parts)
    expected=[v for s in ref_parts for v in tokens(s)]
    old=[v for s in ref_parts for v in met.numbers(s)[0]]
    result["r02_value_exact"]=int(old==met.numbers(hyp)[0])
    result["perfect_fusion_changes_values"]=int(values(tokens(fused))!=values(expected))
    result["observed_matches_fused_only"]=int(not result["exact"] and values(tokens(hyp))==values(tokens(fused)))
    for name,rx in (("corr",met.CORR),("approx",met.APPROX),("neg",met.NEG)):
        want=sum(len(rx.findall(met.norm(t))) for t in ref_parts)
        seen=len(rx.findall(met.norm(hyp)))
        result[name+"_n"]=want
        result[name+"_missing"]=max(0,want-seen)
        result[name+"_extra"]=max(0,seen-want)


def assess(pair,db,preds):
    refs={k:db[pair[k]]["ref"] for k in ("A","B")}
    core={k:tokens(v) for k,v in refs.items()}
    def row(key):return preds[pair["case"]+"_"+key]
    solos={k:tokens(row(k.lower())["hyp"]) for k in core}
    def build(seq,bank):
        return [z for k in seq if k.isupper() for z in bank[k]]
    directions={}
    self_ok=all(row(k)["status"]=="ok" for k in ("a","b")) and all(solos.values()) and not set(values(solos["A"]))&set(values(solos["B"]))
    for name,seq in SEQUENCES.items():
        r=row(name);observed=tokens(r["hyp"])
        other=build(seq[::-1],core) if name in ("ab","ba") else None
        z=classify(build(seq,core),observed,other)
        add_context_metrics(z,refs,r["hyp"],seq)
        ok=r["status"]=="ok"
        z.update(non_ok=int(not ok),ok_exact=int(ok and z["exact"]),
                 ok_ordered=int(ok and z["ordered"]),ok_units_exact=int(ok and z["all_units_and_values_exact"]),
                 marked=int(bool(met.MARK.search(r["hyp"]))),empty_numbers=int(not observed),
                 own_eligible=int(self_ok),own_exact=int(self_ok and ok and values(observed)==values(build(seq,solos))))
        if name in ("aza","bzb"):
            missing_symbol=seq[1].upper()
            z["silent_middle_phantom"]=int(bool(set(values(core[missing_symbol]))&set(values(observed))))
        directions[name]=z
    contrast=[]
    for full,empty,edge,center in (("aba","aza","A","B"),("bab","bzb","B","A")):
        wanted=values(core[center])
        twice=values(core[edge])*2
        present=values(tokens(row(full)["hyp"]))
        clear=values(tokens(row(empty)["hyp"]))
        center_ok=[v for v in present if v in set(wanted)]==wanted
        side_ok=[v for v in present if v in set(twice)]==twice
        control_ok=[v for v in clear if v in set(twice)]==twice
        both_ok=not directions[full]["non_ok"] and not directions[empty]["non_ok"]
        directions[full].update(middle_projected_once=int(center_ok),side_values_projected_twice=int(side_ok))
        directions[empty]["side_values_projected_twice"]=int(control_ok)
        contrast.append(int(both_ok and center_ok and not directions[empty]["silent_middle_phantom"]))
    result={"middle_specific_both":int(all(contrast))}
    for family,keys in FAMILIES.items():
        items=[directions[k] for k in keys]
        for name in ("ok_exact","ok_ordered","ok_units_exact","own_exact"):
            result[family+"_both_"+name]=int(all(v[name] for v in items))
        result[family+"_any_failure"]=int(any(v["non_ok"] for v in items))
    result["order_same_nonempty"]=int(bool(tokens(row("ab")["hyp"])) and values(tokens(row("ab")["hyp"]))==values(tokens(row("ba")["hyp"])))
    result["order_both_opposite"]=int(all(directions[k]["opposite_exact"] for k in ("ab","ba")))
    result["two_and_three_and_silence_exact"]=int(all(result[f+"_both_ok_exact"] for f in ("order","repeat","silence")))
    result["silence_any_phantom"]=int(any(directions[k]["silent_middle_phantom"] for k in ("aza","bzb")))
    result["own_eligible"]=int(self_ok)
    return dict(pair=result,requests=directions)


def frac(n,d):
    return round(n/d,6) if d else None


def totals(z):
    result=Counter()
    for item in z:result.update(item)
    return dict(result)


def aggregate(cases):
    pair=totals(v["pair"] for v in cases)
    cols={}
    for family,keys in FAMILIES.items():
        stat=totals(v["requests"][k] for v in cases for k in keys)
        for name in ("exact","missing_only","missing_and_extra","ordered_extra","wrong_order_extra","same_bag_wrong_order"):
            stat.setdefault("partition_"+name,0)
        n=stat.get("requests",0)
        need(n==sum(v for k,v in stat.items() if k.startswith("partition_")),"partition count mismatch")
        stat.update(n=n,strict_rate=frac(stat.get("ok_exact",0),n),
                    both_rate=frac(pair.get(family+"_both_ok_exact",0),len(cases)),
                    own_both_rate=frac(pair.get(family+"_both_own_exact",0),pair.get("own_eligible",0)),
                    unit_retention=frac(stat.get("unit_kept",0),stat.get("unit_targets",0)))
        cols[family]=stat
    return dict(n=len(cases),pairs=pair,conditions=cols)


def pair_compare(a,b,keys):
    result={}
    for col in ("solo_both_ok_exact","order_both_ok_exact","order_both_ok_units_exact","order_both_ok_ordered",
                "repeat_both_ok_exact","silence_both_ok_exact","silence_any_phantom","two_and_three_and_silence_exact"):
        changes=[a[k]["pair"][col]-b[k]["pair"][col] for k in keys]
        ci=None
        if len(changes)>=10 and sum(v!=0 for v in changes)>=5:
            rng=random.Random(SEED)
            draws=sorted(sum(rng.choices(changes,k=len(changes)))/len(changes) for _ in range(2000))
            ci=[met.percentile(draws,.025),met.percentile(draws,.975)]
        result[col]=dict(n=len(keys),delta=frac(sum(changes),len(keys)),higher=changes.count(1),
                         lower=changes.count(-1),same=changes.count(0),ci95=ci)
    return result


def summary(pairs,db,predictions,public):
    out=dict(plan=public,models={},paired={})
    details={}
    for tag,preds in predictions.items():
        z={g["case"]:assess(g,db,preds) for g in pairs}
        details[tag]=z
        groups=defaultdict(list)
        for g in pairs:
            for sub in g["subsets"]:groups[sub].append(z[g["case"]])
        both=[v for v in z.values() if v["pair"]["solo_both_ok_exact"]]
        clean=[v for v in z.values() if v["pair"]["solo_both_ok_units_exact"]]
        stats=[r["batch_wall"] for r in preds.values() if r.get("batch_first")]
        out["models"][tag]=dict(all=aggregate(list(z.values())),solo_values_ok=aggregate(both),
            directions={s:totals(v["requests"][s] for v in z.values()) for s in SEQUENCES},
            solo_values_and_units_ok=aggregate(clean),subsets={k:aggregate(t) for k,t in groups.items()},
            status=dict(Counter(x["status"] for x in preds.values())),
            decode_seconds=round(sum(stats),4),batch_seconds=met.tails(stats),batches=len(stats),
            peak_mib=max((r.get("peak_mib",0) for r in preds.values()),default=0))
    for tag,a in details.items():
        refs={"v51","base","r02"}
        if tag.startswith(("R03_E1_","R03_F0_")):refs.update(t for t in details if t.startswith("R03_E0_"))
        for old in sorted(refs&set(details)):
            if old==tag or tag in ("v51","base"):continue
            b=details[old]
            keys=sorted(a)
            ids=[k for k in keys if a[k]["pair"]["solo_both_ok_exact"] and b[k]["pair"]["solo_both_ok_exact"]]
            out["paired"][tag+"_minus_"+old]=dict(all=pair_compare(a,b,keys),both_solos_correct=pair_compare(a,b,ids),
                first_common=aggregate([a[k] for k in ids]),second_common=aggregate([b[k] for k in ids]))
    return out,details


def prepare(rows,pairs,ac):
    db={r["id"]:r for r in rows}
    ids=sorted({g[k] for g in pairs for k in ("A","B")})
    signals={}
    clips={}
    for k in ids:
        r=db[k]
        need(r["group"] in SOURCES,"ineligible source")
        x=np.asarray(ac.read_audio(r["a"]),dtype="float32")
        need(abs(len(x)/SR-r["sec"])<.01 and x.ndim==1 and np.isfinite(x).all(),"invalid recording")
        signals[k]=x
        clips[k]=dict(group=r["group"],ref=r["ref"],samples=len(x),sha=hashlib.sha256(x.tobytes()).hexdigest())
    jobs={}
    for pair in pairs:
        for mode,seq in SEQUENCES.items():
            k=pair["case"]+"_"+mode
            a,b=signals[pair["A"]],signals[pair["B"]]
            samples=sum(len(signals[pair[s.upper()]]) for s in seq)+(len(seq)-1)*round(pair["gap"]*SR)
            need(0<samples<=25*SR,"clip length guard")
            jobs[k]=dict(pair=pair["case"],A=pair["A"],B=pair["B"],seq=seq,samples=samples,gap=pair["gap"])
    def audio(k):
        job=jobs[k]
        x=render(job["seq"],signals[job["A"]],signals[job["B"]],job["gap"])
        need(len(x)==job["samples"],"waveform length drift")
        return x
    return dict(pairs=pairs,clips=clips,jobs=jobs),audio,db


def families(tag):
    full=tag.split("@")
    need(len(full)<=2,"use tag or tag@step")
    name=full[0]
    if name in ("v51","r02","base","release","vcontrol","bcontrol"):
        need(len(full)==1,"version needs no step")
        return ("r02" if name=="release" else name),"best"
    if name in ("E0","E1","F0","E2","E3","F1","F2","E4","E5","EC0","EC1","EP0","EP1","EP2"):name="R03_"+name
    need(name in ("R03_E0","R03_E1","R03_F2","R03_F0","R03_E2","R03_E3","R03_F1","R03_E4","R03_E5","R03_EC0","R03_EC1","R03_EP0","R03_EP1","R03_EP2"),"unknown N1 candidate")
    step=full[1] if len(full)>1 else "best"
    need(re.fullmatch(r"best|latest|[0-9]{1,9}",step),"invalid checkpoint step")
    return name,step


def resolve(specs,cand):
    aliases={}
    slots={}
    seen={}
    @lru_cache(None)
    def descriptor(tag,step):
        return cand.describe(tag,step)
    for spec in specs:
        tag,step=families(spec)
        why="requested"
        if tag in ("r02","v51","base","vcontrol","bcontrol"):
            desc=descriptor(tag,"best")
            key=tag
            signature=tag
        else:
            _,info=cand.checkpoint(tag,step)
            if step=="best" and info["step"]==0:
                _,info=cand.checkpoint(tag,"latest")
                why="best_zero_use_verified_latest"
            if info["step"]==0:
                tag,key,step="r02","r02","best"
                desc=descriptor(tag,step)
                signature="r02"
                why="shared_zero_step_not_a_new_system"
            else:
                step=str(info["step"])
                desc=descriptor(tag,step)
                need(desc["model"]["adapter"]==info,"checkpoint moved during resolution")
                key=tag+"_"+step
                signature=info["sha256"]
        if signature not in seen:
            seen[signature]=key
            slots[key]=dict(tag=tag,step=step,description=desc)
        aliases[spec]=dict(resolved=seen[signature],reason=why)
    return aliases,slots


def batches(jobs,batch):
    q=sorted(jobs,key=lambda k:(jobs[k]["samples"],k))
    groups=[]
    while q:
        z=min(len(q),batch)
        while z>1 and z*jobs[q[z-1]]["samples"]>240*SR:z-=1
        groups.append(q[:z])
        q=q[z:]
    return groups


def predict(model,ac,plan,make_audio,cache,out,tag,batch):
    import torch
    jobs=plan["jobs"]
    groups=batches(jobs,batch)
    predictions=read(cache) if cache.exists() else {}
    need(set(predictions)<=set(jobs),"foreign prediction")
    start=time.monotonic()
    with tempfile.TemporaryDirectory(dir=out,prefix=".n1_") as work:
        def block(keys):
            requests=[]
            for i,k in enumerate(keys):
                p=Path(work)/(str(i)+".wav")
                sf.write(p,make_audio(k),SR,subtype="FLOAT")
                requests.append({"a":str(p)})
            t=time.monotonic()
            results=ac.runbatch(model,requests)
            torch.cuda.synchronize()
            return results,round(time.monotonic()-t,6)
        first=min((k for k in jobs if len(jobs[k]["seq"])==1),key=lambda k:abs(jobs[k]["samples"]/SR-3.))
        block([first])
        torch.cuda.reset_peak_memory_stats()
        for keys in groups:
            if all(k in predictions for k in keys):continue
            need(not any(k in predictions for k in keys),"partial batch")
            results,wall=block(keys)
            peak=int(torch.cuda.max_memory_allocated()/2**20)
            for i,(k,r) in enumerate(zip(keys,results,strict=True)):
                predictions[k]=dict(hyp=r["hyp"],status=r["status"],tokens=int(r.get("tokens",0)),
                    batch_wall=wall,batch_first=i==0,batch_size=len(keys),peak_mib=peak,first_stops=[part.get('first_stop')for part in r.get('pieces',[]) if part.get('first_stop')])
            save(cache,predictions)
            now=time.monotonic()
            print("[N1]",tag,len(predictions),len(jobs),round(now-start,2),peak,flush=True)
            save(out/"progress.json",dict(model=tag,step=len(predictions),total=len(jobs),ts=time.time()))
    return predictions


def run(args):
    import r3_cand5 as cand
    import torch
    os.umask(0o077)
    ac=cand.ac
    need(1<=args.pairs<=40 and 1<=args.batch<=24,"invalid N1 limits")
    need(not args.out.is_symlink(),"invalid output")
    root=args.out
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    need((root/"binding.json").is_file() or not list(root.iterdir()),"output directory not empty")
    need(ac.digest(cand.sp.PART/"dev1.ids")==DEV1,"dev1 fingerprint")
    rows=cand.sp.subset("dev1")
    need(len(rows)==487,"unexpected dev1 size")
    pairs,public=design(rows,args.pairs)
    plan,make_audio,db=prepare(rows,pairs,ac)
    bind_cfg=dict(protocol="R03_N1_v1",scope="dev1",dev1_sha256=DEV1,driver=ac.digest(__file__),
        metrics=ac.digest(met.__file__),candidates=ac.digest(cand.__file__),split=ac.digest(cand.sp.__file__),
        accept=ac.digest(ac.__file__),seed=SEED,batch=args.batch,limit=args.pairs,plan=digest(plan))
    bind(root/"binding.json",bind_cfg)
    bind(root/"design_private.json",plan)
    public["planned_batches"]=len(batches(plan["jobs"],args.batch))
    bind(root/"plan_public.json",public)
    print("[N1 PLAN]",canonical(public),flush=True)
    if args.plan_only:return
    if not pairs:
        save(root/"summary.json",dict(binding=bind_cfg,plan=public,models={},reason="no_valid_pairs"))
        print("[DONE] zero eligible pairs",flush=True)
        return
    aliases,slots=resolve(args.models,cand)
    print("[N1 RESOLVED]",canonical(aliases),flush=True)
    all_results={}
    runtime={}
    for key,slot in slots.items():
        cache=root/(key+"_private.json")
        binding=root/(key+"_binding.json")
        need(not cache.exists() or binding.is_file(),"orphan predictions")
        stamp=dict(plan=bind_cfg["plan"],model=slot,device=torch.cuda.get_device_name(0))
        bind(binding,stamp)
        results=read(cache) if cache.exists() else {}
        need(set(results)<=set(plan["jobs"]),"stale prediction")
        if results.keys()!=plan["jobs"].keys():
            need(not args.score_only,"incomplete cache")
            t=time.monotonic()
            model=cand.factory(slot["tag"],slot["step"])
            load=time.monotonic()-t
            try:results=predict(model,ac,plan,make_audio,cache,root,key,args.batch)
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
            save(root/(key+"_runtime.json"),dict(load_seconds=round(load,4),last_session_seconds=round(time.monotonic()-t,4)))
        if (root/(key+"_runtime.json")).exists():runtime[key]=read(root/(key+"_runtime.json"))
        all_results[key]=results
    report,diagnostics=summary(pairs,db,all_results,public)
    report.update(binding=bind_cfg,resolved=aliases,model_fingerprints={k:digest(v) for k,v in slots.items()},
                  prediction_hashes={k:ac.digest(root/(k+"_private.json")) for k in slots},runtime=runtime)
    for tag,values in all_results.items():
        report["models"][tag]["first_stop"]={k:p["first_stops"] for k,p in values.items() if p.get("first_stops")}
    save(root/"diagnostics_private.json",diagnostics)
    save(root/"summary.json",report)
    print("[DONE]",len(slots),len(pairs),flush=True)


def selftest():
    from types import SimpleNamespace as NS
    need(tokens("上午三点半")==tokens("上午03:30"),"clock")
    need(tokens("二十三个人，七千克。")==tokens("23人，7公斤。"),"measure")
    need(tokens("三点不对四点左右。")==[("3","点"),("4","点")],"repair")
    t=tokens("三点五分，十斤。")
    miss=classify(t,t[1:])
    add=classify(t,t+[("7","")])
    replace=classify(t,[("4","点")]+t[1:])
    order=classify(t,t[::-1],t[::-1])
    units=classify(t,[("3","个"),("5",""),("10","斤")])
    assert miss["net_omitted"]==1 and not miss["possible_replaced"]
    assert add["net_added"]==1 and add["ordered"]==1
    assert replace["possible_replaced"]==replace["one_slot_same_unit"]==1 and not replace["net_omitted"]
    assert order["same_bag_bad_order"]==order["opposite_exact"]==1 and not order["missing_raw"]
    assert units["unit_changed"]==units["unit_dropped"]==units["unit_kept"]==1
    assert units["exact"]==1 and units["all_units_and_values_exact"]==0
    assert not design([],20)[0]
    a=np.full(500,.2,dtype="float32");b=np.full(790,.4,dtype="float32")
    y,z=render("ABA",a,b,.16),render("AbA",a,b,.16)
    k=len(a)+round(SR*.16)
    assert len(y)==len(z) and np.array_equal(y[k:k+len(b)],b) and not np.count_nonzero(z[k:k+len(b)])
    assert np.array_equal(y[:k],z[:k]) and np.array_equal(y[k+len(b):],z[k+len(b):])
    rows=[]
    for i in range(55):
        ref=["买了%d斤苹果。","请给我%d元。","大概%d个人。","是%d号，不对是"%(i+260)+"%d号。","一共有%d辆车。","还差%d米。"][i%6]%(i+2)
        rows.append(dict(id="validation-"+str(i+1),ref=ref,group="magic",a=str(i),sec=2.))
    pairs,public=design(rows,20)
    assert len(pairs)==20 and design(rows[::-1],20)==(pairs,public)
    assert public["selected_clips"]==40 and public["max_audio_presentations"]==8
    assert len(design(rows[:3],20)[0])==1
    plan,make,db=prepare(rows,pairs,NS(read_audio=lambda q:np.full(2*SR,(int(q)+1)/150,dtype=np.float32)))
    actual={}
    for k,j in plan["jobs"].items():
        assert len(make(k))==j["samples"]
        text="".join(db[j[s]]["ref"] for s in j["seq"] if s.isupper())
        actual[k]=dict(hyp=text,status="ok")
    bad=dict(actual)
    for pair in pairs:
        key=pair["case"]+"_"
        bad[key+"ab"]=actual[key+"ba"]
        bad[key+"ba"]=actual[key+"ab"]
        bad[key+"aza"]=actual[key+"aba"]
        bad[key+"bab"]=dict(hyp="",status="timeout")
    stats,detail=summary(pairs,db,{"r02":bad,"R03_E0_10":actual},public)
    ideal=stats["models"]["R03_E0_10"]["all"]
    assert ideal["pairs"]["two_and_three_and_silence_exact"]==20
    assert ideal["pairs"]["middle_specific_both"]==20
    assert stats["models"]["r02"]["all"]["pairs"]["silence_any_phantom"]==20
    assert stats["models"]["r02"]["all"]["pairs"]["order_both_opposite"]==20
    assert stats["models"]["r02"]["all"]["conditions"]["repeat"]["non_ok"]==20
    assert stats["paired"]["R03_E0_10_minus_r02"]["all"]["order_both_ok_exact"]["delta"]==1
    assert "苹果" not in canonical(stats) and "validation-" not in canonical(stats)
    def checkpoint(tag,step):
        q={"latest":20,"best":0}.get(step)
        if q is None:q=int(step)
        return "",dict(step=q,sha256=tag+"_"+str(q))
    cand=NS(checkpoint=checkpoint,describe=lambda tag,step:dict(model=dict(adapter=checkpoint(tag,step)[1])))
    aliases,slots=resolve(["r02","release","E0@0","E1@0","R03_E0","R03_E0@20","F0@15","E1@20"],cand)
    assert set(slots)=={"r02","R03_E0_20","R03_E1_20","R03_F0_15"}
    assert aliases["R03_E0"]["reason"]=="best_zero_use_verified_latest" and aliases["E1@0"]["resolved"]=="r02"
    print("[N1 SELFTEST OK]",len(pairs),len(plan["jobs"]),len(batches(plan["jobs"],16)),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--pairs",type=int,default=20)
    ap.add_argument("--batch",type=int,default=16)
    ap.add_argument("--models",nargs="+",default=["v51","base","r02"])
    action=ap.add_mutually_exclusive_group()
    action.add_argument("--self-test",action="store_true")
    action.add_argument("--plan-only",action="store_true")
    action.add_argument("--score-only",action="store_true")
    args=ap.parse_args()
    if not __debug__:raise RuntimeError("optimized mode disabled")
    if args.self_test:return selftest()
    if not args.out:ap.error("--out required")
    run(args)


if __name__=="__main__":
    main()
