"""R03. Validation-only counterfactual insertion and repetition, no native gold claims."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gc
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
import soundfile as sf

# Local mock tests and remote project-root layouts both supported.
for folder in (Path.cwd(),Path(__file__).resolve().parents[2]/"03_子Agent研究成果"):
    if (folder/"R02_metrics.py").is_file() and str(folder) not in sys.path:
        sys.path.append(str(folder))
import R02_metrics as met

SR = 16000
STEP, EXTRA = 3600, 480
BASES = ("v51","release","vguard","base")
MODES = ("mid","pause","head","tail","twice","zero","edge")
FEATURES = ("neg","correction","approx","number","fact")
SEP = round(.12*SR)
SEED = 351914
ECHO = re.compile(r"(.)\1{5,}|(.{2,12}?)\2{3,}")
SAFE_GROUPS = {"magic","luyin","scene","yubao_sentence","yubao_vocabulary","ttrjs","douyin"}


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def digest(obj):
    return sha(canonical(obj).encode())


def write(path,obj):
    fd,t=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf8") as f:
            f.write(canonical(obj)+"\n")
        os.replace(t,path)
    finally:
        if os.path.exists(t):
            os.unlink(t)


def bind(path,obj):
    if path.exists():
        require(not path.is_symlink() and json.loads(path.read_text(encoding="utf8"))==obj,"changed binding: use a new directory")
    else:
        write(path,obj)


def filehash(p):
    return sha(Path(p).read_bytes())


def val_ids(items):
    require(isinstance(items,list) and len(items)>0,"nonempty validation IDs required")
    ans=[]
    for x in items:
        require(re.fullmatch(r"(?:validation-)?[1-9][0-9]{0,3}",str(x)),"expected validation ID")
        val=int(str(x).split("-")[-1])
        require(1<=val<=6234,"out-of-range validation ID")
        ans.append(f"validation-{val}")
    require(len(set(ans))==len(ans),"duplicate validation ID")
    return set(ans)


def roster(accept,args):
    dev=accept.roster("validation","dev",STEP,EXTRA)
    dev_ids=val_ids([r["id"] for r in dev])
    require(len(dev_ids)==487,"unexpected development roster")
    if not args.holdout_ids:
        require(not args.holdout_sha256,"ID list missing")
        return dev,{"scope":"dev","id_digest":digest(sorted(dev_ids))}
    p=args.holdout_ids
    require(p.suffix in (".ids",".json",".txt") and not p.is_symlink(),"holdout requires a local ID-only file")
    raw=p.read_bytes()
    require(args.holdout_sha256==sha(raw),"holdout digest mismatch")
    text=raw.decode("utf-8-sig").strip()
    ids=val_ids(json.loads(text) if text.startswith("[") else text.split())
    require(not ids&dev_ids,"development overlap")
    rows=[r for r in accept.roster("validation","all",STEP,EXTRA) if r["id"] in ids]
    require(ids=={r["id"] for r in rows} and len(ids)==len(rows),"incomplete holdout")
    return rows,{"scope":"holdout","id_digest":digest(sorted(ids)),"source_sha256":sha(raw)}


def features(raw):
    s=met.norm(raw)
    nums,facts=met.numbers(raw)
    return dict(neg=["neg"]*len(met.NEG.findall(s)),
                correction=["correction"]*len(met.CORR.findall(s)),
                approx=["approx"]*len(met.APPROX.findall(s)),
                number=nums,fact=facts)


def big(s):
    return {s[i:i+2] for i in range(len(s)-1)}


def design(rows,n,seed):
    # Assigned before decoding and identical across systems. No model votes here.
    rng=random.Random(seed)
    available=sorted([r for r in rows if r["group"] in SAFE_GROUPS and .85<=r["sec"]<=13
                      and 4<=len(met.norm(r["ref"]))<=65],key=lambda r:r["id"])
    rng.shuffle(available)
    pool={}
    for r in available:
        key=met.norm(r["ref"])
        pool.setdefault(key,r)
    bank=list(pool.values())
    refs={r["id"]:met.norm(r["ref"]) for r in bank}
    feats={r["id"]:features(r["ref"]) for r in bank}
    def group(r):
        f=feats[r["id"]]
        if f["correction"]:return "correction"
        if f["approx"]:return "approx"
        if f["number"]:return "number"
        if f["neg"]:return "neg"
        return "other"
    centers=[r for r in bank if r["sec"]<=7.5 and len(refs[r["id"]])<=38]
    sides=[r for r in centers if 1<=r["sec"]<=4.2 and 5<=len(refs[r["id"]])<=26]
    # Favor non-critical flanks, low lexical overlap and similar durations.
    strata=defaultdict(list)
    for r in centers:
        strata[group(r)].append(r)
    queue=[]
    while any(strata.values()):
        for name in ("correction","number","neg","approx","other","other"):
            if strata[name]:
                queue.append(strata[name].pop())
    used=set()
    triples=[]
    def affinity(r,others):
        i=r["id"]
        g=big(refs[i])
        return (int(any(feats[i].values())),sum(len(g&big(refs[j])) for j in others),
                abs(r["sec"]-2.7))
    used_sides=Counter()
    for r in queue:
        i=r["id"]
        if i in used:continue
        choice=[i]
        for _ in range(2):
            viable=[s for s in sides if s["id"] not in used and s["id"] not in choice
                    and all(len(big(refs[j])-big(refs[s["id"]]))>=2 and
                            len(big(refs[s["id"]])-big(refs[j]))>=2 for j in choice)]
            if not viable:break
            # Draw among clean matches instead of always selecting one source.
            best=sorted(viable,key=lambda s:affinity(s,choice))[:8]
            if best:
                pick=min(best,key=lambda s:used_sides[s["group"]]+rng.random())
                choice.append(pick["id"])
        if len(choice)!=3:continue
        m,l,t=choice
        if len(big(refs[m])-big(refs[l]+refs[t]))<2:continue
        triples.append(dict(case=f"g{len(triples)+1:03d}",L=l,M=m,R=t,stratum=group(r),source=r["group"]))
        used.update(choice)
        for j in choice[1:]:
            used_sides[next(z["group"] for z in sides if z["id"]==j)]+=1
        if len(triples)==n:break
    require(len(triples)==n,"too few distinct eligible clips: reduce --n before decoding")
    # Padding is real, intact extra validation utterances. Prefer long unused IDs.
    extra=[r["id"] for r in bank if r["id"] not in used]
    require(len(extra)>=3,"too few additional clips for edge condition")
    # Matched clips with different numeric sequences, reversed in a separate trial.
    numeric=[g for g in triples if feats[g["M"]]["number"]]
    pairs=[]
    while len(numeric)>=2:
        a=numeric.pop(0)
        left=feats[a["M"]]["number"]
        b=next((g for g in numeric if not set(left)&set(feats[g["M"]]["number"])),None)
        if b is not None:
            numeric.remove(b)
            pairs.append(dict(case="p%03d"%(len(pairs)+1),L=a["L"],M=a["M"],N=b["M"],R=a["R"]))
    return triples,extra,pairs


def prepare(rows,args,read_audio,bounds):
    triples,extra,pairs=design(rows,args.n,args.seed)
    db={r["id"]:r for r in rows}
    @lru_cache(maxsize=64)
    def wave(k):
        x=np.asarray(read_audio(db[k]["a"]),dtype=np.float32)
        require(x.ndim==1 and abs(len(x)/SR-db[k]["sec"])<.01 and np.isfinite(x).all(),"invalid validation waveform")
        return x
    jobs={}
    def add(label,sequence):
        # Integer entries are only exact counts of inserted digital silence.
        pos=0
        spans=[]
        for k in sequence:
            if type(k) is int:
                require(k>=0,"negative gap")
                pos+=k
            else:
                n=len(wave(k))
                spans.append([k,pos,pos+n])
                pos+=n
        require(label not in jobs and pos>0,"duplicate job")
        jobs[label]=dict(sequence=sequence,spans=spans,samples=pos)
    def make_audio(label):
        return np.concatenate([np.zeros(k,dtype="float32") if type(k) is int else wave(k)
                              for k in jobs[label]["sequence"]])
    for g in triples:
        l,m,r=g["L"],g["M"],g["R"]
        for k in (l,m,r):add(k,[k])
        for mode in MODES:
            key=g["case"]+"_"+mode
            if mode=="zero":
                add(key,[l,2*SEP+len(wave(m)),r])
                continue
            if mode=="edge":
                # Place the physical midpoint of M at exactly 25 s. No samples discarded.
                budget=25*SR-len(wave(m))//2-len(wave(l))-SEP
                prefix=[]
                ranked=sorted(extra,key=lambda k:-db[k]["sec"])
                for k in ranked:
                    if round(db[k]["sec"]*SR)+SEP>budget:continue
                    cost=len(wave(k))+SEP
                    if cost<=budget:
                        prefix.extend([k,SEP]);budget-=cost
                    if budget<SR:break
                g["prefix"]=prefix[::2]
                g["lead_silence_samples"]=budget
                add(key,[budget]+prefix+[l,SEP,m,SEP,r])
                a,b=next((a,b) for k,a,b in jobs[key]["spans"] if k==m)
                require(a+(b-a)//2==25*SR,"misplaced boundary trial")
                cuts=list(bounds(make_audio(key),pauses=False))
                g["cuts"]=[[int(i),int(j),bool(c)] for i,j,c in cuts]
                g["crosses_actual"]=any(a<j<b for _,j,_ in cuts[:-1])
                continue
            seq=dict(mid=[l,m,r],head=[m,l,r],tail=[l,r,m],twice=[l,m,m,r],pause=[l,m,r])[mode]
            gap=round(1.25*SR) if mode=="pause" else SEP
            add(key,[item for i,k in enumerate(seq) for item in ([gap,k] if i else [k])])
    for p in pairs:
        l,m,n,r=p["L"],p["M"],p["N"],p["R"]
        add(p["case"]+"_mn",[l,SEP,m,SEP,n,SEP,r])
        add(p["case"]+"_nm",[l,SEP,n,SEP,m,SEP,r])
    chosen=sorted({k for j in jobs.values() for k,_,_ in j["spans"]})
    clips={k:dict(group=db[k]["group"],ref=db[k]["ref"],sha_f32=sha(wave(k).tobytes())) for k in chosen}
    return dict(triples=triples,pairs=pairs,jobs=jobs,clips=clips),make_audio


def search(s,h,unique):
    """Fitting unit edit distance to any contiguous substring, with a private bigram.
    Return earliest qualifying end and max score. No output can count twice.
    """
    n=len(s)
    if not h or not s:return None,0.0
    prev=list(range(n+1))
    starts=[0]*(n+1)
    earliest=None
    peak=0.
    for j,c in enumerate(h,1):
        row=[0]*(n+1)
        origins=[j]*(n+1)
        for i,x in enumerate(s,1):
            val=prev[i-1]+int(x!=c)
            src=starts[i-1]
            if row[i-1]+1<val:val,src=row[i-1]+1,origins[i-1]
            if prev[i]+1<val:val,src=prev[i]+1,starts[i]
            row[i],origins[i]=val,src
        prev,starts=row,origins
        if row[n]<n and unique&big(h[origins[n]:j]):
            peak=max(peak,1-row[n]/n)
            if earliest is None and row[n]*5<=2*n:earliest=j
    return earliest,peak


def matching(anchors,h):
    s=anchors["M"]
    uniq={k:big(v)-big("".join(x for p,x in anchors.items() if p!=k)) for k,v in anchors.items()}
    possible={k:4<=len(v)<=80 and len(uniq[k])>=2 and not ECHO.search(v) for k,v in anchors.items()}
    @lru_cache(None)
    def hit(k,pos):
        if not possible[k]:return None,0.
        end,sim=search(anchors[k],h[pos:],uniq[k])
        return end+pos if end is not None else None,sim
    def ordered(seq):
        if not all(possible[k] for k in seq):return None
        pos=0
        for k in seq:
            pos,_=hit(k,pos)
            if pos is None:return 0
        return 1
    return ordered,round(hit("M",0)[1],5) if possible["M"] else None


def event_vector(raw,wanted,confounds,copies):
    # Match ordered event multiplicity, never count an isolated occurrence twice.
    target=features(wanted)
    others=[features(x) for x in confounds]
    observed=features(raw)
    out={}
    for k in FEATURES:
        need=target[k]*copies
        if not need or any(set(v[k])&set(need) for v in others):out[k]=None
        else:out[k]=int(met.lcs_size(need,observed[k])==len(need))
    return out


def evaluate(plan,preds):
    refs={k:r["ref"] for k,r in plan["clips"].items()}
    observed={k:r["hyp"] for k,r in preds.items()}
    table={}
    trial={}
    for g in plan["triples"]:
        c=g["case"]
        out={}
        table[c]=out
        l,m,r=g["L"],g["M"],g["R"]
        def key(mode):return m if mode=="solo" else c+"_"+mode
        ordered_seq=dict(solo="M",mid="LMR",pause="LMR",edge="LMR",head="MLR",tail="LRM",twice="LMMR",zero="LR")
        trial[c]={}
        for mode in ("solo",)+MODES:
            k=key(mode)
            raw=observed[k]
            out["ok."+mode]=int(preds[k]["status"]=="ok")
            out["warn."+mode]=int(bool(met.MARK.search(raw)))
            out["pause_used."+mode]=int(preds[k].get("used_parts",False))
            out["chars."+mode]=len(met.norm(raw))
            trial[c][mode]=dict(job=k)
        for basis,anchors in (("ref",refs),("self",observed)):
            label={z:met.norm(anchors[g[z]]) for z in "LMR"}
            if basis=="self":
                for z in "LMR":
                    if preds[g[z]]["status"]!="ok":label[z]=""
            for mode in ("solo",)+MODES:
                hyp=met.norm(observed[key(mode)])
                ordered,peak=matching(label,hyp)
                once=ordered("M")
                twice=ordered("MM")
                want=2 if mode=="twice" else 1
                target=twice if want==2 else once
                literal=int(hyp.count(label["M"])>=want) if once is not None else None
                if mode=="solo":
                    valid=once==1 and preds[m]["status"]=="ok"
                    out[basis+".solo_support"]=int(valid)
                trial[c][mode][basis]=dict(peak=peak,one=once,two=twice,literal=literal)
                if basis=="ref":out["ref.raw_hit."+mode]=target
                if mode=="solo":continue
                out[basis+".hit."+mode]=target if valid else None
                out[basis+".literal."+mode]=literal if valid else None
                out[basis+".chain."+mode]=ordered(ordered_seq[mode]) if valid else None
                out[basis+".end_to_end."+mode]=int(valid and bool(target))
                if mode=="twice":out[basis+".at_least_one.twice"]=once if valid else None
                if mode=="mid":out[basis+".false_double.mid"]=twice if valid else None
                if mode=="edge":
                    kind="cut_inside" if g["crosses_actual"] else "cut_outside"
                    out[basis+"."+kind+".edge"]=target if valid else None
            def combine(keys):
                vals=[out[basis+"."+k] for k in keys]
                return int(all(vals)) if None not in vals else None
            out[basis+".order_both"]=combine(["chain.head","chain.tail"])
            out[basis+".both_gaps"]=combine(["hit.mid","hit.pause"])
            out[basis+".specific"]=int(out[basis+".hit.mid"] and not out[basis+".hit.zero"]) if valid else None
            out[basis+".count_correct"]=int(out[basis+".specific"] and out[basis+".hit.twice"] and not out[basis+".false_double.mid"]) if valid else None
            out[basis+".gap_delta"]=out[basis+".hit.pause"]-out[basis+".hit.mid"] if valid else None
        # Reference events, conditioned on successful isolated lexical reproduction.
        # Exclude ambiguous flank evidence even if it occurs only in a model's solo decoding.
        conf=[refs[l],refs[r],observed[l],observed[r]]
        iso=event_vector(observed[m],refs[m],conf,1)
        for feat,value in iso.items():out["event."+feat+".solo"]=value
        for mode in MODES:
            clutter=conf+([refs[k] for k in g["prefix"]] if mode=="edge" else [])
            vec=event_vector(observed[key(mode)],refs[m],clutter,2 if mode=="twice" else 1)
            for feat,value in vec.items():
                out["event."+feat+"."+mode]=value if iso[feat]==1 and preds[m]["status"]=="ok" else None
    for p in plan["pairs"]:
        c=p["case"]
        ids=[p["M"],p["N"]]
        nums=[features(refs[k])["number"] for k in ids]
        clean=all(event_vector(observed[k],refs[k],[],1)["number"]==1 and preds[k]["status"]=="ok" for k in ids)
        clean=clean and not any(set(features(src[p[f]])["number"])&set(nums[0]+nums[1]) for f in "LR" for src in (refs,observed))
        vals={}
        for mode,a,b in (("mn",0,1),("nm",1,0)):
            want=nums[a]+nums[b]
            hyp=features(observed[c+"_"+mode])["number"]
            vals[mode]=int(hyp==want)
        table[c]={"pair.support":int(clean),"pair.numeric_both":int(all(vals.values())) if clean else None,
                  "pair.numeric_raw_both":int(all(vals.values()))}
        trial[c]=vals
    return table,trial


def mean(vals):
    return round(sum(vals)/len(vals),6) if vals else None


def aggregate(table,keys=None,small=False):
    keys=list(table) if keys is None else keys
    out={}
    for name in sorted(set().union(*(table[k] for k in keys))):
        if small and not re.fullmatch(r"(ref|self)\.(solo_support|hit\.(mid|twice|edge|zero|pause)|specific|count_correct|order_both)",name):
            continue
        vals=[table[k].get(name) for k in keys if table[k].get(name) is not None]
        out[name]=dict(n=len(vals),sum=sum(vals),mean=mean(vals))
    return out


def contrast(new,old,boot,seed):
    require(new.keys()==old.keys(),"unpaired cases")
    result={}
    for name in sorted(set().union(*(new[k] for k in new))):
        if not (re.fullmatch(r"(ref|self)\.(solo_support|hit\..+|chain\..+|specific|count_correct|order_both|both_gaps|gap_delta|false_double\.mid)",name)
                or re.fullmatch(r"event\..+\.(mid|twice|pause|edge)",name) or name.startswith("pair.")):continue
        pairs=[(new[k][name],old[k][name]) for k in sorted(new)
               if new[k].get(name) is not None and old[k].get(name) is not None]
        delta=[a-b for a,b in pairs]
        ci=None
        if len(delta)>=2 and boot>0 and any(delta):
            rng=random.Random(seed)
            draws=sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(boot))
            ci=[met.percentile(draws,.025),met.percentile(draws,.975)]
        if len(delta)>=2 and boot>0 and not any(delta):ci=[0.,0.]
        result[name]=dict(n=len(pairs),first=mean([a for a,b in pairs]),second=mean([b for a,b in pairs]),
                          delta=mean(delta),higher=sum(d>0 for d in delta),lower=sum(d<0 for d in delta),ci95=ci)
    return result


def summarize(plan,predictions,args):
    tables={}
    details={}
    summary={"n":len(plan["triples"]),"pairs":len(plan["pairs"]),"jobs":len(plan["jobs"]),
             "strata":dict(Counter(g["stratum"] for g in plan["triples"])),
             "sources":dict(Counter(g["source"] for g in plan["triples"])),
             "crosses_actual":sum(g["crosses_actual"] for g in plan["triples"]),
             "max_lead_silence":max(g["lead_silence_samples"] for g in plan["triples"])/SR,
             "models":{},"paired":{},"boot":args.boot,"seed":args.seed}
    for tag,preds in predictions.items():
        require(preds.keys()==plan["jobs"].keys(),"missing outputs")
        t,d=evaluate(plan,preds)
        tables[tag]=t
        details[tag]=dict(scores=t,trials=d)
        item=dict(metrics=aggregate(t),subsets={},status=dict(Counter(x["status"] for x in preds.values())),
                  batch_sizes=dict(Counter(x.get("batch_size",1) for x in preds.values())))
        for field in ("source","stratum"):
            parts=defaultdict(list)
            for g in plan["triples"]:parts[g[field]].append(g["case"])
            item["subsets"][field]={name:aggregate(t,keys,True) for name,keys in parts.items()}
        summary["models"][tag]=item
    tags=list(tables)
    for i,tag in enumerate(tags):
        for other in tags[:i]:
            summary["paired"][tag+"_minus_"+other]=contrast(tables[tag],tables[other],args.boot,args.seed)
    return summary,details


def blind(plan,predictions,seed):
    # Per-job permutations; reviewers receive no raw labels, no expected sequence,
    # no source IDs, no system names. IDs are opaque, not security boundaries.
    rng=random.Random(seed+79)
    cases=list(plan["jobs"])
    rng.shuffle(cases)
    private_key={}
    trials=[]
    for i,k in enumerate(cases):
        tags=sorted(predictions)
        rng.shuffle(tags)
        code="t%05d"%(i+1)
        private_key[code]=dict(job=k,systems=tags)
        trials.append(dict(code=code,outputs=[predictions[t][k]["hyp"] for t in tags]))
    return trials,private_key


def factories(items,models):
    out={}
    for item in items:
        match=re.fullmatch(r"([A-Za-z][A-Za-z0-9_]*)=([A-Za-z_][\w.]*)[:]([A-Za-z_]\w*)",item)
        require(match,"factory syntax: TAG=module:function")
        tag,module,method=match.groups()
        require(tag not in BASES and tag in models and tag not in out,"bad factory tag")
        fn=getattr(importlib.import_module(module),method)
        require(callable(fn),"invalid factory")
        out[tag]=fn
    require(not set(models)-set(BASES)-set(out),"no factory for this tag")
    return out


def load_model(accept,tag,custom):
    if tag in BASES:return accept.make(tag,STEP,EXTRA)
    fn=custom[tag]
    try:inspect.signature(fn).bind()
    except TypeError:
        inspect.signature(fn).bind(tag,STEP,EXTRA)
        obj=fn(tag,STEP,EXTRA)
    else:obj=fn()
    require(isinstance(obj,accept.Engine),"external factory must return an accept.Engine subclass")
    return obj


def execute(accept,model,tag,plan,make_audio,args,cache):
    # Audio is rendered locally on the evaluation machine, never overwriting sources.
    import torch
    jobs=plan["jobs"]
    pred=json.loads(cache.read_text(encoding="utf8")) if cache.exists() else {}
    require(pred.keys()<=jobs.keys(),"stale job ID")
    rng=random.Random(args.seed+11)
    todo=list(jobs)
    rng.shuffle(todo)
    if args.batch>1:todo.sort(key=lambda k:jobs[k]["samples"])
    blocks=[]
    for k in todo:
        if not blocks or len(blocks[-1])>=args.batch or jobs[k]["samples"]>30*SR:
            blocks.append([])
        blocks[-1].append(k)
    start=time.monotonic()
    logged=-60.
    with tempfile.TemporaryDirectory(prefix=".render_",dir=args.out) as tmp:
        def decode(keys):
            rows=[]
            for i,k in enumerate(keys):
                path=Path(tmp)/(str(i)+".wav")
                sf.write(path,make_audio(k),SR,subtype="FLOAT")
                # Only a path goes to the model; no labels or ordering hints.
                rows.append(dict(a=str(path)))
            t=time.monotonic()
            ys=accept.runbatch(model,rows)
            torch.cuda.synchronize()
            return ys,round(time.monotonic()-t,5)
        if len(pred)<len(jobs):
            decode([plan["triples"][0]["L"]])
        for keys in blocks:
            if all(k in pred for k in keys):continue
            require(not any(k in pred for k in keys),"partial evaluation block")
            ys,dt=decode(keys)
            for k,y in zip(keys,ys,strict=True):
                require(isinstance(y["hyp"],str) and isinstance(y["status"],str),"unexpected engine response")
                ps=y.get("pieces",[y])
                pred[k]=dict(hyp=y["hyp"],status=y["status"],tokens=int(y.get("tokens",0)),
                         batch_wall=dt,batch_size=len(keys),parts=len(ps),
                         used_parts=any(bool(z.get("used_parts")) for z in ps),
                         pause_check=sum(int(z.get("pause_check",0)) for z in ps))
            write(cache,pred)
            now=time.monotonic()
            if now-logged>15 or len(pred)==len(jobs):
                print("[R03]",tag,len(pred),len(jobs),round(now-start,1),flush=True)
                write(args.out/"progress.json",dict(tag=tag,step=len(pred),total=len(jobs),ts=time.time()))
                logged=now
    return pred


def run(args):
    os.umask(0o077)
    import accept
    require(args.n>=1 and 1<=args.batch<=16 and args.boot>=0,"invalid limits")
    require(len(set(args.models))==len(args.models),"duplicate model tags")
    require(all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}",t) for t in args.models),"invalid tag")
    require(not args.out.is_symlink(),"refusing symlink output")
    if args.out.exists() and not (args.out/"binding.json").exists():
        require(not list(args.out.iterdir()),"output directory must be empty or an existing retention run")
    args.out.mkdir(parents=True,exist_ok=True,mode=0o700)
    rows,scope=roster(accept,args)
    plan,make_audio=prepare(rows,args,accept.read_audio,accept.bounds)
    cfg=dict(scope=scope,n=args.n,seed=args.seed,batch=args.batch,step=STEP,extra=EXTRA,
             script=filehash(__file__),metrics=filehash(met.__file__),accept=filehash(accept.__file__),
             engine=filehash(inspect.getsourcefile(accept.Engine)),plan=digest(plan))
    if Path("policy.json").is_file():cfg["policy"]=filehash("policy.json")
    bind(args.out/"binding.json",cfg)
    bind(args.out/"plan_private.json",plan)
    print("[DESIGN]",scope["scope"],len(rows),len(plan["triples"]),len(plan["pairs"]),len(plan["jobs"]),
           dict(Counter(g["stratum"] for g in plan["triples"])),cfg["plan"],flush=True)
    if args.plan_only:return
    custom=factories(args.factory,args.models)
    predictions={}
    for tag in args.models:
        cache=args.out/(tag+"_private.json")
        stamp=dict(tag=tag,plan=cfg["plan"])
        if tag in custom:
            fn=custom[tag]
            stamp.update(factory=fn.__module__+":"+fn.__name__,source=filehash(inspect.getsourcefile(fn)))
        elif tag=="release":
            stamp["release"]=filehash(accept.DEP/"MODEL.json")
            stamp["policy"]=filehash(accept.DEP/"policy.json")
        if cache.exists():
            require((args.out/(tag+"_binding.json")).is_file(),"unbound prediction file")
        bind(args.out/(tag+"_binding.json"),stamp)
        if cache.exists():
            prev=json.loads(cache.read_text(encoding="utf8"))
            if prev.keys()==plan["jobs"].keys():
                predictions[tag]=prev
                print("[REUSED]",tag,len(prev),flush=True)
                continue
        if args.score_only:raise RuntimeError("missing complete predictions")
        model=load_model(accept,tag,custom)
        try:
            predictions[tag]=execute(accept,model,tag,plan,make_audio,args,cache)
        finally:
            del model
            gc.collect()
            accept.torch.cuda.empty_cache()
    summary,details=summarize(plan,predictions,args)
    summary["binding"]=cfg
    summary["prediction_sha256"]={tag:filehash(args.out/(tag+"_private.json")) for tag in args.models}
    trials,key=blind(plan,predictions,args.seed)
    write(args.out/"details_private.json",details)
    write(args.out/"blind_private.json",trials)
    write(args.out/"key_private.json",key)
    write(args.out/"summary.json",summary)
    print("[DONE]",len(predictions),len(plan["jobs"]),flush=True)


def selftest():
    # No corpus, network, model, GPU, or disk writes. Generated stand-ins only.
    from types import SimpleNamespace
    args=SimpleNamespace(n=12,seed=SEED,boot=30)
    rows=[]
    clips={}
    marks=["不对四点左右","没有收到通知","大概八点出发","十五个人到场","三公斤苹果","周末公园散步"]
    for i in range(132):
        k=f"validation-{i+1}"
        sec=(1.7+(i%21)/10) if i<112 else (8+i%5)
        prefix="".join(chr(0x7000+i*4+j) for j in range(4))
        ref=prefix+(marks[i%6] if i<48 else "天气晴朗")
        rows.append(dict(id=k,group=("magic","scene")[i%2],sec=sec,a=k,ref=ref))
        clips[k]=np.full(round(sec*SR),(i+1)/300.,dtype="float32")
    def cuts(x,pauses):
        if len(x)<=25*SR:return [(0,len(x),False)]
        return [(0,25*SR,True),(25*SR,len(x),False)]
    plan,wave=prepare(rows,args,clips.__getitem__,cuts)
    assert digest(plan)==digest(prepare(rows,args,clips.__getitem__,cuts)[0])
    refs={k:r["ref"] for k,r in plan["clips"].items()}
    assert len(plan["pairs"])>0 and len(plan["jobs"])==10*args.n+2*len(plan["pairs"])
    pred={}
    for k,job in plan["jobs"].items():
        x=wave(k)
        assert len(x)==job["samples"]
        for u,a,b in job["spans"]:assert np.array_equal(x[a:b],clips[u])
        pred[k]=dict(hyp="".join(refs[u] for u,_,_ in job["spans"]),status="ok")
    damaged=dict(pred)
    for g in plan["triples"]:
        c=g["case"]
        assert g["crosses_actual"]
        assert len(wave(c+"_mid"))==len(wave(c+"_zero"))
        damaged[c+"_mid"]=pred[c+"_zero"]
        damaged[c+"_twice"]=pred[c+"_mid"]
        damaged[c+"_zero"]=pred[c+"_mid"]
        damaged[c+"_head"]=pred[c+"_tail"]
    for p in plan["pairs"]:
        c=p["case"]
        damaged[c+"_nm"]=pred[c+"_mn"]
    summary,details=summarize(plan,{"perfect":pred,"damaged":damaged},args)
    perfect=summary["models"]["perfect"]["metrics"]
    bad=summary["models"]["damaged"]["metrics"]
    for key in ("self.hit.mid","ref.hit.mid","self.hit.twice","ref.order_both","self.count_correct",
                "ref.specific","ref.hit.edge","pair.numeric_raw_both"):
        assert perfect[key]["mean"]==1,(key,perfect[key])
        if key!="ref.hit.edge":assert bad[key]["mean"]==0,(key,bad[key])
    assert perfect["ref.hit.zero"]["mean"]==0
    assert bad["self.at_least_one.twice"]["mean"]==1
    assert perfect["event.neg.mid"]["mean"]==1 and bad["event.neg.mid"]["mean"]==0
    assert perfect["event.number.twice"]["mean"]==1 and bad["event.number.twice"]["mean"]==0
    assert summary["paired"]["damaged_minus_perfect"]["ref.hit.mid"]["ci95"]==[-1.,-1.]
    first=plan["triples"][0]
    changed=dict(pred)
    changed[first["M"]]=dict(hyp="[听不清]",status="timeout")
    tested=evaluate(plan,changed)[0][first["case"]]
    assert tested["ref.hit.mid"] is None and tested["self.solo_support"]==0
    assert tested["ref.end_to_end.mid"]==0
    assert not any(x in canonical(summary) for x in marks)
    assert blind(plan,{"x":pred,"y":damaged},args.seed)==blind(plan,{"x":pred,"y":damaged},args.seed)
    for ids in (["other-4"],[0],[1,"validation-1"],[6235]):
        try:val_ids(ids)
        except ValueError:continue
        raise AssertionError("invalid ID accepted")
    print("[SELFTEST OK]",args.n,len(plan["pairs"]),len(plan["jobs"]),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    p.add_argument("--models",nargs="+",default=["v51","release"])
    p.add_argument("--factory",action="append",default=[])
    p.add_argument("--n",type=int,default=24)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--boot",type=int,default=1000)
    p.add_argument("--holdout-ids",type=Path)
    p.add_argument("--holdout-sha256")
    actions=p.add_mutually_exclusive_group()
    actions.add_argument("--plan-only",action="store_true")
    actions.add_argument("--score-only",action="store_true")
    actions.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if not __debug__:raise RuntimeError("optimized mode disabled")
    if a.self_test:return selftest()
    if not a.out:p.error("--out required")
    run(a)


if __name__=="__main__":
    main()
