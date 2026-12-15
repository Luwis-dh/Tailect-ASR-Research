"""R03 locked validation uncertainty. Only synthetic data in --self-test.
Reads four complete prediction files only after freeze/partition verification.
No model, corpus-reader, training or generation imports.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

if __name__=="__main__":
    for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[var]="1"
import numpy as np

here=Path(__file__).resolve()
for folder in (Path.cwd(),here.parents[2]/"03_子Agent研究成果"):
    if (folder/"R02_metrics.py").is_file() and str(folder) not in sys.path:
        sys.path.append(str(folder))
import R02_metrics as met

PROTOCOL="R03_LOCK_V1"
SEED,B=121403,5000
PARTITION="34281230794cf27fba5539697b3a79841a32a74d5f0f2d0b858f5dc3e0bca37b"
VALIDATION="0969e71bf800946bea6154ad16edd5dfc49d3907d5bc2d6864c12ece53771bb1"
LOCK="e38d83816001843ff308d4ee4c32b2e17f5c937efaf33277f2eae7eb71c1fb2b"
TAGS=("v51","base","r02","new")
PAIRS=tuple("new_minus_"+t for t in TAGS[:-1])
SCOPES=("lock","clean","strict","known","unknown","train_seen","train_unseen","candidate_seen","candidate_unseen")
RATES={**met.RATES,**{name:(name,"n") for name in
       ("output_empty","at_risk","unmarked_risk","marked_exact_ok","added_event","abnormal_or_blank")}}
NAMES=tuple(RATES)
D=len(NAMES)
FOCUS=("cer","del","ins","drop6","blank","sentence","neg","correction","approx","number","fact",
       "echo","added_event","unmarked_risk","marked_exact_ok","failed")
DRAWS_CHUNK=160


def need(value,why):
    if not value:raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def filehash(p):
    with Path(p).open("rb") as f:
        d=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b""):d.update(b)
        return d.hexdigest()


def fingerprint(v):
    return type(v) is str and bool(re.fullmatch("[0-9a-f]{64}",v))


def frozen(data,expected,script_hash,metrics_hash):
    need(fingerprint(expected) and sha(data)==expected,"freeze SHA-256 mismatch")
    root=json.loads(data.decode("utf-8-sig"))
    cfg=root.get("uncertainty")
    need(type(cfg) is dict and cfg.get("protocol")==PROTOCOL and cfg.get("scope")=="lock","missing lock authorization")
    need(cfg.get("script_sha256")==script_hash and cfg.get("metrics_sha256")==metrics_hash,
         "statistics implementation differs from frozen fingerprints")
    need(cfg.get("partition_sha256")==PARTITION,"wrong partition fingerprint")
    models=cfg.get("models")
    need(type(models) is dict and set(models)==set(TAGS) and all(fingerprint(v) for v in models.values()),
         "four frozen system digests required")
    if "seed" in cfg:need(cfg["seed"]==SEED,"wrong seed")
    if "boot" in cfg:need(cfg["boot"]==B,"wrong resampling count")
    return dict(protocol=PROTOCOL,scope="lock",partition_sha256=PARTITION,models=models,script_sha256=script_hash,
                metrics_sha256=metrics_hash,freeze_sha256=expected)


def partition(folder):
    p=folder/"summary.json"
    data=p.read_bytes()
    need(sha(data)==PARTITION,"partition summary changed")
    summary=json.loads(data)
    need(summary["validation_sha256"]==VALIDATION and summary["files"]["lock.ids"]==LOCK,
         "wrong validation lineage")
    parts={}
    metadata=None
    for name,expected in summary["files"].items():
        f=folder/name
        raw=f.read_bytes()
        need(sha(raw)==expected,"partition member changed")
        if name=="lock_clusters.json":metadata=json.loads(raw)
        else:
            vals=list(map(int,raw.split()))
            need(sorted(set(vals))==vals and len(vals)==summary["partitions"][f.stem]["n"],"partition row mismatch")
            parts[f.stem]=set(vals)
    entire=set(range(1,6235))
    need(parts["used"]|parts["dev2"]|parts["lock"]==entire and
         sum(len(parts[k]) for k in ("used","dev2","lock"))==6234 and parts["dev1"]<=parts["used"],
         "partition coverage")
    need(parts["lock_strict"]<=parts["lock_clean"]<=parts["lock"],"invalid nested subsets")
    need([r[0] for r in metadata]==sorted(parts["lock"]) and len(metadata)==4284,"cluster row mismatch")
    need(Counter(r[1] for r in metadata)==summary["partitions"]["lock"]["sources"],"source mismatch")
    need(sum(r[4] for r in metadata)==3796 and len({r[2] for r in metadata if r[4]})==240,"identity mismatch")
    need(all(r[4] and not r[5] and r[1]=="magic" for r in metadata if r[0] in parts["lock_strict"]),"strict check")
    return metadata,parts


def read_outputs(paths,metadata):
    # Do not create an ID union/intersection. Require every frozen row in every file.
    expected={"validation-"+str(r[0]):r[1] for r in metadata}
    hashes={}
    rows={}
    audio={}
    for tag in TAGS:
        p=paths[tag]
        hashes[tag]=filehash(p)
        table=met.read_file(p)
        need(table.keys()==expected.keys() and all(table[k]["group"]==g for k,g in expected.items()),
             "prediction set is not exactly the locked validation set")
        fields=defaultdict(dict)
        with p.open("r",encoding="utf-8-sig") as stream:
            for line in stream:
                r=json.loads(line)
                for field in ("a","audio","audio_sha256","pcm_sha256"):
                    if field not in r:continue
                    v=r[field]
                    need(type(v) is str and v and (not field.endswith("sha256") or fingerprint(v)),
                         "invalid optional audio identifier")
                    fields[field][r["id"]]=sha(v.encode())
        for f,d in fields.items():need(d.keys()==expected.keys(),"partial optional audio metadata")
        if tag==TAGS[0]:audio=dict(fields)
        else:need(audio==dict(fields),"audio identifiers are missing or disagree across systems")
        need(filehash(p)==hashes[tag],"prediction file changed during read")
        rows[tag]=table
    met.check_pairs(rows)
    need(all(rows["base"][k]["sec"]<=30.001 for k in expected),"invalid short-validation duration")
    return rows,hashes,sorted(audio)


def compute(r):
    v=met.score(r)
    added=any(v[k+"_extra"] for k in ("number","fact","neg","approx","correction"))
    risk=bool(added or any(v[k] for k in ("failed","blank","half","drop6","sentence_miss","clause_miss",
                     "neg_miss","correction_miss","approx_miss","number_miss","fact_miss","echo","speech_on_empty")))
    exact_ok=v["errors"]==0 and not v["failed"]
    v.update(output_empty=int(v["hyp_chars"]==0),at_risk=int(risk),unmarked_risk=int(risk and not v["uncertain"]),
             marked_exact_ok=int(exact_ok and v["uncertain"]),added_event=int(added),
             abnormal_or_blank=int(bool(v["blank"] or v["failed"])),exact_ok=int(exact_ok),
             marked_risk=int(risk and v["uncertain"]),marked_mismatch=int(v["errors"]>0 and v["uncertain"]))
    return v


def assembled(metadata,parts,rows):
    data=[]
    for i,source,sp,txt,known,seen in metadata:
        k="validation-"+str(i)
        data.append(dict(id=k,source=source,speaker=sp if known else None,text=txt,
            train_seen=seen,candidate_seen=rows["new"][k]["seen"],
            clean=i in parts["lock_clean"],strict=i in parts["lock_strict"]))
    scores={tag:[compute(rows[tag][r["id"]]) for r in data] for tag in TAGS}
    fields=tuple(scores[TAGS[0]][0].keys())
    all_values=np.array([[[v[k] for k in fields] for tag in TAGS for v in (scores[tag][i],)]
                         for i in range(len(data))],dtype=np.int64)
    numer=all_values[:,:,[fields.index(a) for a,b in RATES.values()]]
    denom=all_values[:,:,[fields.index(b) for a,b in RATES.values()]]
    need(np.all(denom==denom[:,:1,:]),"model-dependent denominator in paired metric")
    # n_rows x (D denominator, three D numerators of paired changes).
    change=numer[:,3:4,:]-numer[:,:3,:]
    joint=np.concatenate([denom[:,:1,:],change],axis=1).reshape(len(data),4*D)
    return data,fields,all_values,joint


def scope_indices(data):
    out=defaultdict(list)
    for i,r in enumerate(data):
        out["lock"].append(i)
        for label in ("clean","strict"):
            if r[label]:out[label].append(i)
        out["known" if r["speaker"] is not None else "unknown"].append(i)
        for name in ("train","candidate"):
            out[name+("_seen" if r[name+"_seen"] else "_unseen")].append(i)
    return {k:np.array(out[k],dtype=int) for k in SCOPES}


def proportion(a,b):
    return round(float(a/b),8) if b else None


def rounded(x):
    return round(float(x),8) if np.isfinite(x) else None


def profile(items):
    tagged=[z["speaker"] for z in items if z["speaker"] is not None]
    return dict(n=len(items),known=len(tagged),unknown=len(items)-len(tagged),known_clusters=len(set(tagged)),
                text_clusters=len({r["text"] for r in items}),train_seen=sum(r["train_seen"] for r in items),
                candidate_seen=sum(r["candidate_seen"] for r in items),
                seen_disagreement=sum(r["train_seen"]!=r["candidate_seen"] for r in items))


def model_stats(rows,keys,fields,values,detail):
    c={key:int(v) for key,v in zip(fields,values.sum(axis=0))}
    rates={name:proportion(c[num],c[den]) for name,(num,den) in RATES.items()}
    warning=dict(marked=c["uncertain"],risk=c["at_risk"],marked_and_risk=c["marked_risk"],
                 exact_ok=c["exact_ok"],marked_exact_ok=c["marked_exact_ok"],
                 risk_flagged_fraction=proportion(c["marked_risk"],c["at_risk"]),
                 risk_among_flags=proportion(c["marked_risk"],c["uncertain"]),
                 flagged_among_exact_ok=proportion(c["marked_exact_ok"],c["exact_ok"]),
                 exact_ok_among_flags=proportion(c["marked_exact_ok"],c["uncertain"]))
    singles=[k for k in keys if rows[k]["mode"]=="single"]
    status=dict(Counter(rows[k]["status"] for k in keys))
    latency=met.latency(singles,rows,detail=detail) if singles else {}
    return dict(counts=c,rates=rates,warning=warning,status=status,single_n=len(singles),
                batch_n=len(keys)-len(singles),single_latency=latency.get("single"))


def paired_points(joint,flags):
    y=joint.reshape(len(joint),4,D)
    den=y[:,0,:]
    out={}
    for j,pair in enumerate(PAIRS):
        d=y[:,j+1,:]
        out[pair]={}
        for k,name in enumerate(NAMES):
            active=den[:,k]>0
            a=d[:,k]
            out[pair][name]=dict(delta=proportion(a.sum(),den[:,k].sum()),denominator=int(den[:,k].sum()),
                eligible_rows=int(active.sum()),lower_rows=int((a<0).sum()),higher_rows=int((a>0).sum()),
                tied_rows=int((a==0).sum()),no_denominator_rows=int((~active).sum()),
                either_marked_rows=int((flags[:,j]|flags[:,3]).sum()),intervals={})
    return out


def table(items,fields,values,joint,rows,detail=False):
    keys=[z["id"] for z in items]
    return dict(**profile(items),models={tag:model_stats(rows[tag],keys,fields,values[:,i],detail)
               for i,tag in enumerate(TAGS)},paired=paired_points(joint,values[:,:,fields.index("uncertain")].astype(bool)))


def equal_source(sources,all_sources):
    models={tag:dict(rates={}) for tag in TAGS}
    paired={pair:{} for pair in PAIRS}
    support={}
    for name in NAMES:
        groups=[s for s,g in sources.items() if g["models"]["new"]["rates"][name] is not None]
        support[name]=dict(covered=groups,missing=sorted(set(all_sources)-set(groups)))
        for tag in TAGS:
            values=[sources[s]["models"][tag]["rates"][name] for s in groups]
            models[tag]["rates"][name]=proportion(sum(values),len(values))
        for j,pair in enumerate(PAIRS):
            vals=[sources[s]["paired"][pair][name]["delta"] for s in groups]
            paired[pair][name]=dict(delta=proportion(sum(vals),len(vals)),source_n=len(groups),intervals={})
    return dict(support=support,models=models,paired=paired)


def units(items,scheme):
    members=defaultdict(list)
    for i,r in enumerate(items):
        if scheme=="row":key=("row",i)
        elif scheme=="text":key=("text",r["text"])
        elif r["speaker"] is None:key=("unknown_row",i)
        else:key=("known_speaker",r["speaker"])
        members[key].append(i)
    ids=np.empty(len(items),dtype=np.int64)
    strata=defaultdict(list)
    crossed=0
    for j,key in enumerate(sorted(members)):
        idx=members[key]
        by_source=Counter(items[i]["source"] for i in idx)
        major=min(by_source,key=lambda s:(-by_source[s],s))
        crossed+=int(len(by_source)>1)
        strata[(key[0],major)].append(j)
        ids[idx]=j
    blocks=[np.array(strata[k],dtype=np.int64) for k in sorted(strata)]
    return ids,blocks,crossed


def draw_weights(rng,count,blocks):
    # Generate exactly m draws of m units per stratum; reuse these weights everywhere.
    w=np.empty((count,sum(map(len,blocks))),dtype=np.float64)
    for block in blocks:
        m=len(block)
        picks=rng.integers(0,m,size=(count,m),dtype=np.int64)
        picks+=np.arange(count,dtype=np.int64)[:,None]*m
        w[:,block]=np.bincount(picks.ravel(),minlength=count*m).reshape(count,m)
    return w


def cluster_totals(x,ids):
    order,local=np.unique(ids,return_inverse=True)
    sums=np.zeros((len(order),x.shape[1]),dtype=np.float64)
    np.add.at(sums,local,x)
    return order,sums


def differences(values):
    z=values.reshape(len(values),4,D)
    result=np.full((len(z),3,D),np.nan,dtype=np.float64)
    np.divide(z[:,1:,:],z[:,:1,:],where=z[:,:1,:]>0,out=result)
    return result


def interval_record(draw,eligible,changed,macro_n=None,minimum=None):
    good=draw[np.isfinite(draw)]
    nq=len(good)
    reason=None
    if not eligible:reason="no_support"
    elif macro_n is not None and macro_n<2:reason="one_source"
    elif eligible<10:reason="few_units"
    elif minimum is not None and minimum<3:reason="sparse_source"
    elif changed<5:reason="few_discordant_units"
    elif nq<max(2,math.ceil(.95*len(draw))):reason="insufficient_valid_draws"
    elif np.ptp(good)<1e-12:reason="constant_draws"
    ci=None if reason else [rounded(v) for v in np.quantile(good,[.025,.975],method="linear")]
    return dict(ci95=ci,reason=reason,eligible_units=int(eligible),discordant_units=int(changed),
                valid_draws=nq,missing_draws=len(draw)-nq)


def attach_intervals(table_data,method,draws,unit_sums,macro=None):
    blocks=unit_sums.reshape(len(unit_sums),4,D)
    eligible=(blocks[:,0]>0).sum(axis=0)
    changed=(blocks[:,1:]!=0).sum(axis=0)
    for j,pair in enumerate(PAIRS):
        for k,name in enumerate(NAMES):
            kwargs={}
            if macro is not None:
                nonzero=macro[:,k][macro[:,k]>0]
                kwargs.update(macro_n=len(nonzero),minimum=int(nonzero.min()) if len(nonzero) else None)
            table_data["paired"][pair][name]["intervals"][method]=interval_record(
                draws[:,j,k],eligible[k],changed[j,k],**kwargs)


def bootstrap(items,joint,src_indices,stats,method,reps,seed):
    ids,blocks,crossed=units(items,method)
    rng=np.random.Generator(np.random.PCG64(seed))
    count=sum(map(len,blocks))
    stats["design"][method]=dict(units=count,strata=len(blocks),cross_source_units=crossed)
    compact={s:cluster_totals(joint[ix],ids[ix]) for s,ix in src_indices.items()}
    # For the joint and macro support audit a shared unit is never counted twice.
    total_units=np.zeros((count,4*D),dtype=np.float64)
    any_units=np.zeros_like(total_units)
    supported=[]
    for order,sums in compact.values():
        total_units[order]+=sums
        any_units[order]+=np.abs(sums)
        supported.append((sums[:,:D]>0).sum(axis=0))
    supported=np.array(supported)
    nsources=(supported>0).sum(axis=0)
    draws={s:np.empty((reps,3,D),dtype=np.float64) for s in compact}
    total=np.empty((reps,3,D),dtype=np.float64)
    equal=np.empty_like(total)
    for a in range(0,reps,DRAWS_CHUNK):
        b=min(a+DRAWS_CHUNK,reps)
        w=draw_weights(rng,b-a,blocks)
        pooled=np.zeros((b-a,4*D),dtype=np.float64)
        macro=np.zeros((b-a,3,D),dtype=np.float64)
        for i,(s,(order,sums)) in enumerate(compact.items()):
            counts=w[:,order]@sums
            pooled+=counts
            diff=differences(counts)
            draws[s][a:b]=diff
            # Freeze the eligible source set at the original sample. Never impute a
            # missing denominator or silently shrink the source set in a replicate.
            macro+=np.where(supported[i]>0,diff,0.)
        total[a:b]=differences(pooled)
        equal[a:b]=macro/np.where(nsources>0,nsources,np.nan)
    for s,(_,sums) in compact.items():
        attach_intervals(stats["sources"][s],method,draws[s],sums)
    attach_intervals(stats,method,total,total_units)
    attach_intervals(stats["equal_source"],method,equal,any_units,macro=supported)


def one_scope(indices,data,fields,all_values,joint,rows,all_sources,reps,seed,detail):
    items=[data[i] for i in indices]
    values=all_values[indices]
    x=joint[indices]
    stats=table(items,fields,values,x,rows,detail=detail)
    stats["sources"]={}
    stats["design"]={}
    src_indices={}
    for s in sorted({r["source"] for r in items}):
        ix=np.array([i for i,r in enumerate(items) if r["source"]==s],dtype=int)
        src_indices[s]=ix
        stats["sources"][s]=table([items[i] for i in ix],fields,values[ix],x[ix],rows)
    stats["missing_sources"]=sorted(set(all_sources)-set(src_indices))
    stats["equal_source"]=equal_source(stats["sources"],all_sources)
    methods=["row","text"]
    if stats["known"]:methods.append("speaker_plus_unknown_rows" if stats["unknown"] else "speaker")
    for method in methods:
        bootstrap(items,x,src_indices,stats,method,reps,seed)
    return stats


def unusual(rows,index,fields,all_values):
    out={}
    for j,tag in enumerate(TAGS):
        table=rows[tag]
        items=[]
        valid=[k for k,r in table.items() if r["mode"]=="single" and r["elapsed"] is not None]
        slow=set(sorted(valid,key=lambda k:(-table[k]["elapsed"],k))[:12])
        for k,i in index.items():
            r=table[k]
            read=lambda key:int(all_values[i,j,fields.index(key)])
            wall=r["elapsed"] if r["mode"]=="single" else None
            if not (read("output_empty") or read("failed") or read("speech_on_empty") or k in slow or
                    (wall is not None and wall>=10)):continue
            items.append(dict(alias=met.alias(k),source=r["group"],sec=r["sec"],mode=r["mode"],
                single_wall=wall,status=r["status"],output_empty=read("output_empty"),
                speech_on_empty=read("speech_on_empty"),uncertain=read("uncertain")))
        out[tag]=items
    return out


def compact_table(t,focus):
    result={f:t[f] for f in ("n","known","unknown","known_clusters","text_clusters","candidate_seen",
                              "train_seen","seen_disagreement","missing_sources","design") if f in t}
    result["models"]={}
    for tag,v in t["models"].items():
        result["models"][tag]={f:v[f] for f in ("status","warning","single_n","batch_n") if f in v}
        result["models"][tag]["rates"]={m:v["rates"][m] for m in focus}
    result["paired"]={}
    for pair,metrics in t["paired"].items():
        result["paired"][pair]={}
        for name in focus:
            rec=metrics[name]
            result["paired"][pair][name]={k:rec[k] for k in ("delta","denominator","source_n","lower_rows","higher_rows") if k in rec}
            result["paired"][pair][name]["ci95"]={u:v["ci95"] for u,v in rec["intervals"].items()}
    return result


def analyze(metadata,parts,rows,reps=B,seed=SEED,log=False):
    data,fields,values,joint=assembled(metadata,parts,rows)
    ix=scope_indices(data)
    labels=sorted({r["source"] for r in data})
    full=dict(scopes={},resampling=dict(seed=seed,replicates=reps,chunk=DRAWS_CHUNK,bit_generator="PCG64",
                numpy=np.__version__,minimum_units=10,minimum_discordant_units=5,minimum_valid_fraction=.95),
              missing_scopes=[],source_names=labels)
    brief=dict(scopes={},resampling=full["resampling"],missing_scopes=full["missing_scopes"],source_names=labels)
    for name,indices in ix.items():
        if not len(indices):
            full["missing_scopes"].append(name)
            continue
        t=one_scope(indices,data,fields,values,joint,rows,labels,reps,seed,name=="lock")
        full["scopes"][name]=t
        small=compact_table(t,FOCUS)
        small["equal_source"]=compact_table(t["equal_source"],FOCUS)
        small["equal_source"]["support"]={m:t["equal_source"]["support"][m] for m in FOCUS}
        if name=="lock":
            small["sources"]={s:compact_table(g,FOCUS) for s,g in t["sources"].items()}
            for tag in TAGS:
                small["models"][tag]["single_latency"]=t["models"][tag]["single_latency"]
                small["models"][tag]["counts"]=t["models"][tag]["counts"]
        brief["scopes"][name]=small
        if log:print("[STAT]",name,len(indices),flush=True)
    full["unusual"]=unusual(rows,{r["id"]:i for i,r in enumerate(data)},fields,values)
    return brief,full


def packed(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()+b"\n"


def run(args):
    os.umask(0o077)
    need(args.freeze is not None and fingerprint(args.freeze_sha256),"explicit freeze and matching digest required")
    cfg=frozen(args.freeze.read_bytes(),args.freeze_sha256,filehash(__file__),filehash(met.__file__))
    metadata,parts=partition(args.partition_dir)
    need(not args.out.exists() and not args.out.is_symlink(),"fresh output directory required")
    paths={tag:getattr(args,tag) for tag in TAGS}
    need(len(set(p.resolve() for p in paths.values()))==4,"four distinct prediction file paths required")
    start=time.monotonic()
    rows,hashes,fields=read_outputs(paths,metadata)
    cfg.update(predictions_sha256=hashes,matched_optional_fields=fields,scope_audio_seconds=round(sum(r["sec"] for r in rows["new"].values()),5))
    need(sha(args.freeze.read_bytes())==args.freeze_sha256,"freeze changed")
    brief,full=analyze(metadata,parts,rows,log=True)
    need(all(filehash(paths[k])==hashes[k] for k in TAGS),"prediction changed during analysis")
    need(sha(args.freeze.read_bytes())==args.freeze_sha256,"freeze changed during analysis")
    brief["binding"]=cfg
    full["binding"]=cfg
    payload=gzip.compress(packed(full),compresslevel=6,mtime=0)
    brief["tables_sha256"]=sha(payload)
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (args.out/"tables.json.gz").open("xb") as f:f.write(payload)
    with (args.out/"summary.json").open("xb") as f:f.write(packed(brief))
    print("[DONE]",len(metadata),round(time.monotonic()-start,2),brief["tables_sha256"],flush=True)


def synthetic(n):
    metadata=[]
    parts={"lock_clean":set(),"lock_strict":set()}
    rows={tag:{} for tag in TAGS}
    for i in range(1,n+1):
        key="validation-"+str(i)
        src="gen_A" if i%5 else "gen_B"
        known=src=="gen_A" and i%11!=0
        seen=i%3==0
        script=i//7 if i%17==0 else i+100000
        if i in (1,5):script=1
        sp=i//5 if known else 10000+i
        metadata.append([i,src,sp,script,known,seen])
        if i%13:
            parts["lock_clean"].add(i)
            if known and not seen:parts["lock_strict"].add(i)
        ref="今天开会。三点不对四点左右。" if i%7 else "出门买点东西。"
        for j,tag in enumerate(TAGS):
            status="ok"
            hyp=ref
            if (i+j)%8==0:hyp="四点。"
            if (i+j)%15==0:hyp="[不确定]"+ref
            if i%23==0:hyp="[听不清]";status="timeout"
            if i%31==0:hyp="明天七点左右"
            rows[tag][key]=dict(id=key,ref=ref,hyp=hyp,status=status,seen=seen and i%2==0,
                group=src,sec=2.5,mode="single" if i%7 else "batch",elapsed=.31 if i%7 else None)
    return metadata,parts,rows


def selftest():
    # All conditions and predictions are created here. No partition, freeze or result file is loaded.
    h=sha(b"mock")
    demo=packed(dict(uncertainty=dict(protocol=PROTOCOL,scope="lock",script_sha256=h,metrics_sha256=h,
                     partition_sha256=PARTITION,models={tag:h for tag in TAGS})))
    assert frozen(demo,sha(demo),h,h)["scope"]=="lock"
    for bad in ((demo,h,h,h),(demo,sha(demo),sha(b"changed"),h),(b"{}",sha(b"{}"),h,h)):
        try:frozen(*bad)
        except ValueError:continue
        raise AssertionError("bad freeze accepted")
    meta,parts,rows=synthetic(156)
    data,fields,values,joint=assembled(meta,parts,rows)
    ids,blocks,crossed=units(data,"text")
    assert ids[0]==ids[4] and crossed>=1
    w=draw_weights(np.random.default_rng(SEED),35,blocks)
    for block in blocks:assert np.all(w[:,block].sum(axis=1)==len(block))
    ix,sums=cluster_totals(joint,ids)
    assert np.array_equal(w[:,ix]@sums,w[:,ids]@joint)
    diff=differences(w[:,ix]@sums)
    for j in range(3):
        f=fields.index("errors")
        n=fields.index("chars")
        d=values[:,3,f]-values[:,j,f]
        assert abs(diff[0,j,0]-(w[0,ids]@d)/(w[0,ids]@values[:,3,n]))<1e-12
    brief,full=analyze(meta,parts,rows,reps=103)
    lock=full["scopes"]["lock"]
    assert lock["known"]+lock["unknown"]==len(meta)
    assert lock["design"]["speaker_plus_unknown_rows"]["units"]==lock["known_clusters"]+lock["unknown"]
    assert "speaker" in full["scopes"]["known"]["design"]
    assert not any("speaker" in k for k in full["scopes"]["unknown"]["design"])
    assert lock["models"]["new"]["counts"]["failed"]==6
    assert lock["models"]["new"]["counts"]["blank"]==6
    assert lock["models"]["new"]["warning"]["marked_exact_ok"]>0
    assert lock["models"]["new"]["batch_n"]==22 and lock["models"]["new"]["single_latency"]["n"]==134
    assert full["scopes"]["strict"]["missing_sources"]==["gen_B"]
    macro=lock["equal_source"]["paired"]["new_minus_v51"]["cer"]["delta"]
    assert abs(macro-np.mean([x["paired"]["new_minus_v51"]["cer"]["delta"] for x in lock["sources"].values()]))<1e-7
    for name in ("cer","del","neg","number","drop6"):
        den=lock["paired"]["new_minus_v51"][name]["denominator"]
        for tag,j in zip(TAGS[:-1],PAIRS):
            a,b=RATES[name]
            c=lock["models"]["new"]["counts"];d=lock["models"][tag]["counts"]
            assert den==c[b] and lock["paired"][j][name]["delta"]==proportion(c[a]-d[a],c[b])
    assert packed(brief)==packed(analyze(meta,parts,rows,reps=103)[0])
    assert "今天" not in packed(full).decode() and "validation-" not in packed(full).decode()
    assert interval_record(np.array([np.nan]*6),0,0)["ci95"] is None
    assert interval_record(np.arange(100),15,2)["reason"]=="few_discordant_units"
    assert interval_record(np.r_[np.arange(90),[np.nan]*10],15,6)["reason"]=="insufficient_valid_draws"
    assert interval_record(np.arange(100),15,6)["ci95"]==[2.475,96.525]
    print("[SELFTEST OK] generated rows, hash gate, shared weights, macro, missing and unknown groups")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for tag in TAGS:p.add_argument("--"+tag,type=Path)
    p.add_argument("--partition-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--freeze",type=Path)
    p.add_argument("--freeze-sha256")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if not __debug__:raise RuntimeError("optimized mode disabled")
    if args.self_test:return selftest()
    if any(getattr(args,t) is None for t in TAGS+("out","partition_dir","freeze","freeze_sha256")):
        p.error("locked mode requires four system files, --partition-dir, --out, --freeze and --freeze-sha256")
    run(args)


if __name__=="__main__":
    main()
