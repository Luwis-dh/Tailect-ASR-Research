"""R03 S01. Complete-signal stress diagnostics for dev1 only. No model selection or training."""
import argparse
from collections import Counter, defaultdict
import hashlib, json, math, os, re, sys, tempfile, time, unicodedata
from pathlib import Path as P

import numpy as np

for p in (P.cwd(), P(__file__).resolve().parents[2]/"03_子Agent研究成果"):
    if (p/"R02_metrics.py").is_file() and str(p) not in sys.path:
        sys.path.append(str(p))
import R02_metrics as m

SR=16000
BATCH=32
DEV1="16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8"
PADS={"whole":(0,0),"pre":(230,0),"post":(0,110),
      "tail":(0,340),"p150":(150,190),"p160":(160,180),"balanced":(170,170),
      "shift":(230,110),"p235":(235,105),"p240":(240,100),"front":(340,0)}
CONTROLS=("inner","back","repack","mix0","mix1","repeat")
SINGLES=("single","single_shift")
# Each difference is second minus first, with uncertainty from the first.
PAIRS=[("whole",v) for v in ("repeat","inner","back","repack","single",*list(PADS)[1:])]
PAIRS += [("repack","back"),("shift","single_shift"),("single","single_shift"),
          ("post","shift"),("pre","shift"),("tail","peer_tail"),("shift","peer_shift")]
PAIRS += [("tail",v) for v in ("p150","p160","balanced","shift","p235","p240","front")]
PAIRS += [("p150","shift"),("p160","p240"),("p150","p160"),("p160","balanced"),
          ("balanced","shift"),("shift","p240"),("shift","p235"),("p235","p240")]

def need(cond,msg):
    if not cond:raise ValueError(msg)

def canon(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)

def seal(v):
    return hashlib.sha256(canon(v).encode()).hexdigest()

def read(p):
    need(not p.is_symlink(),"symlink refused")
    return json.loads(p.read_text(encoding="utf-8"))

def save(path,doc):
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            f.write(canon(doc)+"\n")
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def labels(r):
    raw=r["ref"];v=m.norm(raw);g=r["group"];s=r["sec"]
    if not v:return ["empty_ref"]
    tags=["all","source/"+g,"dur/le2" if s<=2 else "dur/2to5" if s<=5 else "dur/5to9",
          "chars/le4" if len(v)<=4 else "chars/5to12" if len(v)<=12 else "chars/ge13"]
    if len([u for u in m.SPLIT.split(m.clear(raw)) if m.norm(u)])==1:tags.append("one_sentence")
    if m.numbers(raw)[0]:tags.append("numbers")
    if m.NEG.search(v):tags.append("negation")
    if m.CORR.search(v):tags.append("correction")
    if m.APPROX.search(v):tags.append("approx")
    if g in ("yubao_sentence","yubao_vocabulary"):
        tags.append("yubao")
        if len(v)<=4:tags.append("lex")
    return tags

def partition(ids):
    return [ids[j:j+BATCH] for j in range(0,len(ids),BATCH)]

def choose(pool,count,tags):
    # Greedy balancing without predictions. Whole batches remain intact.
    counts=[Counter(t for k in group for t in tags[k] if t not in ("empty_ref","all","one_sentence","yubao")) for group in pool]
    chosen=[];current=Counter()
    for _ in range(min(count,len(pool))):
        def utility(i):
            return (sum(math.log1p(v/(1+current[t])) for t,v in counts[i].items()),-i)
        j=max((i for i in range(len(pool)) if i not in chosen),key=utility)
        chosen.append(j);current.update(counts[j])
    return sorted(chosen)

def design(rows,waves):
    keys=[r["id"] for r in rows]
    need(len(keys)==len(set(keys))==len(waves)>0,"duplicate or empty IDs")
    tags={r["id"]:labels(r) for r in rows}
    asc=partition(sorted(keys,key=lambda k:len(waves[k])))
    desc=partition(sorted(keys,key=lambda k:len(waves[k]),reverse=True))
    pick=choose(asc,4,tags)
    eligible=[[k] for j in pick for k in asc[j] if "all" in tags[k]]
    singles=[eligible[i][0] for i in choose(eligible,32,tags)]
    data={r["id"]:[r["group"],r["sec"],r["ref"],len(waves[r["id"]]),
                   hashlib.sha256(waves[r["id"]].tobytes()).hexdigest()] for r in rows}
    return dict(asc=asc,desc=desc,small=pick,singles=singles,tags=tags,data=seal(data))

def schedule(plan,scope,single):
    chosen=plan["small"] if scope=="small" else list(range(len(plan["asc"])))
    keys=[k for i in chosen for k in plan["asc"][i]]
    ds=set(keys)
    probe=[] if single=="none" else plan["singles"] if single=="panel" else keys
    jobs=[]
    for name in (*PADS,*CONTROLS,*SINGLES):
        if name in SINGLES:
            jobs.extend((name,k,[k]) for k in probe)
            continue
        rev=name in ("back","repack")
        batches=plan["desc" if rev else "asc"]
        for i,group in enumerate(batches):
            if not ds.intersection(group):continue
            # Include out-of-panel peers to keep the full V01 descending batch.
            ids=group[::-1] if name in ("inner","repack") else group
            jobs.append((name,str(i),ids))
    return keys,jobs

def pad_name(method,i):
    if method in ("mix0","mix1"):
        return "shift" if (i+int(method[-1]))%2 else "tail"
    if method=="single_shift":return "shift"
    return method if method in PADS else "whole"

def variant(x,name):
    pre,post=PADS[name]
    return np.pad(x,(pre*16,post*16)) if pre+post else x

def plan_stats(plan,keys,jobs):
    return dict(n=len(keys),groups=Counter(t for k in keys for t in plan["tags"][k]),
                selected=seal(keys),jobs=len(jobs),requests=sum(len(ids) for _,_,ids in jobs),
                singleton=sum(n=="single" for n,_,_ in jobs),
                reverse_extra=sum(len(set(ids)-set(keys)) for n,_,ids in jobs if n=="back"),
                pads_ms=PADS,signature=seal(jobs))

def resolve(tag,step,cand):
    if "@" in tag:
        need(step is None and tag.count("@")==1,"specify step once")
        tag,step=tag.split("@")
    if tag in ("r02","release"):
        need(step in (None,"best"),"no step on release")
        return "r02","best","release"
    if not tag.startswith("R03_"):tag="R03_"+tag
    need(re.fullmatch(r"R03_(?:E[0-9A-Za-z_]+|F0)",tag),"unexpected candidate")
    step=step if step is not None else "best"
    need(re.fullmatch(r"best|latest|[0-9]{1,9}",step),"invalid step")
    _,record=cand.checkpoint(tag,step)
    reason="pinned"
    if step=="best" and record["step"]==0:
        _,record=cand.checkpoint(tag,"latest")
        reason="best_zero_use_verified_latest"
    if record["step"]==0:return "r02","best","shared_zero_step"
    if step.isdigit():need(record["step"]==int(step),"wrong model step")
    return tag,str(record["step"]),reason

def geometry(model):
    fe=model.w.processor.feature_extractor
    tower=model.w.model.thinker.audio_tower
    strides=[int(getattr(tower,"conv2d"+str(i)).stride[-1]) for i in (1,2,3)]
    need(int(fe.sampling_rate)==SR and int(fe.hop_length)==160 and strides==[2,2,2],"unexpected acoustic geometry")
    return dict(sr=SR,hop=int(fe.hop_length),stride=strides,nominal_samples=160*math.prod(strides),
                chunk_frames=2*int(tower.n_window),cfg=seal(model.cfg))


def predict(model,method,ids,waves):
    xs=[variant(waves[k],pad_name(method,i)) for i,k in enumerate(ids)]
    # Observe the first-pass results before Engine applies its own pause repair.
    # Do not replace decoding or add any diagnostic generation options.
    batches=[]
    orig=model.batch
    local=model.__dict__.get("batch")
    def traced(signals,*args,**kwargs):
        out=orig(signals,*args,**kwargs)
        batches.append((tuple(signals),[dict(r) for r in out]))
        return out
    start=time.monotonic()
    model.batch=traced
    try:
        out=model.recognize(xs)
    finally:
        if local is None:del model.batch
        else:model.batch=local
    elapsed=time.monotonic()-start
    need(len(out)==len(ids)<=32,"unexpected batch")
    live=[i for i,r in enumerate(out) if r["status"]!="silent"]
    if live:
        need(batches and len(batches[0][0])==len(live),"unobserved first pass")
        batch,pred=batches[0]
        need(all(xx is xs[j] for xx,j in zip(batch,live,strict=True)),"first pass not original")
        lookup=dict(zip(live,pred,strict=True))
    else:
        need(not batches,"unexpected active batch")
        lookup={}
    lengths=[len(x) for x in xs]
    spec=[[ids[i],lengths[i]] for i in live]
    geo=dict(size=len(ids),count=len(spec),ids=seal(sorted(ids)),effective=seal(sorted(spec)),order=seal(spec),
             longest=max((n for k,n in spec),default=0),shape=seal([n for k,n in spec]))
    results=[]
    for i,r in enumerate(out):
        p=lookup.get(i,r)
        need(p["status"]==r["status"] and isinstance(r["hyp"],str),"unsupported engine route")
        results.append(dict(hyp=r["hyp"],first=p["hyp"],status=r["status"],
            pause=bool(r.get("pause_check")),repair=bool(r.get("used_parts")),incomplete=bool(r.get("check_incomplete")),
            seconds=lengths[i]/SR,tokens=int(p["tokens"])))
    return dict(geo=geo,seconds=round(elapsed,6),results=results)

def marked_positions(s):
    s=unicodedata.normalize("NFKC",s)
    return [len(m.norm(s[:z.start()])) for z in m.MARK.finditer(s)]

def edit_sites(a,b):
    ops,ins,bd=m.align(a,b)
    sites=[0]*bd[0]
    for i,v in enumerate(ops):
        n=bd[i+1]-bd[i]-int(v!="D")
        need(n>=0,"invalid boundary")
        sites.extend([i]*(n+int(v!="=")))
    sites.extend([len(a)]*(len(b)-bd[-1]))
    need(len(sites)==ops.count("S")+ops.count("D")+ins,"incorrect alignment size")
    return sites,ops.count("D"),ins

def profile(ref,y,geo):
    raw=y["hyp"]
    h=m.norm(raw)
    score=m.score(dict(ref=ref,hyp=raw,status="ok" if y["status"]=="silent" else y["status"]))
    vals,facts=m.numbers(raw)
    neg=[z.group()[0] for z in m.NEG.finditer(h)]
    return dict(h=h,first=m.norm(y["first"]),status=y["status"],ok=y["status"]=="ok",score=score,
        marks=marked_positions(raw),numbers=vals,facts=facts,neg=neg,geo=geo,pause=y["pause"],repair=y["repair"],
        incomplete=y["incomplete"],marked=bool(score["uncertain"]),raw=raw,
        corr=[z.group() for z in m.CORR.finditer(h)],approx=[z.group() for z in m.APPROX.finditer(h)])

def against_ref(ref,y):
    s=y["score"]
    v={k:s[k] for k in ("chars","errors","delete","insert","sub","blank","drop6","failed",
                        "neg_n","neg_miss","neg_extra","number_n","number_miss","number_extra",
                        "fact_n","fact_miss","fact_extra","correction_n","correction_miss","sentence_n","sentence_miss")}
    v.update(n=1,marked=int(y["marked"]),exact=int(ref==y["h"]),contains=int(ref in y["h"]),
             silent=int(y["status"]=="silent"),pause=int(y["pause"]),repair=int(y["repair"]),
             incomplete=int(y["incomplete"]))
    return v

def contrast(ref,x,y):
    a=x["h"];b=y["h"]
    sites,d,i=edit_sites(a,b)
    edits=len(sites);diff=int(bool(edits))
    old=x["marks"];new=y["marks"]
    def close(j,w,rad):return any(abs(j-pos)<=rad for pos in w)
    near=sum(close(j,old,2) for j in sites)
    # A leading marker may concern a whole utterance. Never count it as a
    # precise localization in the strictly internal-position sensitivity.
    internal=[p for p in old if 0<p<len(a)]
    near_internal=sum(close(j,internal,2) for j in sites)
    at=sum(close(j,old,0) for j in sites)
    num=x["numbers"]!=y["numbers"];fact=x["facts"]!=y["facts"];neg=x["neg"]!=y["neg"]
    critical=num or fact or neg or x["corr"]!=y["corr"] or x["approx"]!=y["approx"]
    first=x["first"]!=y["first"]
    complete=x["ok"] and y["ok"]
    s=x["score"];t=y["score"]
    g=x["geo"];h=y["geo"]
    same=g["order"]==h["order"] and complete
    return dict(n=1,changed=diff,edit=edits,old_chars=len(a),delete=d,insert=i,sub=edits-d-i,
        d1=int(edits==1),d2to3=int(2<=edits<=3),d4plus=int(edits>=4),strict_text_changed=int(x["raw"]!=y["raw"]),
        clean_n=int(complete),clean_changed=diff*int(complete),status_changed=int(x["status"]!=y["status"]),
        first_changed=int(first),only_after_pause=int(not first and diff),first_rescued=int(first and not diff),
        repair_either=int(x["repair"] or y["repair"]),pause_route_changed=int((x["repair"],x["pause"])!=(y["repair"],y["pause"])),
        same_order_shape_n=int(same),same_order_shape_changed=diff*int(same),
        same_order_shape_first_changed=int(same and first),
        exact_lost=int(a==ref and b!=ref),exact_gained=int(a!=ref and b==ref),
        ref_lost=int(ref in a and ref not in b),ref_gained=int(ref not in a and ref in b),
        worse=int(t["errors"]>s["errors"]),better=int(t["errors"]<s["errors"]),
        ref_delete_up=int(t["delete"]>s["delete"]),ref_delete_down=int(t["delete"]<s["delete"]),
        number_changed=int(num),fact_changed=int(fact),neg_changed=int(neg),
        critical_changed=int(critical),marked_critical=int(bool(old) and critical),
        marked_number=int(bool(old) and num),marked_neg=int(bool(old) and neg),
        number_miss_up=int(t["number_miss"]>s["number_miss"]),neg_miss_up=int(t["neg_miss"]>s["neg_miss"]),
        marked_old=int(bool(old)),marked_changed=int(bool(old) and diff),new_only_warning=int(not old and bool(new)),
        changed_near_marker=int(near>0),edits_near_marker=near,edits_at_marker=at,
        critical_near_any_edit=int(critical and near>0),
        changed_near_internal=int(near_internal>0),edits_near_internal=near_internal,
        leading_only_changed=int(bool(old) and max(old)==0 and diff),
        any_mark_side=int((bool(old) or bool(new)) and diff),
        same_effective_batch_n=int(g["effective"]==h["effective"]))

def summarize_rows(rows):
    c=Counter()
    for q in rows:c.update(q)
    return dict(c)

def aggregate(plan,keys,rows,table):
    refs={r["id"]:m.norm(r["ref"]) for r in rows}
    groups=defaultdict(list)
    for k in keys:
        for t in plan["tags"][k]:groups[t].append(k)
    main=groups["all"]
    # No reference-empty row enters any lexical rate. It remains a peer if selected.
    def group_counts(summary):
        return {t:summarize_rows(summary[k] for k in ids if k in summary)
                for t,ids in groups.items() if t!="empty_ref" and any(k in summary for k in ids)}
    out={}
    for name,values in table.items():
        out[name]=group_counts({k:against_ref(refs[k],values[k]) for k in main if k in values})
    pairs={};shape={}
    for left,right in PAIRS:
        if left not in table or right not in table:continue
        pair=left+"_to_"+right
        common=[k for k in main if k in table[left] and k in table[right]]
        if not common:continue
        values={k:contrast(refs[k],table[left][k],table[right][k]) for k in common}
        pairs[pair]=group_counts(values)
        strata=defaultdict(list)
        for k,v in values.items():
            x=table[left][k]["geo"];y=table[right][k]["geo"]
            by="size_changed" if x["size"]!=y["size"] else ("same_peers" if x["ids"]==y["ids"] else "different_peers_same_size")
            strata[by].append(v)
            for flag in ("size","count","longest","shape","order","effective"):
                if x[flag]!=y[flag]:strata["delta_"+flag].append(v)
        shape[pair]={g:{f:sum(o[f] for o in z) for f in ("n","changed","edit","first_changed")} for g,z in strata.items()}
    joint={}
    for name,vs in dict(positions=["p150","p160","balanced","shift","p235","p240","front"],
                        all_pads=list(PADS)[1:],
                        v01=["pre","post","shift"],batch=["repeat","inner","back","repack"]).items():
        base="tail" if name=="positions" else "whole"
        data={}
        for k in main:
            x=table[base][k];alternatives=[table[p][k] for p in vs]
            changes=[y["h"]!=x["h"] for y in alternatives]
            original=table["whole"][k]
            data[k]=dict(n=1,any=int(any(changes)),all=int(all(changes)),num_variants=len({x["h"],*(y["h"] for y in alternatives)}),
                         marked=int(x["marked"]),marked_unstable=int(x["marked"] and any(changes)),
                         original_marked=int(original["marked"]),original_marked_unstable=int(original["marked"] and any(changes)))
            if name=="v01":
                a,b,c=changes
                data[k].update({"pre%d_post%d_both%d"%(a,b,c):1})
        joint[name]=group_counts(data)
    return dict(condition=out,paired=pairs,batch_effects=shape,joint=joint,
                empty_ref=dict(n=len(groups["empty_ref"]),outputs={name:sum(bool(y[k]["h"]) for k in groups["empty_ref"] if k in y) for name,y in table.items()}))


def execute(plan,keys,jobs,waves,rows,obtain):
    wanted=set(keys)
    refs={r["id"]:r["ref"] for r in rows}
    table=defaultdict(dict)
    clocks=defaultdict(list)
    status=defaultdict(Counter)
    stamps=[]
    for index,job in enumerate(jobs):
        method,j,ids=job
        obj=obtain(index,job)
        geo=obj["geo"]
        stamps.append(seal(obj))
        clocks[method].append(obj["seconds"])
        for i,(k,y) in enumerate(zip(ids,obj["results"],strict=True)):
            if k not in wanted:continue
            channel="peer_"+pad_name(method,i) if method in ("mix0","mix1") else method
            need(k not in table[channel],"duplicate result")
            need(abs(len(waves[k])+sum(PADS[pad_name(method,i)])*16-y["seconds"]*SR)<.1,"variant length")
            status[channel][y["status"]]+=1
            table[channel][k]=profile(refs[k],y,geo)
    for name in (*PADS,"inner","back","repack","repeat","peer_tail","peer_shift"):
        need(set(table[name])==wanted,"incomplete results")
    if "single" in table:need(set(table["single"])==set(table["single_shift"]),"missing singleton")
    times={g:dict(batches=len(t),seconds=round(sum(t),5),batch_seconds=m.tails(t)) for g,t in clocks.items()}
    return dict(result_digest=seal(stamps),runtime=times,status=status,**aggregate(plan,keys,rows,table))

def run(a):
    import r3_candidates as cand
    ac=cand.ac
    root=P(a.out)
    need(root.parent==P("runs") and re.fullmatch(r"R03_[A-Za-z0-9_.-]+",root.name) and not root.is_symlink(),"use runs/R03_NAME")
    root.mkdir(exist_ok=True)
    cfg_path=root/"binding.json"
    need(cfg_path.exists() or not list(root.iterdir()),"unbound output, use fresh directory")
    need(ac.digest(cand.sp.PART/"dev1.ids")==DEV1,"dev1 mismatch")
    original=cand.sp.subset("dev1")
    need(len(original)==487 and {r["id"] for r in original}==set(ac.read("runs/R02_mid/ids.json")),"roster mismatch")
    rows=[r for r in original if 0<r["sec"]<=9.]
    waves={r["id"]:ac.read_audio(r["a"]) for r in rows}
    need(all(x.dtype==np.float32 and x.ndim==1 and 0<len(x)<=9*SR and np.isfinite(x).all() for x in waves.values()),"full mono audio required")
    plan=design(rows,waves)
    keys,jobs=schedule(plan,a.scope,a.single)
    stats=plan_stats(plan,keys,jobs)
    print("[PLAN]",a.scope,len(keys),stats["groups"].get("all"),stats["jobs"],stats["requests"],stats["singleton"])
    tag,step,rule=resolve(a.tag,a.step,cand)
    modelstamp=cand.describe(tag,step)
    if tag!="r02":need(modelstamp["model"]["adapter"]["step"]==int(step),"moving checkpoint")
    ident=dict(tag=tag,step=step,model=seal(modelstamp),adapter_sha256=None if tag=="r02" else modelstamp["model"]["adapter"]["sha256"])
    print("[PIN]",tag,step,rule,ident["model"])
    cfg=dict(protocol="S01-v1",dev1=DEV1,model=ident,plan=seal(plan),batch=BATCH,pads=PADS,
             hashes={P(q).name:ac.digest(q) for q in (__file__,cand.__file__,cand.sp.__file__,ac.__file__,m.__file__,"engine.py","policy.json")},
             torch=str(ac.torch.__version__),numpy=str(np.__version__))
    stamp=seal(cfg)
    if cfg_path.exists():need(seal(read(cfg_path))==stamp,"binding changed, use fixed step or fresh directory")
    else:
        need(not a.score_only,"no cache")
        save(cfg_path,cfg)
    suffix=a.scope+"_"+a.single
    save(root/("plan_"+suffix+".json"),stats)
    if a.plan_only:return
    cache=root/"private"
    need(not cache.is_symlink(),"symlink cache refused")
    cache.mkdir(exist_ok=True)
    model=None
    elapsed_start=time.monotonic()
    new=0
    used=0
    active=None
    def obtain(index,job):
        nonlocal model,new,used,active
        method,j,ids=job
        path=cache/(method+"_"+j+".json")
        signature=seal([stamp,job])
        if path.exists():
            packet=read(path)
            need(packet["job"]==signature and packet["digest"]==seal(packet["body"]),"cache integrity failure")
            obj=packet["body"]
        else:
            need(not a.score_only,"missing batch")
            if model is None:
                model=cand.factory(tag,step)
                if tag!="r02":need(cand.checkpoint(tag,step)[1]==modelstamp["model"]["adapter"],"checkpoint changed")
                geo=geometry(model)
                gpath=root/"acoustics.json"
                if gpath.exists():need(read(gpath)==geo,"feature geometry mismatch")
                else:save(gpath,geo)
                synthetic=np.sin(np.arange(SR,dtype=np.float32)*np.float32(.08))*np.float32(.04)
                model.recognize([synthetic])
            obj=predict(model,method,ids,waves)
            save(path,dict(job=signature,digest=seal(obj),body=obj))
            new+=1
        used+=len(ids)
        if active!=method or index+1==len(jobs) or (index+1)%5==0:
            save(root/"progress.json",dict(ts=time.time(),method=method,scope=a.scope,tag=tag,step=step,
                done=index+1,total=len(jobs),scored=used,requests=stats["requests"],new_batches=new))
            if active!=method:print("[BATCH]",method,index+1,len(jobs),round(time.monotonic()-elapsed_start,2))
            active=method
        return obj
    result=execute(plan,keys,jobs,waves,rows,obtain)
    result.update(binding=stamp,model=ident,scope=a.scope,single=a.single,rule=rule,plan=stats,
                  acoustics=read(root/"acoustics.json"),new_batches=new,elapsed_last_session=round(time.monotonic()-elapsed_start,3))
    save(root/("summary_"+suffix+".json"),result)
    save(root/"summary.json",result)
    print("[S01]",a.scope,[(k,v["all"]["changed"],v["all"]["n"]) for k,v in result["paired"].items()])


def selftest():
    import random
    from types import SimpleNamespace as NS
    rng=random.Random(4402)
    for _ in range(2000):
        a,b=("".join(rng.choices("abcdef",k=rng.randrange(14))) for _ in range(2))
        sites,d,i=edit_sites(a,b)
        need(all(0<=s<=len(a) for s in sites) and len(a)-d+i==len(b),"edit coordinates")
    need(edit_sites("甲乙","甲三乙")[0]==[1] and edit_sites("甲乙","乙")[0]==[0],"position")
    need(marked_positions("我，[不确定]说过[听不清]")==[1,3],"marks")
    def ck(tag,step):
        n={"best":0,"latest":600}.get(step)
        return None,dict(step=int(step) if n is None else n)
    cand=NS(checkpoint=ck)
    need(resolve("E3@123",None,cand)[:2]==("R03_E3","123"),"E3")
    need(resolve("F0","best",cand)[:2]==("R03_F0","600") and resolve("E0","0",cand)[0]=="r02","pin")
    class Dummy:
        def batch(self,signals,**kw):
            return [dict(hyp="[不确定]不能三点" if len(x)>5000 else "能四点",status="ok",tokens=4) for x in signals]
        def recognize(self,xs):
            out=self.batch(xs)
            for i,x in enumerate(xs):
                if np.argmax(x)==230*16:
                    out[i].update(pause_check=2,used_parts=True,hyp="能五点")
            return out
    model=Dummy()
    waves={str(i):np.r_[np.float32(1),np.zeros(260+i,dtype=np.float32)] for i in range(449)}
    rows=[dict(id=k,ref=["不能三点","四点左右","不对，五点","可以","应该。不要。"][i%5] if i else "",
               group="yubao_sentence" if i%5==2 else "magic",sec=len(x)/SR) for i,(k,x) in enumerate(waves.items())]
    for name,(u,v) in PADS.items():
        x=waves["3"];z=variant(x,name)
        need(np.array_equal(z[16*u:16*u+len(x)],x) and len(z)==len(x)+(u+v)*16,"changed samples")
    plan=design(rows,waves)
    small,js=schedule(plan,"small","panel")
    full,jf=schedule(plan,"all","panel")
    need(set(map(seal,js))<=set(map(seal,jf)) and len(small)==128 and len(full)==449,"incremental batches")
    ranks=plan_stats(plan,small,js)
    need(ranks["singleton"]==32 and ranks["reverse_extra"]>0,"reverse peer membership")
    def get(i,job):return predict(model,job[0],job[2],waves)
    result=execute(plan,full,jf,waves,rows,get)
    pair=lambda s:result["paired"][s]["all"]
    need(pair("whole_to_repeat")["changed"]==0 and pair("whole_to_shift")["changed"]==448,"deterministic")
    need(pair("shift_to_peer_shift")["changed"]==0 and pair("single_to_single_shift")["n"]==32,"single/mix")
    need(pair("tail_to_shift")["same_order_shape_n"]==448 and pair("tail_to_shift")["first_changed"]==0,"equal geometry")
    need(pair("tail_to_shift")["only_after_pause"]==448 and pair("tail_to_shift")["marked_changed"]==448,"repair isolation")
    need(result["batch_effects"]["whole_to_back"]["size_changed"]["n"]==1,"batch size split")
    need(result["empty_ref"]["n"]==1,"empty ref")
    class Silent:
        def batch(self,xs):
            return [dict(hyp="虚构",status="ok",tokens=2) for x in xs]
        def recognize(self,xs):
            return [dict(hyp="[听不清]",status="silent",tokens=0)]+self.batch(xs[1:])
    test=predict(Silent(),"whole",["5","8"],waves)
    need(test["geo"]["count"]==1 and test["results"][0]["status"]=="silent","silent exclusion")
    print("[S01 SELFTEST OK]",len(small),len(full),len(js),len(jf),len(canon(result)))

def main():
    need(__debug__,"optimized mode disabled")
    p=argparse.ArgumentParser()
    p.add_argument("--tag",default="r02")
    p.add_argument("--step")
    p.add_argument("--out")
    p.add_argument("--scope",choices=("small","all"),default="small")
    p.add_argument("--single",choices=("panel","all","none"),default="panel")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--plan-only","--plan",action="store_true")
    mode.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    if args.self_test:return selftest()
    if not args.out:p.error("--out runs/R03_NAME required")
    run(args)

if __name__=="__main__":main()

