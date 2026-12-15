"""MA01. Deployment-only, in-memory long-form dev1 stress test. Aggregate receipts only."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path as P
import re
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
import unicodedata

import numpy as np
from rapidfuzz import fuzz

HERE = P(__file__).resolve()
ROOT = P("/root/autodl-tmp")
DELIVERY = ROOT/"Tiantai_ASR_R03"
DATA = ROOT/"tiantai_ready_1214"/"audio"
CACHE = P("runs/R02_lastdev/release.jsonl")
CACHE_SHA = "cc4f50f953aa06a2266babf7ba47591b22d2d6a3d6ff93c433621e62ef059b21"
DEV = "2f92c7c0dfa65c404f619d6f1e781f9ba67e76aef0918958cc240b8d9ab4bdeb"
SUPERVISOR = "136c0497da049f0255d5d18f0adb8f443bcc3b44919bcd28b24fd9586cf1a2a7"
SOURCES = ("magic","luyin","scene","ttrjs","douyin","yubao_sentence")
TAGS = ("new","vcontrol","bcontrol","r02")
STREAMS = ("plain","pause","twice")
SR = 16000
CLOCK = time.monotonic
MARK = re.compile(r"\[\s*(?:听不清|不确定)\s*\]")


class Check(Exception):
    pass


def need(condition, code):
    if not condition:
        raise Check(code)


def canon(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)


def seal(v):
    return hashlib.sha256(canon(v).encode()).hexdigest()


def sha(p):
    with P(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def atomic(path,obj):
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf8") as f:
            f.write(canon(obj)+"\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def norm(s):
    return "".join(c for c in MARK.sub("",unicodedata.normalize("NFKC",s).casefold()) if c.isalnum())


def sec(x):
    return round(float(x),5)


def supervisor(path):
    need(sha(path)==SUPERVISOR, "supervisor")
    spec=importlib.util.spec_from_file_location("_ma01_protocol",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need((module.LOAD_LIMIT,module.READ_LIMIT,module.SEGMENT_LIMIT)==(90,45,20),"limits")
    return module


def register(auth):
    need(__debug__ and socket.gethostname()=="autodl-container-d9d74196c3-fc583f1c","host")
    need(P.cwd()==ROOT/"tt_asr_R01" and re.fullmatch("[a-f0-9]{64}",auth or ""),"freeze_required")
    # Authenticate the technical files before importing them. No split access or lineage traversal.
    path=P("state/R03_frozen.json")
    need(not path.is_symlink() and sha(path)==auth,"freeze")
    d=json.loads(path.read_bytes())
    need(d["scope"]=="lock" and set(TAGS)<=d["all_models"].keys(),"not_nominated")
    for name,h in d["technical"].items():
        need(P(name).name==name and not P(name).is_symlink() and sha(name)==h,"technical")
    import r3_register3 as reg
    bound,_=reg.loadplan(SimpleNamespace(scope="lock",authorization=auth))
    need(bound==d,"registration")
    root=DELIVERY
    need(root.resolve(strict=True)==root and not (root/"MODEL.json").is_symlink(),"deployment")
    meta=json.loads((root/"MODEL.json").read_bytes())
    manifest=d["manifest"]["new"]
    tag,step=manifest["spec"]
    need(meta["system"]=="Tiantai_ASR_R03" and meta["freeze"]==auth and
         meta["candidate"]==d["models"]["new"] and meta["tag"]==tag and
         meta["step"]==int(step) and meta["adapter"]==manifest["model"]["model"]["adapter"]["sha256"],
         "delivery_identity")
    for name in ("engine.py","r3_stream.py","r3_reviewengine.py","policy.json","transcribe.py"):
        expected=SUPERVISOR if name=="transcribe.py" else d["technical"][name]
        need(not (root/name).is_symlink() and sha(root/name)==meta["script"][name]==expected,"app")
    shards={k for k in meta["model"] if k.endswith(".safetensors")}
    need(shards and shards=={p.name for p in (root/"model").glob("*.safetensors")},"shards")
    for name,digest in meta["model"].items():
        p=root/"model"/name
        need(P(name).name==name and p.resolve()==p and sha(p)==digest,"model_hash")
    return d,reg


def dev_only():
    need(CACHE.resolve(strict=True)==CACHE.absolute(),"dev_cache")
    raw=CACHE.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==CACHE_SHA,"cache_hash")
    ids,rows=[],[]
    for line in raw.splitlines():
        # No generated text is used, including during eligibility checks.
        m=re.search(rb'"id"\s*:\s*"(validation-[0-9]+)"',line)
        need(m,"dev_id")
        ids.append(m[1].decode())
        if b"110_audio" in line:
            continue
        x=json.loads(line)
        g=x["group"]
        need(x["id"]==ids[-1] and g in SOURCES and x["mode"]=="batch","dev_source")
        path=P(x["a"])
        parts=path.relative_to(DATA).parts
        need(".." not in parts and g in parts[:-1] and "110_audio" not in str(path),"dev_path")
        rows.append(dict(key=x["id"],path=path,group=g,duration=x["sec"],ref=norm(x["ref"])))
    need(len(set(ids))==len(ids)==487 and
         hashlib.sha256(json.dumps(sorted(ids,key=lambda k:int(k.split("-")[1]))).encode()).hexdigest()==DEV,
         "roster")
    return rows


def pick(rows):
    pool=defaultdict(list)
    for x in sorted(rows,key=lambda x:seal(["MA01",x["key"]])):
        if 1.0<=x["duration"]<=11 and 1<=len(x["ref"])<=40:
            pool[x["group"]].append(x)
    ordered=[]
    for i in range(max(map(len,pool.values()),default=0)):
        for g in SOURCES:
            if i<len(pool[g]):
                ordered.append(pool[g][i])
    selected=[]
    seen=set()
    for x in ordered:
        if x["ref"] in seen:
            continue
        selected.append(x)
        seen.add(x["ref"])
        if sum(a["duration"] for a in selected)>=150:
            break
    need(120<=sum(a["duration"] for a in selected)<=162,"minutes")
    targets=[]
    free=[i for i,x in enumerate(selected) if 0<i<len(selected)-1
          and x["duration"]>=4 and len(x["ref"])>=6]
    for v in (.2,.4,.6,.8):
        usable=[j for j in free if all(abs(k-j)>=2 for k in targets)]
        if usable:
            targets.append(min(usable,key=lambda j:abs(j-v*len(selected))))
    need(len(targets)>=2,"repeat_material")
    return selected,sorted(targets)


def assemble(units,targets,mode):
    # Positions are half-open sample intervals. Blank slots contain no target.
    parts,positions=[],[]
    small=np.zeros(round(.08*SR),np.float32)
    total=0
    for i,wave in enumerate(units):
        if i:
            parts.append(small)
            total+=len(small)
        positions.append((i,0,total,total+len(wave)))
        parts.append(wave)
        total+=len(wave)
        if i in targets and mode!="plain":
            parts.append(small)
            total+=len(small)
            if mode=="twice":
                positions.append((i,1,total,total+len(wave)))
                parts.append(wave)
            else:
                parts.append(np.zeros_like(wave))
            total+=len(wave)
    x=np.concatenate(parts)
    need(len(x)==total and all(np.array_equal(x[a:b],units[i]) for i,_,a,b in positions),"audio_integrity")
    return x,positions


def material(engine):
    rows,targets=pick(dev_only())
    units=[]
    for r in rows:
        p=r["path"]
        need(p.resolve(strict=True)==p and p.is_file(),"audio")
        x=engine.read_audio(p)
        need(abs(len(x)/SR-r["duration"])<.003 and x.ndim==1 and np.isfinite(x).all(),"audio_metadata")
        units.append(x)
    jobs={f"solo{i:02d}":(x,[(i,0,0,len(x))]) for i,x in enumerate(units)}
    jobs.update({k:assemble(units,targets,k) for k in STREAMS})
    need(len(jobs["pause"][0])==len(jobs["twice"][0]),"paired_duration")
    cuts={k:list(engine.bounds(x,pauses=False)) for k,(x,_) in jobs.items()}
    for k,parts in cuts.items():
        need(parts[0][0]==0 and parts[-1][1]==len(jobs[k][0]) and
             all(a<b and (not i or parts[i-1][1]==a) for i,(a,b,_) in enumerate(parts)),"bounds")
    sig=seal([[(r["key"],r["ref"]) for r in rows],targets,
              [(k,hashlib.sha256(x.tobytes()).hexdigest(),pos,cuts[k]) for k,(x,pos) in jobs.items()]])
    return rows,targets,jobs,cuts,sig


def worker(pipe,tag,spec,sig,owner_pid):
    """Only in-memory text travels to this task's supervisor; never stdout or disk."""
    start=CLOCK()
    try:
        with open(os.devnull,"w") as sink:
            os.dup2(sink.fileno(),1)
            os.dup2(sink.fileno(),2)
        import ctypes,resource,signal
        # A terminated supervisor cannot leave this newly spawned GPU worker orphaned.
        need(ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==owner_pid,"owner")
        import torch
        if tag=="new":
            sys.path.insert(0,str(DELIVERY))
            import r3_stream
            need(P(r3_stream.__file__).resolve()==DELIVERY/"r3_stream.py","deployed_code")
        else:
            import r3_cand4 as factory
        import engine
        need(torch.cuda.is_available() and torch.cuda.device_count()==1,"gpu")
        init=CLOCK()
        model=r3_stream.Engine() if tag=="new" else factory.factory(*spec)
        torch.cuda.synchronize()
        loaded=CLOCK()
        pipe.send(("ready",dict(import_cuda_s=sec(init-start),model_load_s=sec(loaded-init),
                                device_mib=torch.cuda.get_device_properties(0).total_memory//1048576)))
        rows,targets,jobs,cuts,fingerprint=material(engine)
        need(fingerprint==sig,"worker_material")
        pipe.send(("input",sec(CLOCK()-loaded)))
        def callback(phase,*rest):
            if phase=="result":
                r=rest[0]
                r=dict(r,peak_gpu_mib=torch.cuda.max_memory_allocated()//1048576,
                       reserved_gpu_mib=torch.cuda.max_memory_reserved()//1048576,
                       peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
                pipe.send((phase,r))
            else:
                pipe.send((phase,*rest))
        while True:
            name=pipe.recv()
            if name is None:
                break
            model.transcribe(jobs[name][0],callback=callback)
            torch.cuda.synchronize()
            pipe.send(("done",))
    except BaseException as exc:
        try:
            pipe.send(("error",type(exc).__name__))
        except Exception:
            pass
    finally:
        pipe.close()


def error_name(e):
    if isinstance(e,TimeoutError):
        return "external_timeout"
    if isinstance(e,EOFError):
        return "worker_exit"
    if type(e).__name__=="Failure" and e.args and re.fullmatch("[A-Za-z_]{1,64}",str(e.args[0])):
        return "worker_"+str(e.args[0])
    return type(e).__name__


class Watch:
    def __init__(self,inbox,cuts,start):
        self.inbox=inbox
        self.cuts=cuts
        self.start=start
        self.begin=[]
        self.ends=[]
        self.last=start

    def receive(self,limit):
        self.last=CLOCK()
        event=self.inbox.receive(limit)
        now=CLOCK()
        if event[0]=="begin":
            _,i,n,a,b=event
            need(i==len(self.begin) and n==len(self.cuts) and
                 (round(a*SR),round(b*SR))==self.cuts[i][:2],"span_mismatch")
            self.begin.append(now)
        if event[0]=="result":
            self.ends.append(now)
        return event


def describe(req,watch,cuts,error,stop):
    result=req.result(error)
    n=len(req.rows)
    duration=cuts[-1][1]/SR
    segments=[]
    for j,r in enumerate(req.rows):
        a,b,h=cuts[j]
        delay=watch.ends[j]-watch.begin[j]
        segments.append(dict(j=j,start_s=sec(a/SR),end_s=sec(b/SR),cliff=h,
             wall_s=sec(delay),engine_s=r["elapsed"],delivery_gap_s=sec(watch.ends[j]-
                  (watch.ends[j-1] if j else watch.start)),
             status=r["status"],marked="[" in r["hyp"],empty=not norm(r["hyp"]),
             chars=len(norm(r["hyp"])),first_stop=r.get("first_stop"),recovered=bool(r.get("recovered")),
             pause_check=r.get("pause_check",0),used_parts=bool(r.get("used_parts")),
             incomplete_check=bool(r.get("check_incomplete")),tokens=r.get("tokens",0),
             peak_gpu_mib=r["peak_gpu_mib"],reserved_gpu_mib=r["reserved_gpu_mib"],
             peak_rss_mib=r["peak_rss_mib"]))
    # req.result() can add a synthetic notice; never score that notice as speech.
    done=sec(cuts[n-1][1]/SR) if n else 0.
    elapsed=sec(stop-watch.start)
    waits=[z["wall_s"] for z in segments]
    issues=[dict(j=x["index"],reason=x["reason"]) for x in result["issues"]]
    metrics=dict(audio_s=sec(duration),elapsed_s=elapsed,rtf=sec(elapsed/duration) if result["complete"] else None,
        first_begin_s=sec(watch.begin[0]-watch.start) if watch.begin else None,
        first_result_s=sec(watch.ends[0]-watch.start) if n else None,
        longest_returned_s=max(waits,default=None),returned=n,expected=len(cuts),received_through_s=done,
        undelivered_s=sec(duration-done),complete=result["complete"],error=error,
        failure_stage=req.stage if error else None,
        pending_segment=n if req.active else None,
        pending_s=sec(stop-watch.begin[n]) if req.active and len(watch.begin)>n else None,
        last_wait_s=sec(stop-watch.last) if error else None,
        issues=issues,segments=segments)
    return metrics,[norm(x["hyp"]) for x in req.rows]


def request(module,pipe,inbox,name,cuts):
    req=module.Request()
    req.start=CLOCK()
    watch=Watch(inbox,cuts,req.start)
    error=None
    try:
        pipe.send(name)
        req.receive(watch)
    except Exception as exc:
        error=error_name(exc)
    return describe(req,watch,cuts,error,CLOCK())


def launch(module,tag,spec,sig):
    ctx=mp.get_context("spawn")
    port,child=ctx.Pipe()
    task=ctx.Process(target=worker,args=(child,tag,spec,sig,os.getpid()),daemon=True)
    start=CLOCK()
    info={}
    inbox=None
    try:
        task.start()
        child.close()
        inbox=module.Inbox(port)
        label,stats=inbox.receive(module.LOAD_LIMIT-(CLOCK()-start))
        need(label=="ready","load")
        info.update(stats,cold_wall_s=sec(CLOCK()-start))
        label,t=inbox.receive(module.READ_LIMIT)
        need(label=="input","pcm")
        info.update(wave_build_s=t,startup_and_input_s=sec(CLOCK()-start))
        return (task,port,inbox),info
    except BaseException as exc:
        child.close()
        info.update(error=error_name(exc),wait_s=sec(CLOCK()-start))
        module.reap(task,port,inbox,True)
        if not isinstance(exc,Exception):
            raise
        return None,info


def close(module,session,failed):
    if session:
        task,port,inbox=session
        if not failed:
            try:
                port.send(None)
            except OSError:
                pass
        module.reap(task,port,inbox,failed)
        need(not task.is_alive(),"unreaped_worker")


def not_run(cuts):
    return dict(audio_s=sec(cuts[-1][1]/SR),elapsed_s=None,complete=False,error="not_run",
                expected=len(cuts),returned=0,undelivered_s=sec(cuts[-1][1]/SR),
                issues=[dict(j=None,reason="not_run")],segments=[])


def monotone(texts,positions,cuts,outputs):
    """Longest common subsequence with a hard overlap condition. No emitted letter can count twice."""
    stream="".join(outputs)
    intervals=[(cuts[j][0],cuts[j][1]) for j,s in enumerate(outputs) for _ in s]
    trace=[]
    previous=[0]*(len(stream)+1)
    for pos,(i,_,a,b) in enumerate(positions):
        overlap=[s<b and a<t for s,t in intervals]
        for ch in texts[i]:
            row=[0]
            decision=bytearray(len(stream)+1)
            for k,c in enumerate(stream):
                if overlap[k] and ch==c and previous[k]+1>=max(previous[k+1],row[k]):
                    row.append(previous[k]+1)
                    decision[k+1]=2
                elif row[k]>previous[k+1]:
                    row.append(row[k])
                    decision[k+1]=1
                else:
                    row.append(previous[k+1])
            trace.append((pos,decision))
            previous=row
    counts=[0]*len(positions)
    k=len(stream)
    for pos,d in reversed(trace):
        while k and d[k]==1:
            k-=1
        if k and d[k]==2:
            counts[pos]+=1
            k-=1
    need(sum(counts)==previous[-1],"matching")
    return counts


def cues(texts):
    grams=[[t[k:k+3] for k in range(len(t)-2)] for t in texts]
    freq=Counter(g for line in grams for g in line)
    return [[g for g in parts if freq[g]==1] if len(t)>=4 else []
            for t,parts in zip(texts,grams)]


def detect(n,matched,anchors,window,text):
    if not n:
        return "no_target"
    if n<4:
        return "short_exact" if matched==n and text in window else "short_unresolved"
    if not anchors:
        return "nonunique"
    signal=any(c in window for c in anchors)
    if matched*10>=7*n and signal:
        return "present"
    if not signal and 5*matched<=n and fuzz.partial_ratio(text,window)<60:
        return "possible_loss"
    return "uncertain"


def window(pos,cuts):
    a,b=pos[2:]
    return [j for j,(s,t,_) in enumerate(cuts) if s<b and a<t]


def neighborhood(pos,cuts):
    if len(window(pos,cuts))>1:
        return "cross"
    a,b=pos[2:]
    return "near" if any(min(abs(t-a),abs(t-b))<=.5*SR for _,t,_ in cuts[:-1]) else "away"


def measure(texts,positions,cuts,outputs,record,targets):
    anchors=cues(texts)
    counts=monotone(texts,positions,cuts,outputs)
    labels=[]
    groups=defaultdict(Counter)
    for j,pos in enumerate(positions):
        i,copy,a,b=pos
        overlap=window(pos,cuts)
        if not overlap or max(overlap)>=len(outputs):
            label="undelivered"
        elif any(record["segments"][k]["status"] not in ("ok","silent")
                 or record["segments"][k]["incomplete_check"] for k in overlap):
            label="failed_segment"
        else:
            context="".join(outputs[k] for k in overlap)
            label=detect(len(texts[i]),counts[j],anchors[i],context,texts[i])
        labels.append(label)
        for g in ("all",neighborhood(pos,cuts)):
            groups[g][label]+=1
        if i-1 in targets:
            groups["after_slot"][label]+=1
        if i in targets:
            groups["second" if copy else "before_slot"][label]+=1
        if j in (0,len(positions)-1):
            groups["ends"][label]+=1
    duplicates={}
    for i in targets:
        js=[j for j,p in enumerate(positions) if p[0]==i]
        eligible=sorted({k for j in js for k in window(positions[j],cuts)})
        context="".join(outputs[k] for k in eligible if k<len(outputs))
        n=max((context.count(g) for g in anchors[i]),default=0)
        failed=any(labels[j] in ("failed_segment","undelivered") for j in js)
        copies=sum(labels[j]=="present" for j in js)
        duplicates[i]=dict(expected=len(js),count_capped=min(3,n),supported=copies,
                           usable=bool(anchors[i]) and not failed,
                           both=len(js)==2 and copies==2 and n>=2 and not failed)
    return labels,dict(groups),duplicates


def transitions(first,other,subset):
    return dict(Counter(first[i]+">"+other[i] for i in subset))


def content(rows,targets,jobs,cuts,records,outputs):
    solo=[f"solo{i:02d}" for i in range(len(rows))]
    ref=[x["ref"] for x in rows]
    isolated=["".join(outputs[k]) if records[k]["complete"] else "" for k in solo]
    solo_ref=[]
    for t,v,g,k in zip(ref,isolated,cues(ref),solo):
        solo_ref.append(detect(len(t),monotone([t],[(0,0,0,len(jobs[k][0]))],cuts[k],outputs[k])[0],g,v,t)
                        if records[k]["complete"] else "failed_segment")
    result=dict(solo_ref=solo_ref,solo_ref_counts=dict(Counter(solo_ref)))
    for basis,texts in (("ref",ref),("isolated",isolated)):
        detail={}
        for k in STREAMS:
            pos=jobs[k][1]
            labels,groups,repeats=measure(texts,pos,cuts[k],outputs[k],records[k],targets)
            detail[k]=dict(groups=groups,labels=labels,repeats=repeats,
                           first_occurrence=[v for v,p in zip(labels,pos) if not p[1]])
        plain=detail["plain"]["first_occurrence"]
        pause=detail["pause"]["first_occurrence"]
        paired=dict(all_pause=transitions(plain,pause,range(len(rows))),
                    after_pause=transitions(plain,pause,[i+1 for i in targets]))
        if basis=="ref":
            paired["solo_to_plain"]=transitions(solo_ref,plain,range(len(rows)))
        each=[]
        for i in targets:
            p,z,t=(detail[k]["repeats"][i] for k in STREAMS)
            if not all(g["usable"] for g in (p,z,t)):
                label="not_scorable"
            elif p["count_capped"]>=2 or z["count_capped"]>=2:
                label="cue_repeated_in_control"
            elif not p["supported"] or not z["supported"]:
                label="not_stable_when_single"
            elif t["both"]:
                label="both_supported"
            elif t["count_capped"]==1 and t["supported"]<=1:
                label="possible_collapse"
            elif not t["count_capped"]:
                label="no_cue_in_repeat"
            else:
                label="uncertain"
            each.append(dict(unit=i,outcome=label))
        result[basis]=dict(stream=detail,paired=paired,repeat_cases=each,
                           repeats=dict(Counter(q["outcome"] for q in each)))
    return result


def stress(tag,spec,sig,module,rows,targets,jobs,cuts,progress):
    start=CLOCK()
    loads,records,outputs=[],{},{}
    session=None
    restarts=0
    try:
        for name in jobs:
            progress(tag,name,len(records))
            if not session and restarts<=1:
                session,info=launch(module,tag,spec,sig)
                loads.append(dict(before=name,**info))
                if not session:
                    restarts=2
            if not session:
                records[name],outputs[name]=not_run(cuts[name]),[]
                continue
            run,words=request(module,session[1],session[2],name,cuts[name])
            records[name],outputs[name]=run,words
            if run["error"]:
                close(module,session,True)
                session=None
                restarts+=1
    finally:
        close(module,session,False)
    end=CLOCK()
    evaluation=content(rows,targets,jobs,cuts,records,outputs)
    segments=[(k,x) for k,r in records.items() for x in r["segments"]]
    def top(items):
        return sorted((dict(job=k,j=x["j"],wall_s=x["wall_s"],status=x["status"])
                       for k,x in items),key=lambda r:-r["wall_s"])[:5]
    def peak(key):
        return max((x[key] for k,x in segments), default=None)
    return dict(tag=tag,loads=loads,wall_with_startup_and_cleanup_s=sec(end-start),
                cpu_evaluation_wall_s=sec(CLOCK()-end),records=records,content=evaluation,
                issues=[dict(job=k,error=r["error"],issues=r["issues"]) for k,r in records.items()
                        if not r["complete"]],
                slowest_stream_segments=top([(k,x) for k,x in segments if k in STREAMS]),
                slowest_solo_segments=top([(k,x) for k,x in segments if k not in STREAMS]),
                slow_5s=[dict(job=k,j=x["j"],wall_s=x["wall_s"]) for k,x in segments if x["wall_s"]>=5],
                peak_gpu_mib=peak("peak_gpu_mib"),reserved_gpu_mib=peak("reserved_gpu_mib"),
                peak_rss_mib=peak("peak_rss_mib"))


def parallel(done,summary):
    common=[i for i in range(summary["n"]) if all(
            z["content"]["solo_ref"][i]=="present" for z in done.values())]
    scores={}
    for name in STREAMS:
        units=summary["stream"][name]["positions"]
        allowed=[j for j,(i,_) in enumerate(units) if i in common]
        scores[name]={tag:dict(Counter(z["content"]["ref"]["stream"][name]["labels"][j]
                                      for j in allowed)) for tag,z in done.items()}
    anomalies=sorted({(k,v["j"]) for z in done.values() for k,r in z["records"].items()
                      for v in r["segments"] if v["wall_s"]>=5 or v["status"] not in ("ok","silent")
                      or v["incomplete_check"] or v["first_stop"]})
    for z in done.values():
        for k,r in z["records"].items():
            if r.get("pending_segment") is not None:
                anomalies.append((k,r["pending_segment"]))
    table=[]
    for k,j in sorted(set(anomalies)):
        parallel_cases={}
        for tag,z in done.items():
            r=z["records"][k]
            if j<len(r["segments"]):
                v=r["segments"][j]
                case=dict(status=v["status"],s=v["wall_s"],first_stop=v["first_stop"],
                          recovered=v["recovered"],incomplete_check=v["incomplete_check"])
            else:
                case=dict(status=r["error"] or "not_returned",
                          s=r.get("pending_s") if j==r.get("pending_segment") else None)
            parallel_cases[tag]=case
        table.append(dict(job=k,j=j,parallel=parallel_cases))
    return dict(common_solo_ref_n=len(common),on_common_solo_ref=scores,exceptional_segments=table)


def unpack(obj,binding,tag):
    z=obj["report"]
    need(obj["binding"]==binding and z["tag"]==tag and obj["sha256"]==seal(z),"receipt")
    return z


def run(args,folder):
    t=CLOCK()
    doc,reg=register(args.authorization)
    module=supervisor(DELIVERY/"transcribe.py")
    verified=CLOCK()
    import engine
    rows,targets,jobs,cuts,sig=material(engine)
    source=Counter(x["group"] for x in rows)
    plan=dict(n=len(rows),source=dict(source),targets=targets,order=[x["group"] for x in rows],
              stream={k:dict(seconds=sec(len(jobs[k][0])/SR),
                    positions=[[i,c] for i,c,_,_ in jobs[k][1]],
                    zone=[neighborhood(p,cuts[k]) for p in jobs[k][1]],
                    cuts=[[sec(a/SR),sec(b/SR),h] for a,b,h in cuts[k]]) for k in STREAMS})
    binding=dict(protocol="MA01",auth=args.authorization,script=sha(HERE),cache=CACHE_SHA,pcm_and_plan=sig,
                 deployed=sha(DELIVERY/"MODEL.json"),models={k:doc["all_models"][k] for k in TAGS})
    bfile=folder/"binding.json"
    if bfile.exists():
        need(json.loads(bfile.read_bytes())==binding,"changed_plan")
    else:
        need(not any(p.name!="guard" for p in folder.iterdir()),"not_empty")
        atomic(bfile,binding)
    prepare=dict(registration_wall_s=sec(verified-t),input_and_plan_wall_s=sec(CLOCK()-verified))
    done={}
    for tag in [k for k in doc["order"] if k in TAGS]:
        receipt=folder/(tag+".receipt.json")
        if receipt.exists():
            done[tag]=unpack(json.loads(receipt.read_bytes()),binding,tag)
            continue
        if args.only and args.only!=tag:
            continue
        previous=sorted(folder.glob(tag+".attempt.*.json"))
        need(not previous or args.resume,"explicit_resume_required")
        attempt=folder/(tag+".attempt.%03d.json"%(len(previous)+1))
        def progress(label,name,n):
            atomic(attempt,dict(tag=label,stage=name,completed_requests=n,ts=time.time()))
        progress(tag,"identity",0)
        tick=CLOCK()
        frozen=doc["manifest"][tag]
        if tag!="new":
            need(reg.c.describe(*frozen["spec"])==frozen["model"],"baseline_identity")
        identity_s=sec(CLOCK()-tick)
        print("[MA01] begin",tag,"requests",len(jobs),flush=True)
        report=stress(tag,frozen["spec"],sig,module,rows,targets,jobs,cuts,progress)
        report["identity_check_wall_s"]=identity_s
        report["attempt"]=len(previous)+1
        report["setup_this_invocation"]=prepare
        report=json.loads(canon(report))
        envelope=dict(binding=binding,report=report,sha256=seal(report))
        if any(v["error"]=="not_run" for v in report["records"].values()):
            atomic(attempt,envelope)
            raise Check("unattempted_requests_resume_required")
        atomic(receipt,envelope)
        done[tag]=unpack(json.loads(receipt.read_bytes()),binding,tag)
        progress(tag,"receipt",len(jobs))
        print("[MA01] receipt",tag,"issues",len(report["issues"]),"sha256",sha(receipt),flush=True)
    if set(done)==set(TAGS):
        doc=dict(binding=binding,plan=plan,models=done,comparison=parallel(done,plan))
        final=folder/"summary.json"
        if final.exists():
            need(json.loads(final.read_bytes())==doc,"final_receipt_mismatch")
        else:
            atomic(final,doc)
        print("[MA01] completed",sha(final),flush=True)
    else:
        print("[MA01] pending",sorted(set(TAGS)-set(done)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--authorization")
    parser.add_argument("--only",choices=TAGS)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    need(re.fullmatch("[a-f0-9]{64}",args.authorization or "") and __debug__ and
         P.cwd()==ROOT/"tt_asr_R01" and socket.gethostname()=="autodl-container-d9d74196c3-fc583f1c",
         "deployment_only")
    import fcntl
    os.umask(0o077)
    folder=P("runs/R03_MA01")
    need(not folder.is_symlink() and folder.parent.resolve(strict=True)==folder.parent.absolute(),"output")
    folder.mkdir(mode=0o700,exist_ok=True)
    need(not any(p.is_symlink() for p in folder.iterdir()),"links")
    with (folder/"guard").open("ab") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,folder)


def self_test():
    module=supervisor((HERE.parents[2]/"11_最终交付"/"R03"/"transcribe.py")
                      if os.name=="nt" else DELIVERY/"transcribe.py")
    words=["海边从早到晚都是风","学生拿起彩色水笔","桌上放着一碗粥","花园里面有蝴蝶飞"]
    units=[np.full((i+2)*4000,i+1,dtype=np.float32) for i in range(4)]
    jobs={k:assemble(units,[1],k) for k in STREAMS}
    need(len(jobs["pause"][0])==len(jobs["twice"][0]),"length")
    need(all(len(w)==p[-1][3] for w,p in jobs.values()),"slots")
    def test(key,parts,mode="ok"):
        wave,pos=jobs[key]
        cuts=[(0,len(wave),False)]
        return measure(words,pos,cuts,["".join(parts)],
                       dict(segments=[dict(status=mode,incomplete_check=False)]),[1])
    a,b,c=test("plain",words)
    need(a==["present"]*4 and c[1]["count_capped"]==1,"intact")
    a,b,c=test("pause",[words[0],words[1],words[-1]])
    need(a[2]=="possible_loss","omission")
    a,b,c=test("twice",words)
    need(c[1]["supported"]<=1 and not c[1]["both"] and c[1]["count_capped"]==1,"collapsed")
    a,b,c=test("twice",words[:2]+words[1:])
    need(c[1]["both"] and len(a)==5,"twice")
    need(test("plain",words,"cap")[0]==["failed_segment"]*4,"failed")
    cuts=[(0,10,True),(10,20,False)]
    pos=[(0,0,0,8),(1,0,8,15),(2,0,15,20)]
    present=[dict(status="ok",incomplete_check=False)]*2
    x=measure(words[:3],pos,cuts,[words[0]+words[1][:3],words[1][3:]+words[2]],
              dict(segments=present),[])[0]
    need(x==["present"]*3 and neighborhood(pos[1],cuts)=="cross","crossing")
    x=measure(words[:3],pos,cuts,[words[0]],dict(segments=present[:1]),[])[0]
    need(x[1:]==["undelivered"]*2,"partial")
    need(monotone(words[:3],pos,cuts,[words[2],words[0]])[0]<len(words[0]),"wrong_zone")
    synthetic=[dict(key=str(i),group=SOURCES[i%len(SOURCES)],duration=5.,
                    ref="生动活泼的词"+str(i)) for i in range(60)]
    plan=pick(synthetic)
    need(plan==pick(synthetic[::-1]) and len(plan[0])==30 and len(plan[1])==4,"selection")
    class Port:
        def send(self,item):
            pass
    class Sim:
        def __init__(self,events):
            self.events=iter(events)
        def receive(self,limit):
            event=next(self.events)
            if event=="timeout":
                raise TimeoutError
            return event
    span=[(0,SR,False),(SR,SR*2,False)]
    event=dict(status="ok",hyp=words[0],elapsed=.2,peak_gpu_mib=123,reserved_gpu_mib=234,peak_rss_mib=321)
    init=[("begin",0,2,0.,1.),("result",event),("begin",1,2,1.,2.)]
    r,output=request(module,Port(),Sim(init+["timeout"]),"plain",span)
    need(output==words[:1] and not r["complete"] and r["error"]=="external_timeout"
         and r["undelivered_s"]==1 and r["pending_segment"]==1,"timeout_prefix")
    r,output=request(module,Port(),Sim(init+[("result",event),("done",)]),"plain",span)
    need(r["complete"] and r["first_result_s"] is not None and r["returned"]==2,"return")
    need(all(w not in canon(r) for w in words),"no_text")
    # Whole route through real Request validation, analysis, JSON, and common-denominator summary.
    suite={f"solo{i:02d}":(w,[(i,0,0,len(w))]) for i,w in enumerate(units)}
    suite.update(jobs)
    spans={k:[(0,len(w),False)] for k,(w,_) in suite.items()}
    class SimTask:
        pid=None
        def is_alive(self):
            return False
    class SimPipe:
        def send(self,name):
            if name is None:
                return
            wave,where=suite[name]
            result=dict(event,hyp="".join(words[i] for i,_,_,_ in where))
            self.events=iter([("begin",0,1,0.,len(wave)/SR),("result",result),("done",)])
        def receive(self,limit):
            return next(self.events)
        def close(self):
            pass
    # A stub for transport only, with the deployment Request unchanged.
    stub=SimpleNamespace(Request=module.Request,reap=lambda *a:None)
    port=SimPipe()
    original=globals()["launch"]
    try:
        globals()["launch"]=lambda *a:((SimTask(),port,port),{})
        reports={}
        for tag in TAGS:
            out=stress(tag,None,None,stub,[dict(ref=w) for w in words],[1],suite,spans,lambda *a:None)
            reports[tag]=json.loads(canon(out))
            need(not out["issues"] and out["content"]["ref"]["repeats"]=={"both_supported":1},"aggregate")
            need(all(w not in canon(out) for w in words),"no_private_text")
    finally:
        globals()["launch"]=original
    info=dict(n=4,stream={k:dict(positions=[[i,c] for i,c,_,_ in jobs[k][1]]) for k in STREAMS})
    check=parallel(reports,info)
    need(check["common_solo_ref_n"]==4 and
         check["on_common_solo_ref"]["twice"]["new"]["present"]==5,"common")
    obj=dict(binding="synthetic",report={"tag":"new"})
    obj["sha256"]=seal(obj["report"])
    unpack(obj,"synthetic","new")
    obj["report"]["x"]=1
    try:
        unpack(obj,"synthetic","new")
    except Check:
        pass
    else:
        raise Check("tamper")
    print("[MA01] synthetic checks passed")


if __name__=="__main__":
    try:
        main()
    except Check as e:
        print("[MA01] blocked",str(e),file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print("[MA01] blocked",type(e).__name__,file=sys.stderr)
        sys.exit(2)
