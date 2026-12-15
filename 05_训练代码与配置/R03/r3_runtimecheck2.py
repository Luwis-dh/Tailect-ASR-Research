"""R03 post-export runtime acceptance. Read only dev1 and the unique long_validation file.
No additional model deadline, forced partial completion, transcript logging or test modes.
"""
import argparse, collections, hashlib, json, math, os, queue, re, shutil
import subprocess, sys, tempfile, threading, time, unicodedata
from pathlib import Path as P

SR=16000
DEV1="16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8"
HERE=P(__file__).resolve()
NOW=time.monotonic
STATUSES={"ok","silent","timeout","repeat","cap","error","empty","incomplete","partial"}
ERRORS={"TimeOut","TimeoutError","timeout","worker_exit","RuntimeError","TypeError",
        "ValueError","FileNotFoundError","LibsndfileError","OSError","EOFError","BrokenPipeError",
        "JSONDecodeError","MemoryError","OutOfMemoryError","ImportError","ModuleNotFoundError"}

class CheckError(ValueError):
    pass

def need(ok,code):
    if not ok:raise CheckError(code)

def canonical(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)

def sha(p):
    with P(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()

def write(p,obj):
    fd,tmp=tempfile.mkstemp(dir=p.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf8") as f:f.write(canonical(obj)+"\n")
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def load(p):
    return json.loads(P(p).read_text(encoding="utf-8-sig"))

def clean(s):
    raw=unicodedata.normalize("NFKC",s).casefold()
    raw=re.sub(r"\[\s*(?:听不清|不确定)\s*\]","",raw)
    return "".join(c for c in raw if c.isalnum())

def bounded(x):
    return round(float(x),6) if type(x) in (int,float) and math.isfinite(x) and x>=0 else None

def safe(v,allowed):
    if v is None or v=="":return None
    return v if isinstance(v,str) and v in allowed else "other"

def quantile(values,q):
    data=sorted(x for x in values if x is not None)
    if not data:return None
    h=(len(data)-1)*q
    i=int(h)
    return round(data[i]+(data[min(i+1,len(data)-1)]-data[i])*(h-i),6)

def tails(xs):
    return {k:quantile(xs,q) for k,q in [("p50",.50),("p90",.90),("p95",.95),("p99",.99),("max",1.)]}

def verify_delivery(root):
    need(root.is_dir() and root.is_absolute(),"delivery_directory")
    required=("engine.py","r3_stream.py","r3_reviewengine.py","test_supervision.py","run.sh","session.py","transcribe.py","requirements.lock","policy.json","MODEL.json",
              "qwen_asr/__init__.py","model/config.json","runtime/bin/python")
    for name in required:
        p=root/name
        need(p.is_file() and (name=="runtime/bin/python" or p.resolve().is_relative_to(root)),"bundle_files")
    need(os.access(root/"runtime/bin/python",os.X_OK),"bundle_runtime")
    meta=load(root/"MODEL.json")
    model=meta["model"]
    need(isinstance(model,dict) and any(k.endswith(".safetensors") for k in model),"model_index")
    n=0
    for directory,table in [(root/"model",model),(root,meta.get("script",{}))]:
        for rel,digest in table.items():
            p=directory/rel
            need(not P(rel).is_absolute() and p.resolve().is_relative_to(directory) and p.is_file(),"bundle_path")
            need(sha(p)==digest,"bundle_digest")
            n+=1
    shards={f.name for f in (root/"model").glob("*.safetensors")}
    need(shards=={f for f in model if f.endswith(".safetensors")},"unlisted_shards")
    return dict(manifest_sha256=sha(root/"MODEL.json"),model_digest=fingerprint(model),files_checked=n,
                required_sha256={s:sha(root/s) for s in required if s!="runtime/bin/python"},
                model_bytes=sum((root/"model"/f).stat().st_size for f in model),
                local_code=fingerprint(sorted((f.relative_to(root).as_posix(),sha(f)) for f in (root/"qwen_asr").rglob("*.py"))))

# Restrict just the new interpreter and its descendants, never change the host.
# libseccomp may be absent. Report that case explicitly instead of claiming isolation.
LAUNCHER=r"""
import ctypes as c, os, sys
flag="unavailable"
try:
    class Cmp(c.Structure):
        _fields_=[("arg",c.c_uint),("op",c.c_uint),("value",c.c_uint64),("other",c.c_uint64)]
    lib=c.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype=c.c_void_p
    ctx=c.c_void_p(lib.seccomp_init(c.c_uint(0x7fff0000)))
    if not ctx.value:raise RuntimeError()
    nr=lib.seccomp_syscall_resolve_name(b"socket")
    if nr<0:raise RuntimeError()
    for family in (2,10,17):
        if lib.seccomp_rule_add(ctx,c.c_uint(0x00050001),nr,1,Cmp(0,4,family,0)):raise RuntimeError()
    if lib.seccomp_load(ctx):raise RuntimeError()
    flag="inet_socket_denied"
    lib.seccomp_release(ctx)
except Exception:
    pass
with open(os.environ["RC_MARK"]+"/sandbox","w") as f:f.write(flag)
os.execv(sys.argv[1],sys.argv[1:])
"""

# Only anonymous counters are written. No stack traces, text, data paths, or hostnames.
SITE=r"""
import sys as _s, os as _o, time as _t, threading as _th, resource as _resource
_base=_o.environ["RC_ROOT"]
_log=_o.environ["RC_MARK"]+"/"+str(_o.getpid())+".events"
_seen=set()
def _record(v):
    with open(_log,'a') as f:f.write(v+"\n")
def _audit(event,args):
    if event in ("socket.connect","socket.sendto","socket.bind"):
        if getattr(args[0],"family",0) in (2,10,17):
            _record("blocked");raise PermissionError("offline")
    if event in ("socket.getaddrinfo","socket.gethostbyname","socket.gethostbyaddr","socket.getnameinfo"):
        _record("blocked");raise PermissionError("offline")
    if event!="exec":return
    name=getattr(args[0],"co_filename","")
    for k,rel in (("engine","/engine.py"),("qwen","/qwen_asr/__init__.py"),("torch","/torch/__init__.py"),("transformers","/transformers/__init__.py")):
        if k in _seen or not name.endswith(rel):continue
        path=_o.path.realpath(name)
        if k=="engine" and path!=_base+rel:continue
        ok=path==_base+rel if k in ("engine","qwen") else path.startswith(_base+"/runtime/")
        _seen.add(k);_record(k+("_local" if ok else "_outside"))
_s.addaudithook(_audit)
_record("active" if _o.path.realpath(_s.prefix)==_base+"/runtime" else "wrong_prefix")
def _sample():
    prev=None
    while True:
        _t.sleep(.3)
        try:
            rss=int(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)
            t=_s.modules.get("torch")
            gpu=res=total=0
            if t is not None and getattr(t,"cuda",None) and t.cuda.is_initialized():
                gpu=t.cuda.max_memory_allocated()//1048576
                res=t.cuda.max_memory_reserved()//1048576
                total=t.cuda.get_device_properties(0).total_memory//1048576
            row=(rss,gpu,res,total)
            if row!=prev:
                _record("mem %d %d %d %d"%row)
                prev=row
        except Exception:
            pass
_th.Thread(target=_sample,daemon=True).start()
"""

def environment(root,tmp,role):
    mark=tmp/role
    mark.mkdir(mode=0o700)
    for sub in ("home","hf","cache","temp"):(mark/sub).mkdir(mode=0o700)
    (mark/"sitecustomize.py").write_text(SITE,encoding="utf8")
    env={k:os.environ[k] for k in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","LD_LIBRARY_PATH","CUDA_HOME") if k in os.environ}
    env.update(RC_ROOT=str(root),RC_MARK=str(mark),PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(mark),HOME=str(mark/"home"),TMPDIR=str(mark/"temp"),HF_HOME=str(mark/"hf"),
        XDG_CACHE_HOME=str(mark/"cache"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",PATH="/usr/bin:/bin",LANG="C.UTF-8",LC_ALL="C.UTF-8")
    return env,mark

def evidence(mark):
    events=collections.Counter();rss=gpu=res=total=0;workers=0
    for f in mark.glob("*.events"):
        seen=set()
        for line in f.read_text().splitlines():
            if line.startswith("mem "):
                a,b,c,d=map(int,line.split()[1:])
                rss=max(a,rss);gpu=max(gpu,b);res=max(res,c);total=max(total,d)
            elif line in {"active","wrong_prefix","blocked"} or line in {
                    k+"_"+s for k in ("engine","qwen","torch","transformers") for s in ("local","outside")}:
                seen.add(line);events[line]+=1
        if {"engine_local","qwen_local","torch_local","transformers_local","active"}<=seen:workers+=1
    sandbox=(mark/"sandbox").read_text() if (mark/"sandbox").exists() else ""
    return dict(socket_filter=sandbox=="inet_socket_denied",audit_hooks=events["active"],bundle_workers=workers,
                wrong_prefix=events["wrong_prefix"],network_events_blocked=events["blocked"],
                outside_imports=sum(v for k,v in events.items() if k.endswith("_outside")),
                peak_process_rss_mib=round(rss/1024,2) if rss else None,peak_torch_alloc_mib=gpu or None,
                peak_torch_reserved_mib=res or None,device_mib=total or None)


class Observer:
    """Stage heartbeats only. Product timeouts are not changed or substituted."""
    def __init__(self,root,tmp,out,role,cmd):
        env,self.mark=environment(root,tmp,role)
        self.out=out;self.role=role;self.control=queue.Queue();self.begins=0;self.first=None
        self.started=NOW()
        self.proc=subprocess.Popen([str(root/"runtime/bin/python"),"-I","-B","-S","-c",LAUNCHER,*map(str,cmd)],
            cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        def read_stream(pipe,stdout):
            try:
                for raw in pipe:
                    if stdout:self.control.put(("answer",raw,NOW()))
                    elif raw.startswith(b"ready "):self.control.put(("ready",None,NOW()))
                    elif raw.startswith("片段 ".encode()):
                        self.begins+=1
                        if self.first is None:self.first=NOW()-self.started
            finally:
                if stdout:self.control.put(("eof",None,NOW()))
                pipe.close()
        self.threads=[threading.Thread(target=read_stream,args=(p,x),daemon=True)
                      for p,x in ((self.proc.stderr,False),(self.proc.stdout,True))]
        for t in self.threads:t.start()

    def heartbeat(self,alias,t):
        write(self.out/"progress.json",dict(stage=self.role,case=alias,wait_seconds=round(NOW()-t,3),
                                           segment_begins=self.begins,ts=time.time()))

    def wait(self,alias,t):
        self.heartbeat(alias,t)
        while True:
            try:
                key,packet,self.arrival=self.control.get(timeout=2.)
                return key,packet
            except queue.Empty:self.heartbeat(alias,t)

    def ask(self,alias,payload):
        t=NOW()
        try:
            self.proc.stdin.write((canonical(payload)+"\n").encode());self.proc.stdin.flush()
            key,event=self.wait(alias,t)
        except (BrokenPipeError,OSError):
            key,event,self.arrival="eof",None,NOW()
        return key,event,self.arrival-t

    def close(self):
        try:self.proc.stdin.close()
        except (OSError,BrokenPipeError):pass
        while self.proc.poll() is None:
            try:self.proc.wait(timeout=2.)
            except subprocess.TimeoutExpired:self.heartbeat("closing",self.started)
        for t in self.threads:t.join()
        return dict(exit=self.proc.returncode,process_wall=round(NOW()-self.started,5),
                    begin_reports=self.begins,first_begin_s=bounded(self.first),**evidence(self.mark))

def parse(raw):
    try:
        obj=json.loads(raw)
        return obj if isinstance(obj,dict) else None
    except Exception:return None

def describe(alias,obj,wall,seconds,kind):
    valid=bool(obj and isinstance(obj.get("text"),str) and type(obj.get("complete"))==bool)
    fail=kind=="invalid"
    obj=obj if valid else {}
    transcript=obj.get("text","")
    complete=obj.get("complete",False)
    error=safe(obj.get("error"),ERRORS)
    rows=obj.get("segments",[])
    if not isinstance(rows,list):rows=[];valid=False
    segments=[];cursor=0.;continuous=True;chain=True
    for row in rows:
        if not isinstance(row,dict):
            valid=False
            continue
        status=safe(row.get("status"),STATUSES)
        begin=bounded(row.get("start"));end=bounded(row.get("end"));ok=status in ("ok","silent") and not row.get("check_incomplete") and not (status=="ok" and row.get("empty"))
        if not(ok and begin is not None and end is not None and end>begin and abs(cursor-begin)<=.0002):
            continuous=False
        if continuous:cursor=end
        chain=chain and isinstance(row.get("hyp"),str)
        segments.append(dict(status=status,begin=begin,end=end,elapsed=bounded(row.get("elapsed")),
            tokens=bounded(row.get("tokens")),warning=bool(row.get("boundary_start") or row.get("boundary_end")),
            pause_recheck=bool(row.get("pause_check")),pause_repair=bool(row.get("used_parts")),
            pause_incomplete=bool(row.get("check_incomplete")),first_stop=safe(row.get("first_stop"),STATUSES),
            recovered=bool(row.get("recovered")),conflict=bool(row.get("critical_conflict")),
            extra_tokens=bounded(row.get("retry_tokens"))))
    timeline=bool(segments and seconds is not None and continuous and abs(cursor-seconds)<=.0002)
    chain=bool(chain and len(rows)==len(segments) and transcript=="\n".join(r["hyp"] for r in rows))
    clean_text=clean(transcript)
    rejected=bool(valid and not complete and error and
        (not clean_text or transcript.strip()=="[听不清]（处理未完成，剩余音频未识别）"))
    passed=(rejected if fail else bool(valid and complete and not error and chain and timeline and
        (not clean_text if kind=="silence" else (kind=="latency" or clean_text))))
    elapsed=[v["elapsed"] for v in segments if v["elapsed"] is not None]
    return dict(case=alias,kind=kind,valid_json=valid,passed=passed,duration=bounded(seconds),
        wall_s=bounded(wall),elapsed_reported=bounded(obj.get("elapsed")),load_reported=bounded(obj.get("load_seconds")),
        complete=complete,error=error,timeline=timeline,joined=chain,chars=len(clean_text),
        marked=bool(re.search(r"\[(听不清|不确定)\]",transcript)),
        completed_prefix_s=bounded(cursor),unresolved_s=bounded(max(0,seconds-cursor)) if seconds is not None else None,
        max_segment_s=max(elapsed,default=None),rtf=bounded(wall/seconds) if seconds and wall is not None else None,
        segments=segments),transcript

def linked(first,second):
    if not first or not second:return dict(available=False)
    a,u=first;b,v=second
    valid=a["passed"] and b["passed"]
    return dict(available=valid,exact=bool(valid and u==v),normalized=bool(valid and clean(u)==clean(v)),
                status_and_bounds_equal=bool(valid and [[z[k] for k in ("begin","end","status")] for z in a["segments"]]
                    ==[[z[k] for k in ("begin","end","status")] for z in b["segments"]]))

def case_plan(ac,sp,folder,panel):
    import soundfile as sf
    import numpy as np
    need(ac.digest(sp.PART/"dev1.ids")==DEV1,"wrong_dev1")
    dev=sp.subset("dev1")
    need(len(dev)==487 and len({r["id"] for r in dev})==487,"dev1_count")
    # Prefer the two prior R02 smoke anchors, subject to the source and duration guards.
    def choose(name,idx):
        pool=[r for r in dev if r["group"]==name and clean(r["ref"]) and .35<=r["sec"]<=7.]
        if name=="magic":pool=[r for r in pool if r["sec"]>=1.8 and len(clean(r["ref"]))>=5]
        else:pool=[r for r in pool if len(clean(r["ref"]))<=4]
        need(pool,"no_anchor")
        return min(pool,key=lambda r:(r["id"]!="validation-"+str(idx),fingerprint(r["id"])))
    a=choose("magic",2071);b=choose("yubao_sentence",4245)
    lines=(ac.D/"long_validation.jsonl").read_text(encoding="utf-8-sig").splitlines()
    need(len(lines)==1,"long_validation_count")
    long_audio=json.loads(lines[0])["audio"]
    def audio(p):
        path=P(p).resolve(strict=True)
        need(path.is_relative_to(ac.D.resolve()) and path.is_file(),"wrong_data_root")
        info=sf.info(path)
        need(info.samplerate==SR and info.channels==1 and info.frames>0,"expected_full_16k_mono")
        return path,info.frames/SR
    long_path,duration=audio(long_audio)
    need(duration>30,"expected_long_recording")
    # A private alias is the only audio path appearing in process arguments.
    alias=folder/"full.wav"
    shutil.copyfile(long_path,alias)
    need(sha(alias)==sha(long_path),"incomplete_long_copy")
    rows=[]
    def add(key,kind,p,sec):
        rows.append((key,kind,{"audio":str(p)},sec))
    pa,sa=audio(a["a"]);pb,sb=audio(b["a"])
    add("short","short",pa,sa);add("lex","yubao",pb,sb)
    add("long","long",alias,duration)
    add("short_again","short",pa,sa);add("lex_again","yubao",pb,sb)
    x,y=ac.read_audio(pa),ac.read_audio(pb)
    def zeros(n):return np.zeros(n,dtype=np.float32)
    def synth(name,kind,items):
        z=np.concatenate(items)
        p=folder/(name+".wav")
        sf.write(p,z,SR,subtype="FLOAT")
        need(np.array_equal(sf.read(p,dtype="float32")[0],z),"waveform_changed")
        add(name,kind,p,len(z)/SR)
    synth("repeat","repeat",[x,zeros(20000),x])
    # Force the 25 s planner to choose a boundary between two intact utterances.
    left=round(23.6*SR)
    synth("edge","edge",[zeros(left-len(x)),x,zeros(19200),y,zeros(2*SR)])
    synth("silence","silence",[zeros(2*SR)])
    synth("silence_long","silence",[zeros(27*SR)])
    pool=sp.latency(dev) if panel=="latency" else []
    if panel=="all":pool=dev
    need(all(r["id"] in {t["id"] for t in dev} for r in pool),"out_of_dev1")
    for j,r in enumerate(pool,1):
        p,sec=audio(r["a"])
        add("L%03d"%j,"latency",p,sec)
    rows.append(("bad_type","invalid",{"audio":False},None))
    add("missing","invalid",folder/"absent.wav",None)
    broken=folder/"invalid.wav"
    broken.write_bytes(b"invalid audio fixture\n")
    add("bad_header","invalid",broken,None)
    add("recovery","recovery",pa,sa)
    return rows,dict(dev1=DEV1,anchors=fingerprint([a["id"],b["id"]]),prior_short=a["id"]=="validation-2071",
                     prior_lex=b["id"]=="validation-4245",latency_n=len(pool),
                     latency_signature=fingerprint([r["id"] for r in pool]),long_full_copy_checked=True,
                     boundary_gap=[left/SR,(left+19200)/SR])


def diagnostic(data,plan):
    rows={k:v[0] for k,v in data.items()}
    repeat={"cold_warm_long":linked(data.get("cold_long"),data.get("long")),
            "short_after_long":linked(data.get("short"),data.get("short_again")),
            "lex_after_long":linked(data.get("lex"),data.get("lex_again")),
            "short_after_invalid":linked(data.get("short"),data.get("recovery"))}
    def get(name):
        if name in data and rows[name]["passed"]:return clean(data[name][1])
        return ""
    a,b,ab,aa=(get(k) for k in ("short","lex","edge","repeat"))
    cuts=[v["end"] for v in rows.get("edge",{}).get("segments",[])[:-1] if v["end"] is not None]
    low,high=plan["boundary_gap"]
    stress=dict(duplicate_anchor_count=aa.count(a) if a and aa else None,
                edge_has_pause_cut=any(low<=v<=high for v in cuts),
                edge_preserves_both_in_order=(a in ab and b in ab.split(a,1)[1]) if a and b and ab else None)
    panel=[v for v in rows.values() if v["kind"]=="latency"]
    observed=[v for v in panel if v["wall_s"] is not None]
    slow=[v["case"] for v in observed if v["wall_s"]>=2.]
    tail=dict(n=len(panel),observed=len(observed),completed=sum(v["complete"] for v in panel),
              blank=sum(v["valid_json"] and not v["chars"] for v in panel),
              wall_s=tails([v["wall_s"] for v in observed]),rtf=tails([v["rtf"] for v in observed]),
              successful_wall_s=tails([v["wall_s"] for v in observed if v["passed"]]),
              wall_threshold_counts={str(t):sum(v["wall_s"]>=t for v in observed) for t in (1,2,5,10,20)},
              at_least_2s=slow,worst=[v["case"] for v in sorted(observed,key=lambda t:-t["wall_s"])[:8]])
    return dict(replays=repeat,stress=stress,latency=tail,
                failed_checks=[k for k,v in rows.items() if not v["passed"]],
                not_completed=[k for k,v in rows.items() if not v["complete"] and v["kind"]!="invalid"],
                incomplete_pause_checks=[k for k,v in rows.items() if any(q["pause_incomplete"] for q in v["segments"])],
                marked_boundaries=[k for k,v in rows.items() if any(q["warning"] for q in v["segments"])],
                blank_speech=[k for k,v in rows.items() if v["kind"] not in ("invalid","silence") and v["valid_json"] and not v["chars"]])

def test_runtime(root,out,tmp,cases,plan,binding):
    data={};resources={}
    def record(alias,obj,wall,sec,kind,transport):
        data[alias]=describe(alias,obj,wall,sec,kind)
        v=data[alias][0]
        v["transport"]="malformed" if transport=="answer" and not v["valid_json"] else transport
        write(out/"cases.json",{k:u[0] for k,u in data.items()})
        if kind!="latency" or not v["passed"] or (wall and wall>=2):
            print("[CASE]",alias,v["passed"],v["wall_s"],len(v["segments"]),v["error"],flush=True)
    name,kind,source,duration=next(r for r in cases if r[0]=="long")
    cli=Observer(root,tmp,out,"cli",["/bin/bash",root/"run.sh",source["audio"],"--json"])
    try:
        key,event=cli.wait("cold_long",cli.started)
        obj=parse(event) if key=="answer" else None
    finally:
        resources["cli"]=cli.close()
    record("cold_long",obj,resources["cli"]["process_wall"],duration,"cold",key)
    worker=Observer(root,tmp,out,"session",[root/"runtime/bin/python","-B","-u",root/"session.py"])
    try:
        key,_=worker.wait("session_ready",worker.started)
        ready=bounded(NOW()-worker.started) if key=="ready" else None
        available=ready is not None
        for name,kind,payload,seconds in cases:
            if available:
                key,event,wall=worker.ask(name,payload)
                available=key=="answer"
                packet=parse(event) if available else None
                if packet is None:available=False
            else:
                packet=None;wall=None;key="not_attempted"
            record(name,packet,wall,seconds,kind,key)
    finally:
        resources["session"]=worker.close()
    resources["session"]["ready_s"]=ready
    checks=diagnostic(data,plan)
    problems=[]
    if checks["failed_checks"]:problems.append("request_check_failed")
    if resources["cli"]["exit"]!=0 or resources["session"]["exit"]!=0:problems.append("process_exit")
    if not ready:problems.append("session_start")
    for name,z in resources.items():
        if not z["bundle_workers"] or not z["audit_hooks"] or z["outside_imports"] or z["wrong_prefix"]:
            problems.append(name+"_origin_unverified")
        if z["network_events_blocked"]:problems.append(name+"_network_attempt")
    issues=[]
    for name,z in resources.items():
        if not z["socket_filter"]:issues.append(name+"_python_guard_only")
        if z["peak_torch_alloc_mib"] is None:issues.append(name+"_gpu_memory_not_observed")
    for k,v in checks["replays"].items():
        if not v.get("exact") or not v.get("status_and_bounds_equal"):issues.append(k+"_not_reproduced")
    if (checks["stress"]["duplicate_anchor_count"] or 0)<2:issues.append("repeat_anchor_review")
    if not checks["stress"]["edge_preserves_both_in_order"]:issues.append("edge_anchor_review")
    if not checks["stress"]["edge_has_pause_cut"]:issues.append("gap_cut_unobserved")
    if checks["blank_speech"]:issues.append("blank_review")
    if checks["incomplete_pause_checks"]:issues.append("pause_review")
    if checks["latency"]["at_least_2s"]:issues.append("latency_tail_review")
    return dict(protocol="R03_runtime_v2",binding=binding,selection=plan,resources=resources,checks=checks,
                issues=issues,failures=problems,runtime_pass=not problems,all_checks_clean=not problems and not issues,
                cases={k:u[0] for k,u in data.items()})

def run(a):
    import r3_split as sp
    root=P(a.delivery).resolve(strict=True)
    out=P(a.out)
    need(out.parent==P("runs") and re.fullmatch("R03_[a-zA-Z0-9_]+",out.name)
         and not out.is_symlink() and not out.resolve().is_relative_to(root),"invalid_output")
    out.mkdir(mode=0o700,exist_ok=True)
    existing={x.name for x in out.iterdir()}
    if existing:
        need(existing=={"binding.json","progress.json"} and all(not f.is_symlink() for f in out.iterdir())
             and load(out/"progress.json").get("stage")=="planned","new_output_required")
        previous=load(out/"binding.json")
    write(out/"progress.json",dict(stage="verifying",ts=time.time()))
    check0=NOW()
    binding=verify_delivery(root)
    binding.update(driver=sha(HERE),split=sha(sp.__file__),verify_seconds=bounded(NOW()-check0))
    with tempfile.TemporaryDirectory(prefix=".fixtures_",dir=out.resolve()) as tmp:
        cases,plan=case_plan(sp.ac,sp,P(tmp),a.panel)
        if existing:
            stable=lambda b:{k:v for k,v in b.items() if k!="verify_seconds"}
            need(stable(binding)==stable(previous["binding"]) and plan==previous["selection"],"plan_or_bundle_changed")
        write(out/"binding.json",dict(binding=binding,selection=plan))
        print("[READY]",len(cases),"session requests",plan["latency_n"],"panel",flush=True)
        if a.plan_only:
            write(out/"progress.json",dict(stage="planned",ts=time.time()))
            return 0
        report=test_runtime(root,out,P(tmp),cases,plan,binding)
    write(out/"summary.json",report)
    write(out/"progress.json",dict(stage="done",runtime_pass=report["runtime_pass"],ts=time.time()))
    print("[DONE]",report["runtime_pass"],report["failures"],report["issues"],flush=True)
    return 0 if report["runtime_pass"] else 2

def selftest():
    compile(LAUNCHER,"offline_launch","exec")
    compile(SITE,"offline_evidence","exec")
    def packet(text,start,end,status="ok"):
        return dict(hyp=text,start=start,end=end,status=status,tokens=2,elapsed=.5)
    def response(rows,ok=True,error=None):
        return dict(segments=rows,complete=ok,text="\n".join(r["hyp"] for r in rows),error=error)
    def d(name,rows,sec=2.,kind="short",wall=2.15):
        return describe(name,response(rows),wall,sec,kind)
    a=packet("虚构短句",0,2)
    b=packet("甲乙",0,2)
    x=d("short",[a])
    need(x[0]["passed"] and linked(x,x)["exact"],"replay")
    need(not d("gap",[packet("甲",0,.9),packet("乙",1.1,2)])[0]["passed"],"gap")
    need(not d("stopped",[packet("甲",0,2,"cap")])[0]["passed"],"cap")
    need(d("silent",[packet("[听不清]",0,2,"silent")],kind="silence")[0]["passed"],"silent")
    need(not d("hallucination",[a],kind="silence")[0]["passed"],"silence_output")
    need(not describe("eof",None,None,2,"short")[0]["passed"],"missing")
    bad=dict(complete=False,text="[听不清]",error="FileNotFoundError")
    need(describe("bad",bad,.1,None,"invalid")[0]["passed"],"invalid")
    bad=response([packet("[听不清]（处理未完成，剩余音频未识别）",None,None,"error")],False,"LibsndfileError")
    need(describe("bad",bad,.1,None,"invalid")[0]["passed"],"invalid_header")
    examples=dict(short=x,lex=d("lex",[b]),edge=d("edge",[packet("虚构短句",0,24),packet("甲乙",24,27)],27,"edge"),
                  repeat=d("repeat",[packet("虚构短句虚构短句",0,2)]),L001=d("L001",[a],kind="latency"))
    result=diagnostic(examples,dict(boundary_gap=[23.6,24.8]))
    need(result["latency"]["at_least_2s"]==["L001"] and result["stress"]["duplicate_anchor_count"]==2,"stress")
    need(result["stress"]["edge_has_pause_cut"] and result["stress"]["edge_preserves_both_in_order"],"edge")
    text=canonical([result,[z[0] for z in examples.values()]])
    need("虚构" not in text and "甲乙" not in text and "hyp" not in text,"privacy")
    print("[runtime selftest OK]")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--delivery")
    p.add_argument("--out")
    p.add_argument("--panel",choices=("latency","all","none"),default="latency")
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:return selftest()
    if not a.delivery or not a.out:p.error("require --delivery and --out")
    need(sys.platform.startswith("linux") and __debug__,"Linux required")
    os.umask(0o077)
    return run(a)

if __name__=="__main__":
    try:sys.exit(main())
    except Exception as exc:
        reason=exc.args[0] if type(exc) is CheckError else "see_last_stage"
        print("[RUNTIME FAILURE]",type(exc).__name__,reason,flush=True)
        sys.exit(2)

