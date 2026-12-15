"""Delay. Fixed, paired dev1-only stress test of one repeat-stop change.

python -B r3_delay.py check   # CPU fixtures, plus pinned plan on project host
python -B r3_delay.py run     # require matching check, one GPU model at a time

Controls and constructed repetitions are scored separately. The historical slow
cases are diagnostics, never additional evidence for a true repetition. All
scores are transcript proxies. No listening or original wording is recorded.
"""
import sys
sys.dont_write_bytecode = True
import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
import gc
import hashlib
import inspect
import json
from pathlib import Path
import socket
import statistics
import textwrap
import time
from types import SimpleNamespace as NS

import numpy as np
import r3_repeatgate2 as rg
from r3_repeatgate2 import need, SR

OUT = Path("runs/R03_Delay")
RG = "0184e11c20bd67b181313165b780af249cfdbba4bcff0ea0f4244f7da4ea6831"
ST = "aaa2014f1bdae3ff7b618c9ad3b6d0d5d35e600ad95ced1581935743618f23b3"
PLAN = "8f96006ed4c6be74e42b1badfd7ff2ad85eb4d5f15b61e5eaa3e7079c9b700c7"
IDS = ("cced1c45579ec2fc", "81838a283183f7ed", "d280f5e46c00ae02")
ROLES = ("historical_raw_cap512", "matched_control", "historical_stream_retry")
ARMS = ("current", "delay")
FIELDS = ("chars", "hyp_chars", "errors", "delete", "insert", "sub", "drop6",
          "echo", "neg_miss", "neg_extra", "number_miss", "number_extra", "failed")


def methods(engine):
    """Private copies of the source. Keep detector, EOS, budgets and retry code."""
    original = engine._batch
    source = textwrap.dedent(inspect.getsource(original))
    init = "self.when=torch.zeros(len(xs),dtype=torch.long,device=budgets.device)"
    hit = "self.when=torch.where(rep & ~self.flags,n,self.when)"
    emit = "results.append(row)"
    for s in (init, hit, emit, "if n>=12 and n%4==0:", "self.flags |= rep",
              "return self.flags | (budgets<=n)", "max_time=cfg['deadline']",
              "max_new_tokens=max_tokens", "if when[j] and when[j]<=n:status='repeat'"):
        need(source.count(s) == 1, "engine_drift")
    result = {}
    for key in ARMS:
        body = source.replace(emit, "row.update(_prefix=tuple(ids[:n]),_cap=caps[j],"
                              "_hit=when[j] if when[j]<=n else 0,"
                              "_long=len(x)>3*SR and safe_gap(x) is not None);" + emit)
        if key == "delay":
            body = body.replace(init, init + ";self.streak=torch.zeros_like(self.when)")
            body = body.replace(hit, "self.streak=torch.where(rep,self.streak+1,0);"
                               "rep=self.streak>=5;" + hit)
        env = original.__globals__.copy()
        exec(compile(body, "<delay_" + key + ">", "exec"), env)
        result[key] = env["_batch"]
    need(engine._batch is original, "mutated_class")
    return result


def trace(row, arm):
    """Independent CPU replay of effective tokens, excluding padding after EOS."""
    p = row["_prefix"]
    need(len(p) == row["tokens"] <= row["_cap"], "budget")
    rules = [(1,12),(2,7),(3,6),(4,5),(5,5),(6,5),(8,4),(10,4),(12,4),(16,4)]
    if row["_long"]:
        rules.extend((k, 4) for k in range(7,33))
    first = streak = resets = peak = confirmed = 0
    for i in range(12, len(p)+1, 4):
        if any(i >= k*r and p[i-k:i]*r == p[i-k*r:i] for k,r in rules):
            streak += 1
            first = first or i
            peak = max(peak, streak)
            if streak == 5:
                confirmed = confirmed or i
        else:
            resets += int(streak > 0)
            streak = 0
    at = first if arm == "current" else confirmed
    need(at == row["_hit"] and bool(at) == (row["status"] == "repeat")
         and (not at or at == len(p)), "detector_mismatch")
    return dict(first_hit=first, peak=peak, resets=resets,
                after_hit=len(p)-first if first else 0, long_gate=row["_long"])


def compare(a, b):
    """Compare aligned batches only. Different first stops may change the route."""
    before, after = a[0], b[0]
    phase, common, valid = "none", 0, True
    for i, (left, right) in enumerate(zip(before, after)):
        if i and phase == "first":
            break
        need(len(left) == len(right), "review_width")
        for u,v in zip(left, right):
            need((u["_cap"],u["_long"]) == (v["_cap"],v["_long"]), "budget_drift")
            p,q = u["_prefix"],v["_prefix"]
            k = min(len(p),len(q))
            common += k
            if p[:k] != q[:k] or "timeout" in (u["status"],v["status"]):
                valid = False
            if u["_hit"]:
                phase = "parts" if i else "first"
                valid &= len(q) >= len(p)
            else:
                valid &= p == q and u["status"] == v["status"] and u["hyp"] == v["hyp"]
    if phase == "none":
        valid &= len(before) == len(after) and a[1] == b[1]
    return dict(comparable=valid, phase=phase, checked_tokens=common)


def text_score(n, reference, row):
    m = n.met.score(dict(ref=reference, hyp=row["hyp"], status=row["status"]))
    return {k:int(m[k]) for k in FIELDS}


def st_summary(result):
    calls, final = result
    def one(x):
        need(x["status"] in rg.STATUS, "status")
        return dict(tokens=x["tokens"], cap=x["_cap"], hit=x["_hit"],
                    status=x["status"], tie=x["_cap"] == x["_hit"])
    return dict(first=one(calls[0][0]), parts=[one(x) for x in calls[1]] if len(calls)>1 else [],
                retry=bool(final.get("retry_status")), recovered=bool(final.get("recovered")),
                pause=bool(final.get("pause_check")), incomplete=bool(final.get("check_incomplete")),
                used_parts=bool(final.get("used_parts")), status=final["status"])


def st_matches(old, result, counts):
    _, final = result
    return (old["status"] == final["status"] and old["stop"] == final.get("first_stop")
            and old["retry"] == final.get("retry_status")
            and old["tokens"] == final["tokens"] and old["recovered"] == bool(final.get("recovered"))
            and all(counts[k] == v for k,v in old["counts"].items()))


def pair(model, funcs, n, job, order, sync):
    wave, meta, raw, ref, history = job
    rg_case = ref is not None
    seq = meta.get("seq", "")
    results, times = {}, {}
    for key in order:
        sync()
        start = time.perf_counter()
        results[key] = rg.request(model, funcs[key], wave)
        sync()
        times[key] = round((time.perf_counter()-start)*1000, 3)
    row = dict(**meta, **compare(*(results[k] for k in ARMS)), first_arm=order[0],
               ms_delta=round(times["delay"]-times["current"],3),
               changed=results["current"][1]["hyp"] != results["delay"][1]["hyp"])
    for key in ARMS:
        result = results[key]
        calls, final = result
        info = rg.summarize_arm(n, ref, seq, result) if rg_case else st_summary(result)
        counts = text_score(n, raw, final)
        if key == "current":
            row["reproduced"] = (None if history is None else
                                 info == history if rg_case else st_matches(history,result,counts))
        stages = [one for batch in calls for one in batch]
        need(len(stages) == 1 + len(info["parts"]), "trace_layout")
        for item, x in zip([info["first"]] + info["parts"], stages):
            item.update(trace(x, key))
        info.update(ms=times[key], text=counts, first_text=text_score(n, raw, calls[0][0]),
                    timeout=any(x["status"] == "timeout" for x in stages),
                    cap_stop=any(x["status"] == "cap" for x in stages),
                    total_tokens=sum(x["tokens"] for x in stages),
                    critical=bool(final.get("critical_conflict") or final.get("critical_review")),
                    conflict=bool(final.get("review_conflict") or final.get("critical_conflict")),
                    alternate=bool(final.get("alternate_review")))
        info["complete"] = info["status"] == "ok" and not info["incomplete"]
        info["text_exact"] = counts["errors"] == 0
        if rg_case:
            s = info["score"]
            s.update(count_exact=all(s[k] == seq.count(k) for k in "AB"),
                     joint=bool(s["exact"] and s["units"] and s["cues_exact"] and
                                info["complete"]), a_count=s["A"] == seq.count("A"))
        row[key] = info
    a,b = (row[k] for k in ARMS)
    row["timeout"] = a["timeout"] or b["timeout"]
    row["tie"] = any(z["tie"] for arm in (a,b) for z in [arm["first"]] + arm["parts"])
    row["comparable"] &= not row["timeout"]
    row["errors_delta"] = b["text"]["errors"] - a["text"]["errors"]
    row["wins"], row["losses"] = [], []
    def assess(name, old, new):
        if old != new:
            row["wins" if new > old else "losses"].append(name)
    for k in ("complete", "text_exact"):
        assess(k,a[k],b[k])
    for k in ("errors", "delete", "insert", "drop6", "echo", "neg_miss", "neg_extra"):
        assess(k,-a["text"][k],-b["text"][k])
    for k in ("timeout", "cap_stop", "incomplete", "conflict"):
        assess(k,int(not a[k]),int(not b[k]))
    if rg_case:
        for k in ("exact","units","a_count","count_exact","tail_supported","tail_ordered",
                  "cues_exact","joint"):
            assess(k,a["score"][k],b["score"][k])
        for k in ("missing","extra"):
            assess(k,-a["score"][k],-b["score"][k])
    return row


def adjudicate(group):
    def stable(r):
        return (r["comparable"] and r["phase"] == "none" and
                all(r[k]["complete"] and r[k]["score"]["exact"] and
                    r[k]["score"]["cues_exact"] for k in ARMS))
    solo = all(stable(r) for r in group[:2])
    controls = {r["gap_ms"]:stable(r) for r in group if r["seq"] == "AB"}
    for r in group:
        if r["kind"] != "repeat":
            continue
        target = r["seq"].count("A")
        r["control_ok"] = solo and controls[r["gap_ms"]] and not r["weak"]
        a,b = (r[k] for k in ARMS)
        u,v = a["score"],b["score"]
        r["count_restored"] = u["A"] < target == v["A"]
        r["count_lost"] = v["A"] < target == u["A"]
        r["replacement_loss"] = bool(a["used_parts"] and a["first_score"]["A"] == target
                                     and u["A"] < target)
        def supported(s,t):
            return (s["A"] < target and s["A_anchor"] < target and s["A_cue"] < target
                    and t["A"] == t["A_anchor"] == t["A_cue"] == target and t["joint"])
        if not r["comparable"] or r["tie"]:
            verdict = "inconclusive"
        elif r["phase"] == "none":
            verdict = "no_trigger"
        elif not r["control_ok"]:
            verdict = "weak_controls"
        elif supported(u,v):
            verdict = "avoidable_loss_proxy" if a["complete"] else "incomplete_recovered_proxy"
        elif supported(v,u):
            verdict = "delay_loss_proxy"
        else:
            verdict = "other"
        r["verdict"] = verdict


def aggregate(rows):
    def arm(key):
        x = [r[key] for r in rows]
        ms = [v["ms"] for v in x]
        return dict(ms_sum=round(sum(ms),3), ms_median=statistics.median(ms),
                    ms_max=max(ms), ms_p95=round(float(np.percentile(ms,95)),3),
                    status=dict(Counter(v["status"] for v in x)),
                    first_status=dict(Counter(v["first"]["status"] for v in x)),
                    parts_repeat=sum(any(p["status"]=="repeat" for p in v["parts"]) for v in x),
                    text={k:sum(v["text"][k] for v in x) for k in FIELDS},
                    scores={k:sum(v["score"][k] for v in x) for k in
                            ("exact","units","count_exact","a_count","tail_supported",
                             "tail_ordered","cues_exact","joint","missing","extra")} if "score" in x[0] else {},
                    **{k:sum(v[k] for v in x) for k in
                       ("timeout","cap_stop","retry","pause","used_parts","recovered",
                        "incomplete","critical","conflict","alternate","complete","text_exact","total_tokens")})
    return dict(n=len(rows), reproduced=sum(r["reproduced"] is True for r in rows),
                historical_n=sum(r["reproduced"] is not None for r in rows),
                comparable=sum(r["comparable"] for r in rows),
                phase=dict(Counter(r["phase"] for r in rows)),
                verdict=dict(Counter(r["verdict"] for r in rows if "verdict" in r)),
                changed=sum(r["changed"] for r in rows),
                ms_delta_median=statistics.median(r["ms_delta"] for r in rows),
                regressions=[r["case"] for r in rows if r["losses"]],
                wins=dict(Counter(k for r in rows for k in r["wins"])),
                losses=dict(Counter(k for r in rows for k in r["losses"])),
                **{k:sum(r.get(k,False) for r in rows) for k in
                   ("count_restored","count_lost","replacement_loss","control_ok","tie","timeout")},
                **{k:arm(k) for k in ARMS})


def prepare(c,n,stream):
    old = n.read(Path("runs/R03_RG01/summary.json"))
    st = n.read(Path("runs/R03_ST01/summary.json"))
    need(n.digest(old) == RG and n.digest(st) == ST, "history")
    need(c.ac.digest(c.sp.PART/"dev1.ids") == rg.DEV1 == n.DEV1, "dev1")
    for key,mod in (("engine",stream),("panel",n),("metrics",n.met),("code",rg)):
        need(c.ac.digest(mod.__file__) == old[key+"_sha256"], "source_"+key)
    weights = {tag:c.sp.seal(c.describe(*spec)) for tag,spec in rg.SPECS.items()}
    need(weights == old["weights_and_pipeline"], "weights")
    rows = c.sp.subset("dev1")
    db = {r["id"]:r for r in rows}
    aliases = {c.sp.m.alias(r["id"]):r for r in rows}
    need(len(rows) == len(db) == len(aliases) == 487, "index")
    pairs = {p["case"]:p for p in n.design(rows,20)[0]}
    identities = old["design"]["group_plan"]
    keep = {pairs[d["group"]][k] for d in identities for k in "AB"}
    need(len(keep)==16 and all(k in aliases for k in IDS), "selection")
    keep.update(aliases[k]["id"] for k in IDS)
    def audio(r):
        need(r["id"] in keep, "scope")
        x = np.asarray(c.ac.read_audio(r["a"]),dtype=np.float32)
        need(x.ndim==1 and np.isfinite(x).all() and abs(len(x)/SR-r["sec"])<.01,
             "audio")
        return x
    jobs, fixed = [], []
    for ident in identities:
        g = ident["group"]
        direction = "BA" if ident["swapped"] else "AB"
        sources = {k:db[pairs[g][v]] for k,v in zip("AB",direction)}
        bank = {k:audio(r) for k,r in sources.items()}
        texts = {k:r["ref"] for k,r in sources.items()}
        ref = rg.anchors(n,texts)
        need(ref is not None, "anchors")
        hashes = []
        for seq,gap in [("A",0),("B",0)] + [(s,t) for s in rg.SEQS for t in rg.GAPS]:
            wave,meta = rg.compose(n,stream,bank,seq,gap)
            hashes.append(hashlib.sha256(wave.tobytes()).hexdigest())
            history = {}
            for tag in weights:
                r = old["models"][tag]["rows"][len(jobs)]
                need(r["group"]==g and all(r[k]==v for k,v in meta.items()), "plan")
                history[tag] = r["on"]
            meta.update(group=g,weak=ident["weak"],case=g+"_"+seq+"_"+str(gap),
                        kind="repeat" if seq.count("A")>1 else "control")
            jobs.append((wave,meta,"\n".join(texts[k] for k in seq),ref,history))
        fixed.append((ident,hashes))
    need(len(jobs)==64 and n.digest(fixed)==PLAN==old["design"]["plan_sha256"], "plan_hash")
    for i,alias in enumerate(IDS):
        history = next(r for r in st["records"] if r["alias"]==alias and
                       r["arm"]=="vcontrol" and r["mode"]=="events")
        src = aliases[alias]
        wave = audio(src)
        need(not stream.silence_or_noise(wave) and len(wave)<=30*SR, "slow_case")
        jobs.append((wave,dict(kind="ST01",case="st%d"%(i+1),role=ROLES[i],samples=len(wave)),
                     src["ref"],None,dict(vcontrol=history)))
    check = dict(script=c.ac.digest(__file__), sources={k:old[k+"_sha256"] for k in
                 ("engine","panel","metrics","code")}, weights_and_pipeline=weights,
                 dev1_sha256=n.DEV1, rg01=RG, st01=ST, plan_sha256=PLAN, groups=8,
                 controls=32, repeated=32, slow_panel=3, pairs=134, checks=5, stride=4,
                 fixed_deadline=True, fixed_cap=True, auditory_verified=False,
                 timing="synchronized wall ms per resident request including reviews, excluding input IO")
    return jobs,check


def remote(mode,n,stream):
    import fcntl
    import torch
    import r3_cand5 as c
    need(socket.gethostname()=="autodl-container-d9d74196c3-fc583f1c", "host")
    need(not OUT.is_symlink() and OUT.parent.resolve(strict=True)==OUT.parent.absolute(),"out")
    OUT.mkdir(mode=0o700,exist_ok=True)
    fd = os.open(OUT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(all(p.name in ("check.json","progress.json") and p.is_file() and not p.is_symlink()
                 for p in OUT.iterdir()),"existing_results")
        jobs,check = prepare(c,n,stream)
        if mode=="check":
            n.bind(OUT/"check.json",check)
            return dict(project_check=True,pairs=check["pairs"])
        need(n.read(OUT/"check.json")==check and torch.cuda.is_available(),"check_or_cuda")
        funcs = methods(stream.Engine)
        report = dict(design=check,models={})
        done = 0
        for index,(tag,spec) in enumerate(rg.SPECS.items()):
            def tick():
                n.save(OUT/"progress.json",dict(done=done,total=134,tag=tag,ts=time.time()))
            tick()
            model = c.factory(*spec)
            need(type(model) is stream.Engine,"engine")
            model.recognize([jobs[0][0]])
            rows = []
            for i,job in enumerate(jobs):
                order = ARMS if (index+i+i//8)%2==0 else ARMS[::-1]
                row = pair(model,funcs,n,(*job[:4],job[4].get(tag)),order,torch.cuda.synchronize)
                rows.append(row)
                if i<64 and i%8==7:
                    adjudicate(rows[-8:])
                done += 1
                tick()
            report["models"][tag] = dict(rows=rows, **{
                k:aggregate([r for r in rows if r["kind"]==k]) for k in ("control","repeat","ST01")})
            del model
            gc.collect()
            torch.cuda.empty_cache()
        need(done==134, "coverage")
        n.save(OUT/"summary.json",report)
        return dict(completed_pairs=done)
    finally:
        os.close(fd)


def synthetic(n,stream):
    """Generated CPU-only requests through both copies and the real review code."""
    import torch
    original = stream.Engine._batch
    funcs = methods(stream.Engine)
    class Batch(dict):
        def to(self,*a): return self
    class Proc:
        tokenizer = NS(decode=lambda ids,**kw:"".join(map(chr,ids)))
        def __call__(self,audio,**kw):
            v = Batch(input_ids=torch.tensor([[151644]]*len(audio)))
            v.input_ids = v["input_ids"]
            return v
    class Fake:
        device,dtype = "cpu",torch.float32
        thinker = NS(lm_head=torch.nn.Identity())
        def generate(self,input_ids,max_new_tokens,stopping_criteria,**kw):
            texts = self.feed.pop(0)
            need(len(texts)==len(input_ids) and kw["max_time"]==5,"fixture_route")
            done = torch.zeros(len(texts),dtype=torch.bool)
            for i in range(max_new_tokens):
                ids = torch.tensor([151643 if done[j] else ord(s[i]) if i<len(s) else 151645
                                    for j,s in enumerate(texts)])
                input_ids = torch.cat((input_ids,ids[:,None]),dim=1)
                self.thinker.lm_head(torch.zeros(len(ids),1,1))
                done |= (ids==151645) | stopping_criteria[0](input_ids,None)
                if done.all(): break
            return NS(sequences=input_ids)
    model = object.__new__(stream.Engine)
    gen = Fake()
    model.w = NS(model=gen,processor=Proc(),_build_text_prompt=lambda *_:"")
    model.cfg = dict(per_sec=30,lang="",sparse=0,deadline=5,pauses=False,critical=.8,weak=.6)
    a,b = "abcde23","vwxyz48"
    bank = {k:np.full(SR,v,np.float32) for k,v in zip("AB",(.25,-.4))}
    for x in bank.values(): x[::10] = 0
    wave = bank["A"]
    for s,expected in [("a"*70,28),("a"*12+"bcde"+"z"*70,44),("a"*12+"bcde",0),
                       ("abcd"*20,36),("abc"*20,36),("abcd",0)]:
        gen.feed = [[s]]*3
        orig = model.recognize([wave])[0]
        for k in ARMS:
            calls,final = rg.request(model,funcs[k],wave)
            r = calls[0][0]
            t = trace(r,k)
            if k=="current":
                need(orig["status"]==final["status"] and orig["hyp"]==final["hyp"],"original")
            else:
                need(r["_hit"]==expected,"delay")
                if expected==44: need(t["resets"]==1,"reset")
    model.cfg["per_sec"] = 1
    gen.feed = [["abcd"*20,"a"*60,"z"]]
    lanes = funcs["delay"](model,[wave]*3,False,torch,NS(StoppingCriteria=object,StoppingCriteriaList=list))
    need([v["status"] for v in lanes]==["cap","repeat","ok"],"mixed_cap")
    for v in lanes: trace(v,"delay")
    model.cfg["per_sec"] = 10
    ref = rg.anchors(n,dict(A=a,B=b))
    rows = []
    for seq,gap in [("A",0),("B",0)]+[(s,g) for s in rg.SEQS for g in rg.GAPS]:
        x,meta = rg.compose(n,stream,bank,seq,gap)
        meta.update(kind="control" if seq.count("A")<2 else "repeat",weak=False,case=seq+str(gap))
        text = seq.replace("A",a).replace("B",b)
        gen.feed = [[text]]+([[a+a,a+b]] if seq=="AAAAB" and gap else [])+[[text]]
        row = pair(model,funcs,n,(x,meta,text,ref,None),ARMS,lambda:None)
        need(not gen.feed and row["comparable"],"fixture_compare")
        rows.append(row)
    adjudicate(rows)
    need(rows[-1]["verdict"]=="avoidable_loss_proxy" and rows[-1]["replacement_loss"],"fixture_loss")
    gen.feed = [[a],[a]]
    slow = pair(model,funcs,n,(wave,dict(case="st"),a,None,None),ARMS[::-1],lambda:None)
    public = n.canonical([rows,slow,aggregate(rows),aggregate([slow])])
    need(all(x not in public for x in (a,b,"_prefix",'"hyp"', '"ref"')),"private")
    need(stream.Engine._batch is original,"mutation")


def main():
    need(__debug__ and sys.argv[1:] in (["check"],["run"]),"usage")
    os.umask(0o077)
    mode = sys.argv[1]
    local = Path.cwd()!=rg.ROOT
    need(not local or mode=="check","project_only")
    if local:
        sys.path.append(str(Path(__file__).resolve().parents[2]/"11_最终交付"/"R03"))
    with open(os.devnull,"w") as quiet,redirect_stdout(quiet),redirect_stderr(quiet):
        import r3_stream as stream
        import r3_number as n
        synthetic(n,stream)
        result = dict(synthetic_only=True) if local else remote(mode,n,stream)
    print("[Delay]",mode,json.dumps(result),flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as e:
        tb = e.__traceback__
        while tb.tb_next: tb=tb.tb_next
        print("[Delay] blocked",str(e) if isinstance(e,rg.Blocked) else type(e).__name__,
              tb.tb_lineno,file=sys.stderr)
        sys.exit(2)

