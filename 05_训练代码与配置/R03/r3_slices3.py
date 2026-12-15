"""R03 descriptive slices over caller-approved prediction files.

Use report(batch, single) with the same name -> pathlib.Path maps as slices v2.
The v2 fields still describe FINAL outcomes. timing.first_pass[mode][tag]
counts recordings and units separately. A unit is a piece, or a flat record
when no pieces exist. Only pieces explicitly marked trace_complete by the
producer support inferring absent stream flags as negative. A recorded event
remains positive even in a partial trace. Missing evidence is unknown.
first_failed excludes silent units, which did not enter decoding. A pause
repair from empty is distinct from a retry after repeat/cap. A successful
retry in one piece does not imply the recording succeeded. Single elapsed
is the recorded whole request, with no split into retry, pause or warm-up
times. OOM resizing and previous process attempts need separate receipts.

timing.single_anomalies[tag] gives slow, failed, unmeasured, retried and
other flagged requests by alias. cases retains the full paired comparison.
Run python -B r3_slices3.py --self-test for in-memory synthetic checks.
No corpus, partition, checkpoint or environment discovery. No model selection.
"""
import argparse
from collections import Counter,defaultdict
import hashlib,json,math,re,sys,unicodedata
from pathlib import Path
from time import perf_counter

try:
    import R02_metrics as m
except ModuleNotFoundError as e:
    if e.name!="R02_metrics":raise
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"03_子Agent研究成果"))
    import R02_metrics as m

VERSION="R03-slices-v3"
FIXED=("v51","r02","base")
SOURCES=("magic","luyin","110_audio","audio/110_audio","scene","yubao_sentence",
         "yubao_vocabulary","douyin","ttrjs")
BINS=("0-3","3-8","8-15","15-30","30+")
TAIL=("luyin20_open","luyin20","luyin")
END=re.compile(r'[？！。.!?…][“”’」）"\s]*$')
CRITICAL=tuple(k+"_"+v for k in ("neg","correction","approx","number","fact") for v in ("miss","extra"))
RISK=("failed","blank","half","drop6","sentence_miss","clause_miss","echo","speech_on_empty")+CRITICAL
PAIRED=("errors","delete","insert","sub","sentence_miss","clause_miss","drop6","half","blank",
        *CRITICAL,"echo","failed","timeout","uncertain","unmarked_risk","at_risk")
ROW_FIELDS=("errors","delete","insert","sentence_miss","drop6","neg_miss","number_miss",
            "fact_miss","critical","uncertain","failed")
TIME_LIMITS=(1,2,5,10,20,30,60)
STATUSES=frozenset(("ok","timeout","cap","repeat","error","empty","silent","partial"))
EVENTS=("first_failed","first_stopped","retried","recovered","retry_failed",
        "restored_from_empty","check_incomplete")

def need(cond,why):
    if not cond:raise ValueError(why)

def valid_seconds(v):
    return type(v) in (int,float) and math.isfinite(v) and v>0

def source(g):
    return g if g in SOURCES else "other_"+m.alias(g)

def bucket(sec):
    return BINS[sum(sec>=b for b in (3,8,15,30))]

def piece_trace(piece):
    """Retain only validated enums and tri-state flags. Never forward raw pieces."""
    need(type(piece) is dict,"invalid trace")
    final=piece["status"]
    need(final in STATUSES,"invalid piece status")
    complete=piece.get("trace_complete",False)
    need(type(complete) is bool,"invalid trace coverage")
    stop=piece.get("first_stop")
    need(stop in (None,"repeat","cap"),"invalid first stop")
    parts=piece.get("retry_status")
    if parts is not None:
        need(type(parts) is list and len(parts)==2 and all(s in STATUSES for s in parts),
             "invalid retry statuses")
    def flag(k):
        v=piece.get(k)
        need(v is None or type(v) is bool,"invalid event")
        return v if v is not None else (False if complete else None)
    recovered=flag("recovered")
    restored=flag("restored_from_empty")
    incomplete=flag("check_incomplete")
    retried=True if parts is not None or recovered is True else (False if complete else None)
    if recovered:
        need(final=="ok" and not restored and (parts is None or parts==["ok","ok"]),
             "contradictory retry recovery")
    if restored:need(final=="ok" and not stop,"contradictory pause recovery")
    if complete:
        need(not retried or (stop and parts is not None),"missing complete retry trace")
        need((stop is not None)==(final in ("repeat","cap") or recovered),
             "missing or contradictory first stop")
        need(not stop or recovered or final==stop,"invalid stop transition")
        need(final!="partial" or incomplete,"incomplete pause trace")
    # An explicit initial stop or pause recovery can survive a partial export.
    # Without that evidence a final success/failure alone tells us no first status.
    first=stop or ("empty" if restored or (complete and final=="partial") else
                   final if complete else None)
    stopped=True if stop or retried else (False if first else None)
    failed=(first not in ("ok","silent")) if first else (True if stopped else None)
    retry_failed=(not recovered if recovered is not None else None) if retried else retried
    return dict(trace_complete=complete,first_status=first,final_status=final,
                first_stop=stop,first_stopped=stopped,first_failed=failed,
                retried=retried,retry_status=parts,recovered=recovered,retry_failed=retry_failed,
                restored_from_empty=restored,check_incomplete=incomplete)

def row_trace(x):
    pieces=x.get("pieces")
    if pieces is not None:
        need(type(pieces) is list and pieces,"invalid pieces")
    units=[piece_trace(p) for p in (pieces or [x])]
    def any_event(k):
        if any(p[k] is True for p in units):return True
        return None if any(p[k] is None for p in units) else False
    return dict(layout="pieces" if pieces else "flat",units=units,
                trace_complete=all(p["trace_complete"] for p in units),
                **{k:any_event(k) for k in EVENTS})

def trace_stats(table):
    rows=[x["trace"] for x in table.values()]
    units=[p for r in rows for p in r["units"]]
    def counts(records):
        def tally(k):
            counter=Counter(p[k] for p in records)
            return dict(yes=counter[True],no=counter[False],unknown=counter[None])
        return dict(n=len(records),complete=sum(p["trace_complete"] for p in records),
                    events={k:tally(k) for k in EVENTS})
    recordings=counts(rows)
    recordings.update(flat_rows=sum(r["layout"]=="flat" for r in rows),
                      final_failed=sum(x["status"]!="ok" for x in table.values()),
                      first_failed_final_ok=sum(x["trace"]["first_failed"] is True and x["status"]=="ok"
                                                for x in table.values()))
    segments=counts(units)
    segments.update(first_status=dict(Counter(p["first_status"] or "unknown" for p in units)),
                    final_status=dict(Counter(p["final_status"] for p in units)),
                    retry_part_status=dict(Counter(s for p in units for s in (p["retry_status"] or []))))
    return dict(recordings=recordings,units=segments)

def read(path,mode):
    """Parse once and retain only allowlisted fields. Never forward inputs in diagnostics."""
    need(isinstance(path,Path),"expected pathlib.Path")
    rows={};digest=hashlib.sha256()
    with path.open("rb") as stream:
        for index,line in enumerate(stream,1):
            digest.update(line)
            try:
                x=json.loads(line)
                k=x["id"]
                need(type(k) is str and k and k not in rows,"invalid id")
                need(x["mode"]==mode and x["status"] in STATUSES,"invalid mode/status")
                need(all(isinstance(x[f],str) for f in ("group","ref","hyp")) and x["group"],"invalid strings")
                need(type(x["seen"]) is bool and valid_seconds(x["sec"]),"invalid metadata")
                v=x["elapsed"]
                need(v is None or type(v) in (int,float) and math.isfinite(v) and v>=0,"invalid timing")
                r={f:x[f] for f in ("id","ref","hyp","group","sec","mode","elapsed","seen","status")}
                r["trace"]=row_trace(x)
                if "in_source_train" in x:
                    need(type(x["in_source_train"]) is bool,"invalid source flag")
                    r["official"]=x["in_source_train"]
                if mode=="batch":
                    keys=("group_first","group_size","group_wall")
                    if any(x.get(f) is not None for f in keys):
                        f,n,w=(x[t] for t in keys)
                        need(type(f) is str and f and type(n) is int and n>0 and valid_seconds(w),"invalid batch")
                        r["batch"]=(f,n,w)
                rows[k]=r
            except (ValueError,KeyError,TypeError,OverflowError):
                raise ValueError("Invalid prediction row %d in %s file"%(index,mode)) from None
    need(rows,"empty predictions")
    return rows,digest.hexdigest()

def align_files(files,mode,reference=None):
    rows={};hashes={}
    for tag,path in files.items():
        g,hashes[tag]=read(path,mode)
        if reference is None:reference=g
        if mode=="batch":
            need(g.keys()==reference.keys(),"different batch IDs")
        else:
            need(g.keys()<=reference.keys() and (not rows or g.keys()==next(iter(rows.values())).keys()),"unpaired single IDs")
        for k,r in g.items():
            x=reference[k]
            need(r["group"]==x["group"] and r["ref"]==x["ref"] and abs(r["sec"]-x["sec"])<=.001,"unpaired data")
        rows[tag]=g
    return rows,hashes

def unify(rows,singles):
    ids=sorted(rows["base"],key=m.alias)
    need(len({m.alias(k) for k in ids})==len(ids),"alias collision")
    flags={}
    for k in ids:
        paired=[g[k] for g in rows.values()]+[g[k] for g in singles.values() if k in g]
        known={r["official"] for r in paired if "official" in r}
        need(len(known)<=1,"conflicting official training-text flags")
        flags[k]=next(iter(known)) if known else None
    if all(v is not None for v in flags.values()):kind="in_source_train"
    elif all(v is None for v in flags.values()):
        kind="shared_seen_only"
        for k in ids:
            a={g[k]["seen"] for g in (*rows.values(),*singles.values()) if k in g}
            if len(a)==1:flags[k]=a.pop()
            else:kind="unavailable"
        if kind=="unavailable":flags=dict.fromkeys(ids)
    else:kind="partial_in_source_train"
    return ids,flags,kind

def strata(ids,ref,flags):
    groups={"all":ids}
    for t in BINS:groups["seconds/"+t]=[]
    for t in (*TAIL,"luyin20_open_6s"):groups["tail/"+t]=[]
    sources=sorted({source(ref[k]["group"]) for k in ids})
    for t in sources:groups["source/"+t]=[]
    for t in ("true","false","unknown"):groups["seen/"+t]=[]
    for t in ("number","neg","correction","approx","multi_sentence","short_lex","empty_ref"):groups["event/"+t]=[]
    for k in ids:
        r=ref[k];g=source(r["group"]);raw=r["ref"].strip();a=m.norm(raw)
        groups["source/"+g].append(k)
        groups["seconds/"+bucket(r["sec"])].append(k)
        groups["seen/"+("unknown" if flags[k] is None else str(flags[k]).lower())].append(k)
        if g=="luyin":
            groups["tail/luyin"].append(k)
            if len(raw)==20:
                groups["tail/luyin20"].append(k)
                if not END.search(raw):
                    groups["tail/luyin20_open"].append(k)
                    if r["sec"]>=6:groups["tail/luyin20_open_6s"].append(k)
        for t,ok in (("number",m.numbers(raw)[0]),("neg",m.NEG.search(a)),
                     ("correction",m.CORR.search(a)),("approx",m.APPROX.search(a)),
                     ("multi_sentence",m.segments(raw,m.SPLIT)),
                     ("short_lex",g=="yubao_sentence" and 0<len(a)<=4),("empty_ref",not a)):
            if ok:groups["event/"+t].append(k)
    for g in sources:
        groups["without/"+g]=[k for k in ids if source(ref[k]["group"])!=g]
    for t in TAIL:
        exclude=set(groups["tail/"+t])
        groups["without_tail/"+t]=[k for k in ids if k not in exclude]
    return groups

def anchors(raw,a,b):
    """Map marks and changed sites to reference positions. Use the R02 deterministic tie-break."""
    text=unicodedata.normalize("NFKC",raw)
    offsets=[len(m.norm(text[:v.start()])) for v in m.MARK.finditer(text)]
    op,ins,bd=m.align(a,b)
    err={j for j,s in enumerate(op) if s!="="}
    if bd[0]:err.add(0)
    for j,s in enumerate(op):
        if bd[j+1]-bd[j]>int(s!="D"):err.add(j)
    if len(b)>bd[-1]:err.add(len(a))
    projected=[min(range(len(bd)),key=lambda i:abs(bd[i]-pos)) for pos in offsets]
    return projected,err

def measure(r):
    s=m.score(r)
    a,b=m.norm(r["ref"]),m.norm(r["hyp"])
    risk=any(s[k] for k in RISK)
    warn=bool(s["uncertain"])
    s.update(critical=int(any(s[k] for k in CRITICAL)),at_risk=int(risk),unmarked_risk=int(risk and not warn),
        marked_risk=int(risk and warn),mismatch=int(s["errors"]>0),marked_mismatch=int(warn and s["errors"]>0),
        exact_ok=int(not s["errors"] and not s["failed"]),marked_exact_ok=int(not s["errors"] and not s["failed"] and warn),
        output_empty=int(not b),contains=int(bool(a and a in b)))
    return s

def mark_delta(a,b):
    old,err0=a;new,err1=b
    # Earliest compatible matching maximizes the count on the ordered coordinate line.
    i=j=0;kept=0;gone=[];added=[]
    while i<len(old) and j<len(new):
        if old[i]+2<new[j]:gone.append(old[i]);i+=1
        elif new[j]+2<old[i]:added.append(new[j]);j+=1
        else:kept+=1;i+=1;j+=1
    gone+=old[i:];added+=new[j:]
    def near(p,errs):return any(abs(p-x)<=2 for x in errs)
    return dict(removed=len(gone),added=len(added),retained=kept,
        removed_near_new_mismatch=sum(near(p,err1) for p in gone),
        removed_near_both_mismatches=sum(near(p,err0) and near(p,err1) for p in gone),
        added_near_new_mismatch=sum(near(p,err1) for p in added),
        removed_at_start=sum(p==0 for p in gone))

def transitions(ids,old,new,positions=None):
    cats=("added","removed","both","neither")
    fields=("n","old_mismatch","new_mismatch","both_mismatch","old_critical","new_critical","both_critical",
            "new_drop6","new_neg","new_number","new_failed","new_blank","new_exact_ok","new_unmarked_risk")
    matrix={t:dict.fromkeys(fields,0) for t in cats}
    local=Counter()
    for k in ids:
        a,b=old[k],new[k]
        i,j=a["uncertain"],b["uncertain"]
        key=("both" if j else "removed") if i else ("added" if j else "neither")
        vals=(1,a["mismatch"],b["mismatch"],a["mismatch"]*b["mismatch"],a["critical"],b["critical"],
            a["critical"]*b["critical"],b["drop6"],int(bool(b["neg_miss"] or b["neg_extra"])),
            int(bool(b["number_miss"] or b["number_extra"])),b["failed"],b["blank"],b["exact_ok"],b["unmarked_risk"])
        for t,n in zip(fields,vals):matrix[key][t]+=n
        if positions is not None and (i or j):local.update(mark_delta(positions[0][k],positions[1][k]))
    return dict(rows=matrix,positions=dict(local))


def aggregate(ids,rows,scores,tags):
    table={}
    for t in tags:
        vals=[scores[t][k] for k in ids]
        if not vals:continue
        counts={f:sum(x[f] for x in vals) for f in vals[0]}
        table[t]=dict(counts=counts,rates={name:m.ratio(counts[i],counts[d]) for name,(i,d) in m.RATES.items()},
                      status=dict(Counter(rows[t][k]["status"] for k in ids)))
    return dict(n=len(ids),models=table)

def direction(ids,old,new):
    out={}
    for metric in PAIRED:
        diffs=[new[k][metric]-old[k][metric] for k in ids]
        lo=sum(d<0 for d in diffs);hi=sum(d>0 for d in diffs)
        den="long6" if metric=="drop6" else "long8" if metric=="half" else metric[:-5]+"_n" if metric.endswith("_miss") else "n"
        out[metric]=dict(delta=sum(diffs),lower=lo,higher=hi,same=len(ids)-lo-hi,
            eligible=sum(bool(old[k][den]) for k in ids) if den!="n" else len(ids))
    return out

def exclusion_range(rem_err,rem_chars,flagged):
    # Extremal micro differences over any symmetric exclusion of flagged rows.
    # Zero-character items can carry insertions and contribute additive shifts.
    if rem_chars<=0:return None
    zero=[d for d,n in flagged if not n]
    finite=[(d,n) for d,n in flagged if n>0]
    bounds=[]
    for rev in (False,True):
        d=rem_err+sum(x for x in zero if (x>0)==rev)
        n=rem_chars
        values=[d/n]
        for e,c in sorted(finite,key=lambda p:p[0]/p[1],reverse=rev):
            d+=e;n+=c;values.append(d/n)
        bounds.append(round((max if rev else min)(values),8))
    return bounds

def tail_sensitivity(ids,groups,tags,rows,score,pairs):
    totals={t:sum(score[t][k]["errors"] for k in ids) for t in tags}
    chars=sum(score["base"][k]["chars"] for k in ids)
    out={}
    for label in TAIL:
        flagged=groups["tail/"+label]
        subchars=sum(score["base"][k]["chars"] for k in flagged)
        sub={};norm={}
        for t in tags:
            c=Counter()
            for k in flagged:
                y=rows[t][k]
                a,b=m.norm(y["ref"]),m.norm(y["hyp"])
                norm[t,k]=b
                p=m.align(a,b[:len(a)])
                s=score[t][k]
                beyond=max(0,len(b)-len(a))
                terminal=len(b)-m.align(a,b)[2][-1] if a else 0
                c.update(dict(errors=s["errors"],prefix_errors=p[0].count("D")+p[0].count("S")+p[1],
                    output_longer=int(beyond>0),excess_chars=beyond,
                    terminal_insert_chars=terminal,terminal_ge6=int(terminal>=6)))
            sub[t]=dict(c) if flagged else None
        detail={}
        for lhs,rhs in pairs:
            diff=totals[lhs]-totals[rhs]
            f=[(score[lhs][k]["errors"]-score[rhs][k]["errors"],score[lhs][k]["chars"]) for k in flagged]
            kept=diff-sum(d for d,_ in f);den=chars-subchars
            radius=0
            for k in flagged:
                ops,i,_=m.align(norm[lhs,k],norm[rhs,k])
                radius+=ops.count("S")+ops.count("D")+i
            detail.setdefault(lhs,{})[rhs]=dict(delta_errors=diff,delta_cer=m.ratio(diff,chars),
                excluding_delta_errors=kept,excluding_delta_cer=m.ratio(kept,den),
                sign_reversal=(diff*kept<0 if den and chars and flagged else None),
                any_exclusion_delta_cer=exclusion_range(kept,den,f) if flagged else None,
                any_relabel_delta_errors=[kept-radius,kept+radius] if flagged else None,
                fixed_prefix_delta_errors=kept+sub[lhs]["prefix_errors"]-sub[rhs]["prefix_errors"] if flagged else None)
        out[label]=dict(suspect_n=len(flagged),suspect_chars=subchars,other_n=len(ids)-len(flagged),
                        other_chars=chars-subchars,models=sub,paired=detail)
    return out

def tables(rows,ids,flags,tags,pairs):
    groups=strata(ids,rows["base"],flags)
    scores={t:{k:measure(rows[t][k]) for k in ids} for t in tags}
    warned=[k for k in ids if any(scores[t][k]["uncertain"] for t in tags)]
    poses={t:{k:anchors(rows[t][k]["hyp"],m.norm(rows[t][k]["ref"]),m.norm(rows[t][k]["hyp"])) for k in warned} for t in tags}
    summary={label:aggregate(index,rows,scores,tags) for label,index in groups.items()}
    comparisons={}
    for lhs,rhs in pairs:
        a=scores[rhs];b=scores[lhs]
        subset={}
        for label,index in groups.items():
            if not index or not label.startswith(("source/","seconds/")):continue
            details=direction(index,a,b)
            subset[label]={k:[v["lower"],v["same"],v["higher"],v["delta"]] for k,v in details.items()}
        comparisons.setdefault(lhs,{})[rhs]=dict(fields=direction(ids,a,b),
            warnings=transitions(ids,a,b,(poses[rhs],poses[lhs])),by_slice=subset)
    return dict(n=len(ids),models=summary.pop("all")["models"],slices=summary,paired=comparisons,
                tails=tail_sensitivity(ids,groups,tags,rows,scores,pairs)),scores

def wall_stats(ids,table):
    valid=[k for k in ids if table[k]["elapsed"] is not None]
    vals=[table[k]["elapsed"] for k in valid]
    ok=[table[k]["elapsed"] for k in valid if table[k]["status"]=="ok"]
    return dict(n=len(ids),measured=len(valid),ok_measured=len(ok),seconds=m.tails(vals),ok_seconds=m.tails(ok),
                rtf=m.tails([table[k]["elapsed"]/table[k]["sec"] for k in valid]),
                ge_seconds={str(v):sum(x>=v for x in vals) for v in TIME_LIMITS},
                status=dict(Counter(table[k]["status"] for k in ids)))

def batch_stats(table):
    groups=defaultdict(list)
    for k,r in table.items():
        if "batch" in r:groups[r["batch"][0]].append(k)
    if not groups:return dict(available=False,n=len(table),groups=None)
    need(sum(map(len,groups.values()))==len(table),"partial group timing metadata")
    wall=[];sizes=[];slow=[]
    for start,ids in groups.items():
        need(start in ids and len({table[k]["batch"] for k in ids})==1,"inconsistent batch wall or size")
        key,n,w=table[start]["batch"]
        need(n==len(ids),"incomplete original batch")
        wall.append(w);sizes.append(n)
        if w>=5:slow.append(dict(first=m.alias(start),size=n,group_wall=w))
    total=math.fsum(wall)
    audio=math.fsum(r["sec"] for r in table.values())
    return dict(available=True,n=len(table),groups=len(groups),size_histogram=dict(sorted(Counter(map(str,sizes)).items())),
                wall_seconds=m.tails(wall),total_group_wall=round(total,8),audio_seconds=round(audio,8),
                records_per_second=m.ratio(len(table),total),audio_seconds_per_second=m.ratio(audio,total),
                slow_ge_5s=sorted(slow,key=lambda v:(-v["group_wall"],v["first"])))

def paired_wall(ids,a,b):
    common=[k for k in ids if a[k]["elapsed"] is not None and b[k]["elapsed"] is not None]
    delta=[b[k]["elapsed"]-a[k]["elapsed"] for k in common]
    p95=lambda v:m.percentile(sorted(v[k]["elapsed"] for k in common),.95)
    return dict(common=len(common),both_ok=sum(a[k]["status"]==b[k]["status"]=="ok" for k in common),
        old_ok_new_failed=sum(a[k]["status"]=="ok" and b[k]["status"]!="ok" for k in ids),
        old_failed_new_ok=sum(a[k]["status"]!="ok" and b[k]["status"]=="ok" for k in ids),
        faster=sum(x<0 for x in delta),slower=sum(x>0 for x in delta),tied=sum(x==0 for x in delta),
        delta_seconds=m.tails(delta),p95_delta=round(p95(b)-p95(a),8) if common else None)

def timing(rows,singles,tags,pairs,ref,flags):
    out=dict(batch={t:batch_stats(rows[t]) for t in tags},single={},paired={},
             first_pass={mode:{t:trace_stats(g) for t,g in tables.items()}
                         for mode,tables in (("batch",rows),("single",singles))},
             single_anomalies={})
    selected=defaultdict(lambda:defaultdict(set))
    def add_events(t,k,r,mode):
        for event in EVENTS:
            if r["trace"][event] is True:selected[k][t].add(mode+"_"+event)
    for t,g in rows.items():
        for k,r in g.items():
            add_events(t,k,r,"batch")
            if r["status"]!="ok":selected[k][t].add("batch_failed")
            if "batch" in r and r["batch"][2]>=5:selected[k][t].add("batch_ge5")
    if not singles:return out,selected
    common=sorted(singles["base"],key=m.alias)
    sections=strata(common,ref,flags)
    for t,g in singles.items():
        out["single"][t]={label:wall_stats(ids,g) for label,ids in sections.items()
                          if label=="all" or label.startswith(("source/","seconds/"))}
        use=[k for k in common if g[k]["elapsed"] is not None]
        for k in sorted(use,key=lambda k:-g[k]["elapsed"])[:12]:selected[k][t].add("single_top12")
        cases=[]
        for k,r in g.items():
            add_events(t,k,r,"single")
            if r["status"]!="ok":selected[k][t].add("single_failed")
            if r["elapsed"] is None:selected[k][t].add("single_unmeasured")
            elif r["elapsed"]>=2:selected[k][t].add("single_ge2")
            reasons=sorted(s for s in selected.get(k,{}).get(t,()) if s.startswith("single_"))
            if reasons:
                wall=r["elapsed"]
                cases.append(dict(alias=m.alias(k),source=source(r["group"]),sec=r["sec"],
                                  elapsed=wall,rtf=m.ratio(wall,r["sec"]) if wall is not None else None,
                                  status=r["status"],reasons=reasons))
        out["single_anomalies"][t]=sorted(cases,key=lambda v:(v["elapsed"] is None,-(v["elapsed"] or 0),v["alias"]))
    for lhs,rhs in pairs:
        out["paired"].setdefault(lhs,{})[rhs]=paired_wall(common,singles[rhs],singles[lhs])
    return out,selected

def anomalies(rows,singles,tags,ref,selected):
    cases=[]
    for k in sorted(selected,key=m.alias):
        r=ref[k];versions={}
        for t in tags:
            x=rows[t][k];y=singles.get(t,{}).get(k)
            first,n,d=x.get("batch",(None,None,None))
            versions[t]=dict(batch_status=x["status"],group_wall=d,group_size=n,group_first=m.alias(first) if first else None,
                             single_status=y["status"] if y else None,elapsed=y["elapsed"] if y else None,
                             reasons=sorted(selected[k].get(t,())),batch_trace=x["trace"],
                             single_trace=y["trace"] if y else None)
        cases.append(dict(alias=m.alias(k),source=source(r["group"]),sec=r["sec"],
                          reasons=sorted(set().union(*selected[k].values())),models=versions))
    return cases


def report(batch,single):
    """Return a deidentified JSON-compatible dict. Inputs: model tag -> already authorized Path.
    Both mappings have the same keys; an empty single mapping explicitly omits latency.
    Output row arrays follow the exact tag order in inputs.tags.
    """
    need(isinstance(batch,dict) and isinstance(single,dict) and set(FIXED)<=batch.keys(),"required model tags")
    need(all(type(t) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_@.+-]{0,63}",t) for t in batch),"unsafe tag")
    need(not single or single.keys()==batch.keys(),"different models for latency")
    candidates=sorted(set(batch)-set(FIXED))
    tags=list(FIXED)+candidates
    pairs=[(t,r) for t in candidates for r in FIXED]+[("r02","v51"),("r02","base")]
    pairs.extend((t,u) for t in candidates for u in candidates if t>u)
    rows,hb=align_files({t:batch[t] for t in tags},"batch")
    singles,hs=align_files({t:single[t] for t in tags if single},"single",rows["base"])
    ids,flags,flagtype=unify(rows,singles)
    subset=sorted(singles.get("base",{}),key=m.alias)
    wall,chosen=timing(rows,singles,tags,pairs,rows["base"],flags)
    batch_table,score=tables(rows,ids,flags,tags,pairs)
    single_table=None
    if singles:
        single_table,ss=tables(singles,subset,flags,tags,pairs)
        drift={}
        for t in tags:
            a,b=rows[t],singles[t]
            drift[t]=dict(n=len(subset),changed=sum(m.norm(a[k]["hyp"])!=m.norm(b[k]["hyp"]) for k in subset),
                status_changed=sum(a[k]["status"]!=b[k]["status"] for k in subset),
                mark_changed=sum(score[t][k]["uncertain"]!=ss[t][k]["uncertain"] for k in subset),
                batch_to_single=direction(subset,score[t],ss[t]))
        single_table["versus_own_batch"]=drift
    # Numeric row values support independent wins/losses audits without transcripts or audio locations.
    matrix=[[m.alias(k),*[[score[t][k][f] for f in ROW_FIELDS] for t in tags]] for k in ids]
    return dict(schema=VERSION,inputs=dict(tags=tags,baselines=list(FIXED),candidates=candidates,
                sha256=dict(batch=hb,single=hs),seen=flagtype,paired_direction="candidate_minus_baseline",
                by_slice_columns=["lower","same","higher","delta"],single_threshold_s=2,batch_threshold_s=5,
                single_tail_n=12,marker_radius=2,trace_events=list(EVENTS),
                trace_coverage="Only explicit trace_complete on each unit warrants absent flags as negative.",
                first_pass_unit="piece or flat prediction; silent is not a decode failure",
                timing_limits="No separate first-pass/retry timing, OOM adjustment or prior process wait estimated."),
                batch=batch_table,single=single_table,timing=wall,
                rows=dict(columns=["alias",*tags],model_fields=list(ROW_FIELDS),data=matrix),
                cases=anomalies(rows,singles,tags,rows["base"],chosen))

def selftest(n=42):
    import io,random
    memory={}
    class MemoryPath(type(Path())):
        def open(self,mode,**kw):
            need(mode=="rb","read-only")
            return io.BytesIO(memory[str(self)])
    src=("scene","magic","yubao_sentence","audio/110_audio","ttrjs","douyin","luyin")
    tags=["base","trial","v51","r02"]
    def fake(tag,mode):
        count=n if mode=="batch" else min(n,108)
        out=[]
        for i in range(count):
            text=("十点钟不是四点，是五点左右。错了，我没有说过。" if i%2 else "模拟稿件不得导出。")
            if i%7==6:text="录"*8+"，"+"影"*11
            if i%29==1:text=""
            old=tag!="trial"
            h=text
            if i==0:h="[不确定]模拟空句" if old else "模拟空句"
            if i==2:h=text if old else "[不确定]"+text
            if i==3:h=text if old else "五点钟"
            if i%7==6:h=text+("发出一个虚构的尾部" if old else "")
            stat="ok"
            if tag=="trial" and i==4:h="[听不清]";stat="timeout"
            row=dict(id="validation-"+str(i+1),ref=text,hyp=h,group=src[i%7],status=stat,
                seen=old,in_source_train=i%3==0,mode=mode,sec=1.+(i%24),
                a="DONT_LEAK_PATH",elapsed=(None if i==1 else ((i+1)*.01 if i!=5 else 3.2)) if mode=="single" else None)
            if not old:
                p=dict(status=stat,trace_complete=True,whole_hyp="NEVER_FORWARD",token_ids=[23,24])
                row["pieces"]=[p]
                if i==6:
                    p.update(first_stop="repeat",retry_status=["ok","ok"],recovered=True)
                    row["pieces"].append(dict(status="silent",trace_complete=True))
                if i==7:
                    p.update(status="cap",first_stop="cap",retry_status=["ok","timeout"])
                    row["status"]="cap"
                if i==8:p.update(restored_from_empty=True)
                if i==9:p.update(check_incomplete=True)
                if i==10:
                    p.update(status="partial",check_incomplete=True)
                    row["status"]="partial"
                if i==11:
                    p.update(first_stop="cap",retry_status=["ok","ok"],recovered=True)
                    row["pieces"].append(dict(status="repeat",first_stop="repeat",trace_complete=True))
                    row["status"]="repeat"
                if i==12:
                    p.update(status="repeat",first_stop="repeat",retry_status=["ok","ok"])
                    row["status"]="repeat"
            if mode=="batch":
                row.update(group_first="validation-"+str((i//10)*10+1),group_size=min(10,n-(i//10)*10),
                           group_wall=5.3 if i//10==1 and tag=="trial" else .7)
            out.append(json.dumps(row,ensure_ascii=False))
        key=tag+"_"+mode
        memory[key]=("\n".join(out)+"\n").encode()
        return MemoryPath(key)
    a={t:fake(t,"batch") for t in tags}
    b={t:fake(t,"single") for t in tags}
    start=perf_counter()
    out=report(a,b)
    elapsed=perf_counter()-start
    raw=json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    need(not any(s in raw for s in ("DONT_LEAK_PATH","NEVER_FORWARD","token_ids","模拟","虚构","validation-","[听不清]")),"redaction")
    need(out["inputs"]["seen"]=="in_source_train","metadata")
    need(out["timing"]["batch"]["trial"]["groups"]==(n+9)//10,"deduplicate batch")
    need(out["timing"]["batch"]["trial"]["total_group_wall"]==round(.7*((n+9)//10-1)+5.3,8),"batch wall")
    need(out["timing"]["single"]["trial"]["all"]["measured"]==min(108,n)-1,"partial times")
    need(out["batch"]["tails"]["luyin20_open"]["suspect_n"]==sum(i%7==6 and i%29!=1 for i in range(n)),"tail cohort")
    pair=out["batch"]["paired"]["trial"]["r02"]
    w=pair["warnings"]["rows"]
    need(w["removed"]["both_mismatch"]==1 and w["added"]["new_exact_ok"]==1,"warning transition")
    need(pair["fields"]["failed"]["higher"]==5,"failed retained")
    need(sum(w["n"] for w in w.values())==n,"warning matrix")
    need(any(row["alias"]==m.alias("validation-5") and row["models"]["trial"]["single_status"]=="timeout"
             and row["models"]["base"]["elapsed"]==.05 for row in out["cases"]),"parallel anomaly")
    for mode,count in (("batch",n),("single",min(n,108))):
        a1=out["timing"]["first_pass"][mode]
        stats=a1["trial"]["recordings"];events=stats["events"]
        need(stats["n"]==stats["complete"]==count and stats["first_failed_final_ok"]==2,"recording coverage")
        need(a1["trial"]["units"]["n"]==count+2 and a1["trial"]["units"]["first_status"]["silent"]==1,
             "piece counts")
        need(events["retried"]["yes"]==4 and events["recovered"]["yes"]==2
             and events["retry_failed"]["yes"]==2 and events["check_incomplete"]["yes"]==2,
             "retry and pause events")
        need(all(x["unknown"]==count for x in a1["base"]["recordings"]["events"].values()),"unknown without trace")
        need(all(sum(c.values())==count for c in events.values()),"tri-state accounting")
    slow=out["timing"]["single_anomalies"]["trial"]
    need(slow[-1]["elapsed"] is None and "single_unmeasured" in slow[-1]["reasons"],"unmeasured requests")
    need(any(v["alias"]==m.alias("validation-7") and v["elapsed"]==.07 and
             "single_recovered" in v["reasons"] for v in slow),"quick retry listed")
    part=row_trace(dict(pieces=[dict(status="ok",first_stop="repeat",recovered=True),dict(status="ok")]))
    need(part["first_failed"] and part["recovered"] and part["check_incomplete"] is None,
         "positive evidence survives partial traces")
    for invalid in (dict(status="ok",first_stop="HIDDEN"),dict(status="ok",trace_complete="yes"),
                    dict(status="cap",trace_complete=True),dict(status="ok",recovered=True,retry_status=["ok","cap"])):
        try:piece_trace(invalid)
        except ValueError:pass
        else:raise AssertionError("invalid piece accepted")
    if n<=100:
        no_times=report(a,{})
        need(no_times["single"] is None and not no_times["timing"]["single"],"optional latency")
        need(not no_times["timing"]["single_anomalies"] and not no_times["timing"]["first_pass"]["single"],
             "no single traces without single measurements")
        rng=random.Random(214)
        for _ in range(150):
            items=[(rng.randint(-8,8),rng.randrange(9)) for _ in range(6)]
            exact=[(5+sum(d for j,(d,k) in enumerate(items) if i>>j&1))/
                   (7+sum(k for j,(d,k) in enumerate(items) if i>>j&1)) for i in range(64)]
            need(exclusion_range(5,7,items)==[round(min(exact),8),round(max(exact),8)],"exclusion bounds")
        for k,change in (("base_single",lambda x:x.split(b"\n",1)[1]),
                         ("trial_batch",lambda x:x.replace(b'"group_size": 10',b'"group_size": 8',1)),
                         ("trial_single",lambda x:x.replace(b'"in_source_train": true',b'"in_source_train": false',1))):
            tmp=memory[k]
            try:
                memory[k]=change(tmp)
                try:report(a,b)
                except ValueError:pass
                else:raise AssertionError("bad pairing accepted")
            finally:memory[k]=tmp
    print("[SLICE PASS] synthetic",n,"batch",min(n,108),"single",len(tags),"models",round(elapsed,3),"seconds",len(raw.encode()),"bytes")

if __name__=="__main__":
    p=argparse.ArgumentParser(description="Synthetic test only. No corpus or evaluation file CLI.")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--bench",action="store_true")
    opt=p.parse_args()
    if opt.self_test:selftest()
    if opt.bench:selftest(4284)
    if not (opt.self_test or opt.bench):p.print_help()

