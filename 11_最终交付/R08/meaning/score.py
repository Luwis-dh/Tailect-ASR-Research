"""Predeclared diagnostic scoring. Only opaque system IDs (A,B,...) appear in the report.
Read selected, authorized old transcripts solely to check the sensitivity of each cue.
Write no transcripts, file names, recordings, or personal labels. No test or new task panel.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, json, math, os, re, statistics
import prepare as p

STATES = {"写入","原稿已有","待听","保持原稿"}
SAFE = {"magic","scene","ttrjs","luyin","douyin","yubao_sentence"}
POSITIVES = {"support", "shared", "foil"}

def normalized(text):
    # Preserve characters on both sides of punctuation; boundary cases have separate cues.
    return p.norm(re.sub(r"\[[^\]]*\]|【[^】]*】","",text))

def has(d,cond):
    return int(bool(cond and d.get("complete",False) and d.get("nonempty",False)))

def evaluate(c,txt):
    """One textual test. True does not imply that the system understood the statement."""
    literal=c["word"] in txt
    cue=bool(c["need"]) and all(re.search(pat,txt) is not None for pat in c["need"])
    clash=bool(c["forbid"] and re.search(c["forbid"],txt))
    return literal,cue,clash

def hits(pred,sec):
    # Invalid fields do not permit a timing credit.
    result=[]
    for h in pred.get("hits",[]):
        p.check(isinstance(h,dict) and isinstance(h.get("word"),str) and h["word"].strip(),"missing hit word")
        state=h.get("state")
        p.check(state in STATES,"invalid hit state")
        a,b=h.get("start"),h.get("end")
        score=h.get("score")
        ok=all(type(v) in (int,float) and math.isfinite(v) for v in (a,b)) and 0<=a<b<=sec+.06
        rank=score if type(score) in (int,float) and math.isfinite(score) else -math.inf
        result.append(dict(word=h["word"],lo=a if ok else None,hi=b if ok else None,
                           rank=rank,state=state,used=(h.get("used") is True),ok=ok))
    return result

def span_ok(h,span):
    return bool(span and h["ok"] and span[0]<=(h["lo"]+h["hi"])/2<=span[1])

def measure(r,c,pred,available,ref_pass):
    make=pred["complete"]
    txt=normalized(pred["text"])
    per=[h for h in available if h["word"]==c["word"]]
    states={h["state"] for h in per}
    a=max(per,key=lambda h:h["rank"],default=None)
    literal,cue,clash=evaluate(c,txt)
    valid=bool(make and txt)
    # A foil without positive alternative evidence can expose intrusions but cannot earn "correct".
    scored=c['kind'] in POSITIVES and bool(c["need"]) and not r["duplicate_pcm"]
    strict=c["form"]=="near" and c.get("strict") is not False and c['role']!="none"
    explicit=c["strict"] is True and strict
    overlap=r["overlap"]
    contact=any(overlap[k] for k in ("id_seen","pcm_seen","script_seen","similar","embedded"))
    voice="unknown" if overlap["speaker_seen"] is None else "seen" if overlap["speaker_seen"] else "other_label"
    location=bool(c['span']) and strict
    d=dict(id=r["id"],record=r["record"],tag=c["tag"],word=c["word"],kind=c["kind"],form=c["form"],
           tier=c["tier"],role=c["role"],group=c["group"],note_key=c.get("flag",""),scored=scored,
           contact=contact,voice=voice,speaker=overlap.get("speaker"),script=overlap["script"],
           strict_near=strict,explicit_near=explicit,complete=make,nonempty=bool(txt),
           reference_pass=ref_pass,literal=literal,cue=cue,clash=clash,
           passed=bool(scored and valid and cue and not clash),candidate=bool(per),used=any(h["used"] for h in per),
           states=sorted(states),hit_count=len(per),invalid_times=sum(not h['ok'] for h in per),
           written=("写入" in states),existing=("原稿已有" in states),deferred=("待听" in states),
           kept=("保持原稿" in states),location=location,
           center_top=bool(valid and location and a and span_ok(a,c['span'])),
           center_any=bool(valid and location and any(span_ok(h,c['span']) for h in per)),
           center_written=bool(valid and location and any(span_ok(h,c['span']) and h["state"]=="写入" for h in per)))
    # Timing is provisional. Even a complete sentence and centrally placed candidate can be unrelated.
    d["joint_top"]=bool(d["center_top"] and d["passed"])
    d["literal_but_failed"]=bool(scored and literal and not d["passed"])
    d["pass_without_literal"]=bool(scored and d["passed"] and not literal)
    return d

def index_preds(fn,allowed):
    preds={}
    for z in p.rows(fn):
        key=z.get("id")
        p.check(key in allowed and key not in preds,"unexpected or duplicate audio ID")
        p.check(type(z.get("complete")) is bool,"complete must be boolean")
        p.check(isinstance(z.get("text"),str) and isinstance(z.get("hits",[]),list),"text/hits type mismatch")
        preds[key]=z
    p.check(set(preds)==allowed,"missing predictions: "+str(len(allowed)-len(preds)))
    return preds

def old_text(data):
    # Opt in only to the 406 historical IDs, never parse any other transcript.
    approved=set(map(int,p.PERMIT.read_text().split()))
    field={z["record"]:z for z in data}
    old={}
    for split in ("train","validation"):
        with (p.DATA/(split+".jsonl")).open('rb') as stream:
            for i,line in enumerate(stream,1):
                key=split+"-"+str(i)
                if key not in field:continue
                p.check(split!="train" or i in approved,"unapproved ID")
                p.check(b"110_audio" not in line,"restricted item")
                a=json.loads(line)
                r=field[key]
                p.check(p.source(a["audio"])==r["source"] and r["source"] in SAFE,"source mismatch")
                t=p.norm(a["text"].split("<asr_text>")[-1])
                p.check(p.sha(("r08t/"+t).encode())[:20]==r["overlap"]["script"],"script changed")
                old[r["id"]]=t
    p.check(len(field)==len(data)==len(old),"unexpected duplicate or old ID missing")
    return old

def controls(data,old,bank):
    # Deliberately poor textual counterfactuals. These are not systems or audio results.
    keys=sorted(old)
    text="".join(sorted(z["word"] for z in bank))
    def pack(t):return dict(text=t,complete=True,hits=[])
    return {
        "old_reference":{k:pack(old[k]) for k in keys},
        "all_registered_words":{k:pack(text) for k in keys},
        "unrelated_sentence":{k:pack(old[keys[(i+1)%len(keys)]]) for i,k in enumerate(keys)},
        "empty":{k:pack("") for k in keys},
    }

def test_all(data,old,bank,systems):
    output={}
    for name,v in systems.items():
        checks=[]
        status=Counter()
        for r in data:
            item=v[r["id"]]
            hh=hits(item,r["sec"])
            status.update(dict(utterances=1,complete=int(item["complete"]),
                               empty=int(not normalized(item["text"])),hits=len(hh),
                               any_hits=int(bool(hh)),invalid_times=sum(not h["ok"] for h in hh),
                               writes=sum(h["state"]=="写入" for h in hh)))
            for c in r["checks"]:
                _,a,b=evaluate(c,old[r["id"]])
                checks.append(measure(r,c,item,hh,bool(a and not b)))
        output[name]=(dict(status),checks)
    return output

def group_stats(ds):
    known={z["speaker"] for z in ds if z["speaker"]}
    out=dict(n=len(ds),n_utterances=len({d['id'] for d in ds}),n_words=len({d["word"] for d in ds}),
             n_scripts=len({d["script"] for d in ds}),n_known_labels=len(known))
    for k in ["complete","nonempty","literal","cue","clash","candidate","written","existing","deferred","kept","used","location"]:
        out[k]=sum(bool(z[k]) for z in ds)
    d=[z for z in ds if z['scored']]
    out['n_checked']=len(d)
    for k in ["passed","literal_but_failed","pass_without_literal","center_top","center_any","center_written","joint_top"]:
        out[k]=sum(int(z[k]) for z in d)
    out['n_checked_locations']=sum(int(z['location']) for z in d)
    out['no_reference_pass']=sum(not z["reference_pass"] for z in d)
    out['pass_when_ref_pass']=sum(z['passed'] and z['reference_pass'] for z in d)
    out['clash_and_cue']=sum(z['clash'] and z['cue'] for z in d)
    out['written_and_clash']=sum(z['written'] and z['clash'] for z in ds)
    out['candidate_and_clash']=sum(z['candidate'] and z['clash'] for z in ds)
    out['nonempty_failures']=sum(z["complete"] and z["nonempty"] and not z['passed'] for z in d)
    out["macro_pass_by_word"]=macro(d,"word","passed")
    return out

def macro(ds,by,metric):
    values=defaultdict(list)
    for z in ds:values[z[by]].append(int(z[metric]))
    return round(statistics.mean(statistics.mean(v) for v in values.values()),6) if values else None

def pair_stats(a,b):
    # Keep raw denominators visible. Overlapping historical groups are not independent trials.
    p.check([z["tag"] for z in a]==[z["tag"] for z in b],"inconsistent check rows")
    pairs=[(x,y) for x,y in zip(a,b) if x["scored"] and y["scored"]]
    counts=dict(n=len(pairs))
    for k in ("literal","passed","clash","written","joint_top"):
        counts[k+"_gain"]=sum(not x[k] and y[k] for x,y in pairs)
        counts[k+"_loss"]=sum(x[k] and not y[k] for x,y in pairs)
    counts["new_literal_prior_pass"]=sum(not x["literal"] and y["literal"] and x["passed"] for x,y in pairs)
    counts["new_literal_final_fail"]=sum(not x["literal"] and y["literal"] and not y["passed"] for x,y in pairs)
    counts["new_literal_new_pass"]=sum(not x["literal"] and y["literal"] and not x["passed"] and y["passed"] for x,y in pairs)
    counts["new_pass_no_new_literal"]=sum(not x["passed"] and y["passed"] and not (not x["literal"] and y["literal"]) for x,y in pairs)
    counts["new_pass_without_write"]=sum(not x["passed"] and y["passed"] and not y["written"] for x,y in pairs)
    counts["new_clash_with_write"]=sum(not x["clash"] and y["clash"] and y["written"] for x,y in pairs)
    return counts

def partitions(rows,word_info):
    groups=defaultdict(list)
    for d in rows:
        k=d["kind"]
        tier=d["tier"]
        contact=d["contact"]
        pre=tier=="pre"
        item=word_info.get(d["word"])
        cold=bool(d["role"]=="add" and item and not any(item[a] for a in ("id_seen","pcm_seen","script_seen")))
        d["demo_class"]="no_demo" if item is None else "factory" if d["role"]=="factory" else "add_no_exact" if cold else "add_overlap"
        groups[k].append(d)
        groups["tier/"+tier+"/"+k].append(d)
        groups["reading/"+d["form"]+"/"+k].append(d)
        groups["demo/"+d["demo_class"]+"/"+k].append(d)
        groups["word/"+d["word"]+"/"+k].append(d)
        if d["location"]:
            groups["timing/"+k].append(d)
        if pre and not contact:
            groups["pre_disjoint/"+k].append(d)
            groups["pre_disjoint/"+d["voice"]+"/"+k].append(d)
            if d["reference_pass"]:
                groups["ref_also_passes/pre_disjoint/"+k].append(d)
                if d["strict_near"]:
                    groups["ref_also_passes/pre_disjoint/near/"+k].append(d)
            if d["strict_near"]:
                groups["pre_disjoint/near/"+k].append(d)
            if cold:
                groups["pre_disjoint/add_no_exact/"+k].append(d)
                if d["strict_near"]:
                    groups["pre_disjoint/add_no_exact/near/"+k].append(d)
                    if d["voice"]=="other_label":
                        groups["pre_disjoint/add_no_exact/near/other_label/"+k].append(d)
        if d["group"]=="C":
            groups["cash/"+d["note_key"]+"/"+k].append(d)
        if d["form"]=="near" and k in ("foil","shared"):
            groups["same_sound_alternative/"+k].append(d)
        if d["form"]=="far" and k=="support":
            groups["different_sound_support"].append(d)
    # Keep the central absence of evidence explicit even when no cases qualify.
    for k in ("support","foil","shared"):
        for code in ("pre_disjoint/add_no_exact/near/","pre_disjoint/add_no_exact/near/other_label/"):
            groups.setdefault(code+k,[])
    return groups

def summarize(test,word_info):
    systems={}
    comparisons={}
    base=None
    for name,(stats,records) in test.items():
        buckets=partitions(records,word_info)
        systems[name]=dict(run=stats,bins={k:group_stats(d) for k,d in sorted(buckets.items())})
        if base is None:
            base=name,buckets
        else:
            comparisons[base[0]+"_to_"+name]={k:pair_stats(base[1][k],d) for k,d in sorted(buckets.items())}
    return dict(systems=systems,paired=comparisons)

def records_file(test):
    return "".join(p.dump(dict(system=system,**d))+"\n"
                   for system,(_,rows) in test.items() for d in rows)

def verify():
    lock=(p.HERE/"score.sha256").read_text().splitlines()
    files={f:h for h,f in [l.split("  ",1) for l in lock]}
    p.check(set(files)=={"score.py","prepare.py","catalog.jsonl","bank.jsonl","meaning.summary.json","meaning.overlap.jsonl"},
            "incomplete scoring lock")
    p.validate(files)
    src=json.loads((p.HERE/"meaning.summary.json").read_text(encoding="utf-8"))
    p.validate(src["files"])
    for k,v in src["sources"].items():
        p.check(p.digest(p.ROOT/k)==v,"source digest changed")
    return src

def main():
    os.umask(0o077)
    args=argparse.ArgumentParser()
    args.add_argument("--out",required=True,help="new report name under meaning")
    args.add_argument("--audit",action="store_true",help="old references + artificial text controls only")
    args.add_argument("runs",nargs="*",help="opaque upper-case identifiers, e.g. A=/private/a.jsonl B=/private/b.jsonl")
    a=args.parse_args()
    p.check(Path.cwd().resolve()==p.ROOT,"run from bound root")
    p.check(re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_-]*",a.out),"bad output name")
    p.check(bool(a.runs)!=a.audit,"provide runs or --audit")
    src=verify()
    data=list(p.rows(p.HERE/"meaning.gold.jsonl"))
    bank=list(p.rows(p.HERE/"bank.jsonl"))
    word_info={r["word"]:r for r in p.rows(p.HERE/"meaning.overlap.jsonl") if r["word"]}
    allowed={z["id"] for z in data}
    p.check(len(allowed)==len(data)==406 and len(word_info)==len(bank)==82,"unexpected evidence set")
    old=old_text(data)
    tagged={}
    methods={}
    if a.audit:
        methods=controls(data,old,bank)
    else:
        for task in a.runs:
            name,eq,path=task.partition("=")
            p.check(eq and re.fullmatch("[A-Z][0-9]?",name) and name not in methods,"invalid anonymous run ID")
            fn=Path(path)
            tagged[name]=p.digest(fn)
            methods[name]=index_preds(fn,allowed)
    tests=test_all(data,old,bank,methods)
    stats=summarize(tests,word_info)
    stats.update(mode="text_controls" if a.audit else "systems",runs=tagged,
                 gold=src["files"]["meaning.gold.jsonl"],score_lock=p.digest(p.HERE/"score.sha256"))
    out=dict()
    out["items.jsonl"]=records_file(tests)
    stats["items_sha256"]=p.sha(out["items.jsonl"].encode())
    out["summary.json"]=json.dumps(stats,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    p.write(p.HERE/("audit_"+a.out),out)
    brief={name:{k:{j:g[j] for j in ("n","n_checked","literal","clash","passed","location","joint_top")}
                 for k,g in st["bins"].items() if k in ("support","foil","shared","pre_disjoint/support","pre_disjoint/add_no_exact/near/support")}
           for name,st in stats["systems"].items()}
    print(p.dump(brief))

if __name__=="__main__":
    main()

