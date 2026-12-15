"""Post hoc dev1 tail audit. No audio, manifests, other splits, or training.
From the remote project root with the original R02_metrics.py:
python -B r3_tail_review3.py --review-id 5517 > runs/R03_audit/tails2.json
Optional --extra E1@best=<SHA256 of dev_best/new.jsonl> (or F0). Never changes masks.
All outputs are aggregate diagnostics or validation line numbers. No row text.
"""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path("runs")
DEV = "2f92c7c0dfa65c404f619d6f1e781f9ba67e76aef0918958cc240b8d9ab4bdeb"
METRICS = "2c10c0fc6669aeb26a4d2e1280464436da67dd586f0023fe4d798a303d7b558c"
CORE = {
    "base":("R02_mid","base.jsonl","88c1a816321bfb749099ca3b244f8d3061c51231ee12674e1aaa692620cece8d"),
    "v51":("R02_mid","v51.jsonl","cfa19b939cf837391dd1a8f5bda66ce8012669277ab17032488153a28c7393db"),
    "r02":("R02_lastdev","release.jsonl","cc4f50f953aa06a2266babf7ba47591b22d2d6a3d6ff93c433621e62ef059b21"),
    "e0":("R03_E0_dev_best","new.jsonl","e98298ec4a680721b56e64d21877753ef0aec82dd4eba770ec6f8755cc1ef0d0"),
}
SOURCES = {"magic","luyin","scene","ttrjs","douyin","audio/110_audio","yubao_sentence"}


def check(ok):
    if not ok:
        raise ValueError


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MissingSourceFlag(ValueError):
    pass


class InconsistentSourceFlag(ValueError):
    pass


def unify_seen(rows,flags):
    # Existing "seen" can depend on training stage. Verify the independently
    # saved full-training-text flag on every ID before changing any in-memory row.
    check(flags.keys()==rows.keys())
    ref=flags["base"]
    for tag,g in rows.items():
        check(g.keys()==flags[tag].keys()==ref.keys())
        for k in g:
            if type(flags[tag][k]) is not bool:
                raise MissingSourceFlag
            if flags[tag][k] is not ref[k]:
                raise InconsistentSourceFlag
    report=dict(field="in_source_train",rows=len(ref),positive=sum(ref.values()),
                changed={t:sum(r["seen"] is not ref[k] for k,r in g.items()) for t,g in rows.items()})
    for tag,g in rows.items():
        for k,r in g.items():
            r["seen"]=flags[tag][k]
    return report


def load(extra):
    paths, hashes, rows, files = {}, {}, {}, dict(CORE)
    flags={}
    for item in extra:
        match = re.fullmatch(r"(E[1-9]|F[012]|EP[012]|EC[01])@([1-9][0-9]{1,5}|best)=([a-fA-F0-9]{64})",item)
        check(match is not None)
        name, step, digest = match.groups()
        check(name.lower() not in files)
        files[name.lower()] = (("R03_c_dev1_R03_"+name+"_"+step,"pred.jsonl",digest.lower()) if name in ("F0","F1","F2") else ("R03_"+name+"_dev_"+step,"new.jsonl",digest.lower()))
    for tag,(folder,file,digest) in files.items():
        path=ROOT/folder/file
        check(not any(p.is_symlink() for p in (ROOT,path.parent,path)) and path.is_file())
        if tag in ("f0","f1","f2"):
            cfg=json.loads((path.parent/"binding.json").read_bytes())
            check(cfg["scope"]=="dev1" and cfg["model"]["model"]["adapter"]["tag"]=="R03_"+tag.upper())
            check(json.loads((path.parent/"completed.json").read_bytes())["sha256"]==digest)
        elif tag not in CORE:
            for file2 in ("ids.json","binding.json"):
                check(not (path.parent/file2).is_symlink())
            ids=json.loads((path.parent/"ids.json").read_bytes())
            cfg=json.loads((path.parent/"binding.json").read_bytes())
            check(hashlib.sha256(json.dumps(ids).encode()).hexdigest()==DEV==cfg["selection"])
        check(sha(path)==digest)
        rows[tag]=m.read_file(path)
        paths[tag],flags[tag]={},{}
        for r in map(json.loads,path.read_bytes().splitlines()):
            k=r["id"]
            check(k not in paths[tag] and k in rows[tag])
            paths[tag][k]=r["a"]
            flags[tag][k]=r.get("in_source_train")
        check(paths[tag].keys()==rows[tag].keys())
        check(paths[tag]==paths["base"] and sha(path)==digest)
        hashes[tag]=digest
    report=unify_seen(rows,flags)
    keys=m.check_pairs(rows)
    check(len(keys)==487 and all(re.fullmatch(r"validation-[1-9][0-9]*",k) for k in keys))
    keys.sort(key=num)
    check(hashlib.sha256(json.dumps(keys).encode()).hexdigest()==DEV)
    check(all(v["mode"]=="batch" and v["group"] in SOURCES for g in rows.values() for v in g.values()))
    return keys,rows,hashes,report


def num(k):
    return int(k.split("-")[1])


def last_row(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev


def tail(a,b,score):
    # Global tie range for pure terminal insertions. A diagonal-favoring traceback
    # may snap the final reference character to a later occurrence in the tail.
    check(a)
    prev=last_row(a[:-1],b)
    ending=[len(a)]
    costs=[len(a)]
    for j,y in enumerate(b,1):
        end=min(prev[j]+1,prev[j-1]+(a[-1]!=y))
        ending.append(end)
        costs.append(min(end,costs[-1]+1))
    err=score["errors"]
    check(costs[-1]==err)
    sizes=[len(b)-j for j,e in enumerate(ending) if e+len(b)-j==err]
    strict=min(sizes)
    check(strict==len(b)-m.align(a,b)[2][-1] and strict<=score["insert"])
    # Prefer the latest best prefix, so ties cannot lengthen this candidate.
    best=min(costs)
    end=max(i for i,c in enumerate(costs) if c==best)
    ops,_,_=m.align(a,b[:end])
    suffix=b[end:]
    anchor=(len(a)>=4 and best*2<=len(a) and ops[-4:].count("=")>=2)
    penalty=err-best
    check(0<=penalty<=len(suffix))
    long=(penalty>=6 and score["insert"]>=6 and anchor)
    echo=bool(m.ECHO.search(suffix) or (len(suffix)>=6 and suffix in b[:end]))
    return dict(strict=strict,possible=max(sizes),tail=suffix,penalty=penalty,
                anchored=anchor,long=long,repeat=echo,usable=long and not echo and not score["failed"])


def agreement(a,x,y):
    # Require a novel exact run, plus substantial monotone common content.
    if not (x["usable"] and y["usable"]):
        return False
    s,t=x["tail"],y["tail"]
    common=m.lcs_size(s,t)
    if common<5 or common*3<2*min(len(s),len(t)):
        return False
    for i,_,n in SequenceMatcher(None,s,t,autojunk=False).get_matching_blocks():
        if n>=4 and len(set(s[i:i+n]))>=3 and s[i:i+n] not in a:
            return True
    return False


def strata(raw,sec):
    raw=raw.strip()
    clean=unicodedata.normalize("NFKC",raw)
    bare=clean.rstrip('”’"\'」』】)》] ')
    terminal=bool(re.search(r"[。.!?！？…]$",bare))
    comma="," in clean or "、" in clean
    end="terminal" if terminal else "weak" if re.search(r"[,、:;]$",bare) else "open"
    n=len(m.norm(raw))
    out=["punct_"+end,"comma" if comma else "no_comma",
         "raw20" if len(raw)==20 else "raw_lt20" if len(raw)<20 else "raw_gt20",
         "norm20" if n==20 else "norm_lt20" if n<20 else "norm_gt20"]
    if not terminal:
        out.append("no_terminal")
        if comma: out.append("comma_no_terminal")
        if len(raw)==20:
            out.append("raw20_no_terminal")
            if comma:out.append("raw20_comma_no_terminal")
            if sec>=8:out.append("raw20_no_terminal_8s")
        if n==20:out.append("norm20_no_terminal")
    if sec>=8:out.append("at_least_8s")
    return out


def stats(keys,s,t):
    a=Counter()
    for k in keys:
        x,y=s[k],t[k]
        for f in ("n","chars","errors","insert","delete","sub","failed","echo","drop6"):
            a[f]+=x[f]
        a["all_insert6"]+=int(x["insert"]>=6)
        a["terminal_insert_chars"]+=y["strict"]
        a["terminal6"]+=int(y["strict"]>=6)
        a["possible_terminal6"]+=int(y["possible"]>=6)
        a["long6"]+=int(y["long"])
        a["usable6"]+=int(y["usable"])
        a["long6_repeat"]+=int(y["long"] and y["repeat"])
        a["long6_penalty"]+=y["penalty"] if y["long"] else 0
        a["long10"]+=int(y["long"] and y["penalty"]>=10 and x["insert"]>=10)
    a["cer"]=m.ratio(a["errors"],a["chars"])
    return dict(a)


def exclusion_bounds(other_d,other_n,diffs):
    # Sharp extrema under all subsets of suspect rows dropped symmetrically.
    check(other_n>0 and all(n>0 for _,n in diffs))
    vals=[other_d/other_n]
    for reverse in (False,True):
        d,n=other_d,other_n
        for di,ni in sorted(diffs,key=lambda z:z[0]/z[1],reverse=reverse):
            d+=di
            n+=ni
            vals.append(d/n)
    return [round(min(vals),8),round(max(vals),8)]


def compare(keys,flags,rows,scores,left,right):
    clean=[k for k in keys if k not in flags]
    def diff(k):
        a,b=scores[left][k],scores[right][k]
        return a["errors"]-b["errors"],a["chars"]
    dc=sum(diff(k)[0] for k in clean)
    nc=sum(diff(k)[1] for k in clean)
    flagged=[diff(k) for k in flags]
    # Reverse triangle inequality. If only flagged references change, each
    # revised difference of edit counts is bounded by hypothesis distance.
    radius=sum(last_row(m.norm(rows[left][k]["hyp"]),m.norm(rows[right][k]["hyp"]))[-1] for k in flags)
    return dict(keep_n=len(clean),keep_chars=nc,keep_delta_errors=dc,keep_delta_cer=m.ratio(dc,nc),
                any_exclusion_delta_cer=exclusion_bounds(dc,nc,flagged),
                any_relabel_delta_errors=[dc-radius,dc+radius],
                flag_delta_errors=sum(d for d,_ in flagged),
                keep_delta_insert=sum(scores[left][k]["insert"]-scores[right][k]["insert"] for k in clean),
                keep_delta_delete=sum(scores[left][k]["delete"]-scores[right][k]["delete"] for k in clean))


def audit(extra,review):
    keys,rows,hashes,report=load(extra)
    scores={tag:{k:m.score(g[k]) for k in keys} for tag,g in rows.items()}
    check([sum(scores[t][k]["errors"] for k in keys) for t in CORE]==[4359,1764,1743,1746])
    db=rows["base"]
    tails={tag:{k:tail(m.norm(db[k]["ref"]),m.norm(g[k]["hyp"]),scores[tag][k])
                for k in keys} for tag,g in rows.items()}
    groups=defaultdict(list)
    hist=defaultdict(Counter)
    index=defaultdict(set)
    for k in keys:
        ref=db[k]["ref"]
        a=m.norm(ref)
        src=db[k]["group"]
        groups["all"].append(k)
        hist[src+"/raw"][str(len(ref.strip()))]+=1
        hist[src+"/norm"][str(len(a))]+=1
        for section in strata(ref,db[k]["sec"])+["all"]:
            groups[src+"/"+section].append(k)
            if section!="all":groups["all/"+section].append(k)
        for t in rows:
            y=tails[t][k]
            if y["strict"]>=6:index[t+"/terminal6"].add(k)
            if y["possible"]>=6:index[t+"/possible_terminal6"].add(k)
            if y["long"]:index[t+"/long6"].add(k)
            if y["usable"]:index[t+"/usable6"].add(k)
            if scores[t][k]["insert"]>=6:index[t+"/insert6"].add(k)
        for x,y in combinations(rows,2):
            if agreement(a,tails[x][k],tails[y][k]):
                name=x+"_"+y
                index["pair/"+name].add(k)
                index[x+"/agreed"].add(k)
                index[y+"/agreed"].add(k)
                if x in CORE and y in CORE:
                    index["core_agreed"].add(k)
                    if {x,y}!={"r02","e0"}:
                        index["cross_agreed"].add(k)
                        if tails[x][k]["strict"]>=6 and tails[y][k]["strict"]>=6:
                            index["cross_strict"].add(k)
            if x in CORE and y in CORE and tails[x][k]["long"] and tails[y][k]["long"]:
                index["core_two_long"].add(k)
        if any(tails[t][k]["long"] for t in CORE):index["core_any_long"].add(k)
        if any(scores[t][k]["insert"]>=6 for t in CORE):index["core_any_insert6"].add(k)
    manual={"validation-"+str(i) for i in review}
    check(manual<=set(keys))
    flags={k:set(index[k]) for k in ("cross_strict","cross_agreed","core_agreed","core_two_long",
                                     "core_any_long","core_any_insert6")}
    flags.update(none=set(),luyin=set(groups["luyin/all"]))
    for label in ("raw20","raw20_no_terminal","raw20_comma_no_terminal","norm20_no_terminal"):
        flags["luyin_"+label]=set(groups.get("luyin/"+label,[]))
    flags["cross_or_luyin20"]=flags["cross_agreed"]|flags["luyin_raw20_no_terminal"]
    if manual:
        flags["review"]=manual
        flags["cross_or_review"]=flags["cross_agreed"]|manual
        groups["review"]=sorted(manual)
    for label,ks in flags.items():
        if ks:groups["suspect/"+label]=sorted(ks)
    summaries={}
    for name,ks in groups.items():
        if not ks:continue
        obj={tag:stats(ks,scores[tag],tails[tag]) for tag in rows}
        for tag in rows:
            obj[tag]["agreed6"]=len(set(ks)&index[tag+"/agreed"])
        obj["counts"]={x:len(set(ks)&flags[x]) for x in ("cross_strict","cross_agreed",
                       "core_agreed","core_two_long","core_any_long","core_any_insert6")}
        summaries[name]=obj
    pairs=[(x,y) for x,y in (("r02","v51"),("r02","base"),("v51","base"))]
    for t in rows:
        if t not in ("base","v51","r02"):
            for u in ("base","v51","r02","e0"):
                if t!=u:pairs.append((t,u))
    sensitivity={}
    for name,ks in flags.items():
        sensitivity[name]=dict(removed=len(ks),pairs={x+"_minus_"+y:compare(keys,ks,rows,scores,x,y)
                                                      for x,y in pairs})
    # Fixed masks use the four original systems only. Additional model pairs
    # are diagnostic. Group and index keys derive only from whitelisted tags.
    return dict(version="R03_tail_dev1_v3",script=sha(__file__),inputs=hashes,selection=DEV,seen_audit=report,
                metrics=METRICS,n=len(keys),length_histograms=hist,groups=summaries,
                sensitivity=sensitivity,indices={k:sorted(map(num,v)) for k,v in index.items()},
                mask_indices={k:sorted(map(num,v)) for k,v in flags.items()})


def selftest():
    import itertools, random
    rows={tag:{"k":{"seen":tag=="base"}} for tag in CORE}
    flags={tag:{"k":False} for tag in CORE}
    for bad,expected in ((None,MissingSourceFlag),(0,MissingSourceFlag),(True,InconsistentSourceFlag)):
        flags["e0"]["k"]=bad
        try:
            unify_seen(rows,flags)
        except expected:
            check(rows["base"]["k"]["seen"] is True)
        else:
            raise ValueError
    flags["e0"]["k"]=False
    result=unify_seen(rows,flags)
    check(result["changed"]["base"]==1 and all(g["k"]["seen"] is False for g in rows.values()))
    rng=random.Random(512)
    for _ in range(300):
        a="".join(rng.choices("abc",k=rng.randint(1,17)))
        b="".join(rng.choices("abc",k=rng.randint(0,27)))
        s=m.score(dict(ref=a,hyp=b,status="ok"))
        y=tail(a,b,s)
        check(y["strict"]<=y["possible"] and y["penalty"]<=len(y["tail"]))
    for _ in range(30):
        pairs=[(rng.randint(-9,12),rng.randint(1,10)) for j in range(7)]
        brute=[(3+sum(x for x,_ in subset))/(8+sum(y for _,y in subset))
               for size in range(8) for subset in itertools.combinations(pairs,size)]
        check(exclusion_bounds(3,8,pairs)==[round(min(brute),8),round(max(brute),8)])
    a="今天天气晴朗"
    def calc(end):
        return tail(a,a+end,m.score(dict(ref=a,hyp=a+end,status="ok")))
    x=calc("明早我们一起去远足")
    y=calc("明早我们一起去郊游")
    check(agreement(a,x,y) and not agreement(a,x,calc("晚上早点关灯休息")))
    check(not calc(a)["usable"] and not calc("是是是是是是")["usable"])
    check("raw20_comma_no_terminal" in strata("天"*8+"，"+"空"*11,9.2))
    check("raw20_comma_no_terminal" not in strata("天"*8+"，"+"空"*10+"。",9.2))
    return {"synthetic_checks":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--review-id",action="append",type=int,default=[])
    parser.add_argument("--extra",action="append",default=[])
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    try:
        import R02_metrics as m
        check(sha(m.__file__)==METRICS)
        result=selftest() if args.self_test else audit(args.extra,args.review_id)
        print(json.dumps(result,allow_nan=False,sort_keys=True,separators=(",",":")))
    except Exception as exc:
        print("Tail audit failed:",type(exc).__name__,file=sys.stderr)
        sys.exit(1)
