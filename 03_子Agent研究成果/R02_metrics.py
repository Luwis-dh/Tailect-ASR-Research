"""R02: paired lexical proxies and tail latency, stdlib only. See R02_metrics.md."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import unicodedata

MARK = re.compile(r"\[\s*(?:听不清|不确定)\s*\]")
NEG = re.compile(r"没有|没(?:有|能|法|得|事|来|去|看|人|钱|用|在|到|过|听)?|不|勿|未(?!来|必然)|无(?!锡)|别(?=再|去|说|动|弄|给|想|打|走|来|跑|让|碰|怕|看|管|急|着急|把|哭|叫|找|买|开|做|乱|吃|拿)|莫(?=要|动|去|说|急|来|怕)")
CORR = re.compile(r"不对|说错|说反|改口|口误|更正|改成|改为|我是说|重新说|错了|不是(?=.{0,10}是)")
APPROX = re.compile(r"左右|大概|差不多|大约|上下|将近|约莫|大致|约(?=[0-9零一二三四五六七八九十百千万两])|多一点|不到|多钟")
DIGITS = "零一二三四五六七八九〇两幺"
NUM = re.compile(r"((?:[0-9零一二三四五六七八九十百万亿〇两幺]|千(?!米|克))+)\s*"
                 r"(点钟|分钟|小时|公斤|千克|公里|千米|毫升|厘米|块钱|个月|个人|岁|点|时|分|秒|年|月|日|号|天|周|星期|元|块|毛|角|斤|米|里|升|吨|度|层|楼|个|人|位|次|趟|件|台|辆|家|本|张|条|只|份|间|套|瓶|袋|箱|头|户|单|倍|%|成|岁|处)?")
UNITS = {"点钟": "点", "时": "点", "块钱": "元", "块": "元", "个人": "人", "位": "人",
         "千克": "公斤", "千米": "公里", "毛": "角"}
FACTOR = {"十":10,"百":100,"千":1000,"万":10000,"亿":100000000}
ECHO = re.compile(r"(.)\1{5,}|(.{2,24}?)\2{2,}")
SPLIT = re.compile(r"(?<![0-9])[.]|[.](?![0-9])|[。！？!?；;\r\n]+")
CLAUSE = re.compile(SPLIT.pattern + r"|[,，]+")
STATUSES = ("ok", "timeout", "cap", "repeat", "error")


def clear(text):
    return MARK.sub("", unicodedata.normalize("NFKC", text).casefold())


def norm(text):
    return "".join(c for c in clear(text) if c.isalnum())


def number_value(token):
    t = token.translate(str.maketrans(DIGITS, "0123456789021"))
    if t.isdigit() or len(t) > 24:
        return t  # preserve leading zeroes in serials
    total = section = 0
    pending = ""
    for c in t:
        if c.isdigit():
            pending += c
            continue
        f = FACTOR[c]
        if f <= 1000:
            section += int(pending or "1") * f
        elif f == 10000:
            section = (section + int(pending or "0") or 1) * f
        else:
            total = (total + section + int(pending or "0") or 1) * f
            section = 0
        pending = ""
    return str(total + section + int(pending or "0"))


def numbers(raw):
    nums, facts = [], []
    for m in NUM.finditer(clear(raw)):
        token, unit = m.groups()
        if unit is None and token in ("一", "两", "幺"):
            continue
        val = number_value(token)
        nums.append(val)
        if unit:
            facts.append((val, UNITS.get(unit, unit)))
    return nums, facts


def lcs_size(a, b):
    if a == b:
        return len(a)
    row = [0] * (len(b) + 1)
    for x in a:
        left = 0
        for j, y in enumerate(b, 1):
            prev = row[j]
            row[j] = left + 1 if x == y else max(row[j], row[j-1])
            left = prev
    return row[-1]


def align(a, b):
    """Exact unit edit distance with deterministic traceback: diagonal, delete, insert.
    Return one op per reference character, insertion count, projected hyp boundaries.
    """
    n, m = len(a), len(b)
    if a == b:
        return "=" * n, 0, list(range(n+1))
    if not b:
        return "D" * n, 0, [0] * (n+1)
    if not a:
        return "", m, [0]
    trace = []
    prev = list(range(m+1))
    for i, x in enumerate(a, 1):
        row = [i] + [0] * m
        op = bytearray(m+1)
        op[0] = 1
        for j, y in enumerate(b, 1):
            v = prev[j-1] + (x != y)
            if prev[j] + 1 < v:
                v = prev[j] + 1
                op[j] = 1
            if row[j-1] + 1 < v:
                v = row[j-1] + 1
                op[j] = 2
            row[j] = v
        trace.append(op)
        prev = row
    i, j = n, m
    path = []
    ins = 0
    boundary = [0] * (n+1)
    while i:
        code = trace[i-1][j]
        if code == 2:
            j -= 1
            ins += 1
            continue
        boundary[i] = j
        if code == 1:
            path.append("D")
        else:
            path.append("=" if a[i-1] == b[j-1] else "S")
            j -= 1
        i -= 1
    boundary[0] = j
    return "".join(reversed(path)), ins + j, boundary


def segments(raw, pattern):
    p = 0
    spans = []
    for part in pattern.split(clear(raw)):
        end = p + len(norm(part))
        if end > p:
            spans.append((p, end))
        p = end
    return [(i, j) for i, j in spans if j-i >= 4] if len(spans) >= 2 else []


def project(pattern, a, b, boundary):
    # Match once, in order, in a narrow neighborhood of the projected marker.
    left = [m.span() for m in pattern.finditer(a)]
    right = [m.span() for m in pattern.finditer(b)]
    j = matched = 0
    for start, end in left:
        lo, hi = boundary[start]-2, boundary[end]+2
        while j < len(right) and right[j][1] <= lo:
            j += 1
        if j < len(right) and right[j][0] < hi:
            matched += 1
            j += 1
    return len(left), len(left)-matched, len(right)-matched


def score(row):
    raw, hyp = row["ref"], row["hyp"]
    a, b = norm(raw), norm(hyp)
    ops, ins, boundary = align(a, b)
    sub, delete = ops.count("S"), ops.count("D")
    refnum, reffact = numbers(raw)
    hypnum, hypfact = numbers(hyp)
    echo = {m.group() for m in ECHO.finditer(b) if m.group() not in a}
    v = dict(n=1, chars=len(a), hyp_chars=len(b), errors=sub+delete+ins, sub=sub, delete=delete,
             insert=ins, ref_nonempty=int(bool(a)), blank=int(not b and bool(a)),
             ref_empty=int(not a), speech_on_empty=int(not a and bool(b)),
             long8=int(len(a)>=8), half=int(len(a)>=8 and 2*len(b)<=len(a)),
             long6=int(len(a)>=6), drop6=int("DDDDDD" in ops),
             echo=int(bool(echo)), uncertain=int(bool(MARK.search(unicodedata.normalize("NFKC",hyp)))),
             failed=int(row["status"]!="ok"), timeout=int(row["status"]=="timeout"))
    for key, split in (("sentence", SPLIT), ("clause", CLAUSE)):
        spans = segments(raw, split)
        v[key+"_n"] = len(spans)
        v[key+"_miss"] = sum(5*ops[i:j].count("D") >= 4*(j-i) for i,j in spans)
    for key, pattern in (("neg",NEG),("correction",CORR),("approx",APPROX)):
        v[key+"_n"], v[key+"_miss"], v[key+"_extra"] = project(pattern, a,b,boundary)
    for key, left, right in (("number",refnum,hypnum),("fact",reffact,hypfact)):
        matched = lcs_size(left, right)
        v[key+"_n"], v[key+"_miss"], v[key+"_extra"] = len(left), len(left)-matched, len(right)-matched
    return v


RATES = {
    "cer": ("errors","chars"), "del": ("delete","chars"), "ins": ("insert","chars"),
    "sub": ("sub","chars"), "blank": ("blank","ref_nonempty"), "drop6": ("drop6","long6"),
    "half": ("half","long8"), "speech_on_empty": ("speech_on_empty","ref_empty"),
    **{k: (k,"n") for k in ("echo","uncertain","failed","timeout")},
    **{k: (k+"_miss",k+"_n") for k in ("sentence","clause","neg","correction","approx","number","fact")},
    **{k+"_extra": (k+"_extra","n") for k in ("neg","correction","approx","number","fact")},
}


def ratio(x,y):
    return round(x/y, 8) if y else None


def percentile(sorted_array,q):
    if not sorted_array:
        return None
    pos = q*(len(sorted_array)-1)
    i = int(pos)
    return round(sorted_array[i] + (pos-i)*(sorted_array[min(i+1, len(sorted_array)-1)] - sorted_array[i]), 8)


def tails(values):
    a = sorted(values)
    return {k:percentile(a,q) for k,q in (("p50",.5),("p90",.9),("p95",.95),("p99",.99),("max",1))}


def alias(k):
    return hashlib.sha256(k.encode()).hexdigest()[:16]


def latency(keys,rows,detail=False):
    result = {}
    for mode in ("single","batch"):
        ks = [k for k in keys if rows[k]["mode"]==mode]
        if not ks:
            continue
        valid = [k for k in ks if rows[k]["elapsed"] is not None]
        elapsed = [rows[k]["elapsed"] for k in valid]
        ok = [k for k in valid if rows[k]["status"]=="ok"]
        obj = dict(n=len(ks), measured=len(valid), ok_measured=len(ok), seconds=tails(elapsed),
                   rtf=tails([rows[k]["elapsed"]/rows[k]["sec"] for k in valid]),
                   ok_seconds=tails([rows[k]["elapsed"] for k in ok]),
                   ge_seconds={str(t):sum(x>=t for x in elapsed) for t in (5,10,30,60)})
        if detail:
            obj["slowest"] = [dict(alias=alias(k), sec=rows[k]["sec"], elapsed=rows[k]["elapsed"],
                                   status=rows[k]["status"]) for k in sorted(valid,key=lambda k:-rows[k]["elapsed"])[:12]]
        result[mode] = obj
    return result


def aggregate(keys,rows,metrics,detail=False):
    totals = {f:sum(metrics[k][f] for k in keys) for f in metrics[keys[0]]}
    return dict(counts=totals, rates={name:ratio(totals[num],totals[den]) for name,(num,den) in RATES.items()},
                status=dict(collections.Counter(rows[k]["status"] for k in keys)), latency=latency(keys,rows,detail))


def interval(samples, reps, support):
    if support < 2 or len(samples) < max(2, .8*reps):
        return None
    a = sorted(samples)
    return [percentile(a,.025),percentile(a,.975)]


def paired(keys,new,old,rows,metrics,boot,seed):
    out = {}
    denoms, changes = {}, {}
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for i,k in enumerate(keys):
        groups[rows[new][k]["group"]].append(i)
    dist = collections.defaultdict(list)
    for name,(num,den) in RATES.items():
        denom = denoms.setdefault(den, [metrics[new][k][den] for k in keys])
        delta = [metrics[new][k][num]-metrics[old][k][num] for k in keys]
        active = sum(x>0 for x in denom)
        out[name] = dict(delta=ratio(sum(delta),sum(denom)), denominator=sum(denom), eligible_rows=active,
                         lower_rows=sum(x<0 for x in delta), higher_rows=sum(x>0 for x in delta))
        if active >= 2:
            if all(v == 0 for v in delta):
                dist[name] = [0.0]*boot
            else:
                changes[name] = (delta.__getitem__,den)
    if changes:
        used = {d:denoms[d].__getitem__ for _,d in changes.values()}
        for _ in range(boot):
            sel = []
            for group in groups.values():
                sel.extend(rng.choices(group,k=len(group)))
            totals = {d:sum(map(get,sel)) for d,get in used.items()}
            for name,(get,d) in changes.items():
                if totals[d]:
                    dist[name].append(sum(map(get,sel))/totals[d])
    for name, rec in out.items():
        rec.update(ci95=interval(dist[name],boot,rec["eligible_rows"]), valid_draws=len(dist[name]))
    return out


def paired_latency(keys,new,old,rows,boot,seed):
    common = [k for k in keys if all(rows[m][k]["mode"]=="single" and rows[m][k]["elapsed"] is not None
                                      for m in (new,old))]
    x, y = [[rows[m][k]["elapsed"] for k in common] for m in (new,old)]
    diffs = [a-b for a,b in zip(x,y)]
    result = dict(single_pairs=len(common), delta_seconds=tails(diffs),
                  slower=sum(v>0 for v in diffs), faster=sum(v<0 for v in diffs))
    if not common:
        return result
    groups = collections.defaultdict(list)
    for i,k in enumerate(common):
        groups[rows[new][k]["group"]].append(i)
    rng = random.Random(seed)
    dist = []
    for _ in range(boot):
        sel = []
        for group in groups.values():
            sel.extend(rng.choices(group,k=len(group)))
        dist.append(percentile(sorted(map(x.__getitem__,sel)),.95) - percentile(sorted(map(y.__getitem__,sel)),.95))
    result.update(p95_delta=round(percentile(sorted(x),.95)-percentile(sorted(y),.95),8),
                  p95_delta_ci95=interval(dist,boot,len(common)))
    return result


def read_file(path):
    rows = {}
    with open(path,encoding="utf-8-sig") as stream:
        for i,line in enumerate(stream,1):
            try:
                r = json.loads(line)
                if not all(isinstance(r[key], str) for key in ("id","group","ref","hyp")):
                    raise ValueError()
                if not r["id"] or r["id"] in rows or not r["group"]:
                    raise ValueError()
                if type(r["seen"]) is not bool or r["mode"] not in ("single","batch") or r["status"] not in STATUSES:
                    raise ValueError()
                for name in ("sec", "elapsed"):
                    v = r[name]
                    if v is None and name == "elapsed":
                        continue
                    if type(v) not in (float,int) or not math.isfinite(v) or v<0 or (name=="sec" and v==0):
                        raise ValueError()
                rows[r["id"]] = {k:r[k] for k in ("id","group","sec","ref","hyp","elapsed","status","seen","mode")}
            except (TypeError,KeyError,ValueError,OverflowError):
                raise ValueError(f"Invalid record or duplicate id on line {i}") from None
    if not rows:
        raise ValueError("Empty input")
    return rows


def check_pairs(rows):
    keys = sorted(rows["base"])
    for model,table in rows.items():
        if rows["base"].keys() != table.keys():
            raise ValueError(f"Non-identical ID sets ({model})")
        for k in keys:
            a,b = rows["base"][k],table[k]
            if any(a[f]!=b[f] for f in ("group","ref","seen")) or abs(a["sec"]-b["sec"])>0.001:
                raise ValueError(f"Unpaired reference metadata ({model}, alias {alias(k)})")
    if len({alias(k) for k in keys}) != len(keys):
        raise ValueError("Alias collision")
    return keys


def make_sets(keys, rows):
    subsets = collections.defaultdict(list)
    for k in keys:
        r = rows[k]
        d = r["sec"]
        subsets["source/"+r["group"]].append(k)
        subsets["seen/"+str(r["seen"]).lower()].append(k)
        subsets["seconds/"+("0-3" if d<3 else "3-8" if d<8 else "8-15" if d<15 else "15-30" if d<30 else "30+")].append(k)
    return dict(subsets)


def cases(keys,sets,rows,metrics,comparisons,seed):
    # Keep original IDs, references and text only in the private artifact.
    index = {}
    def add(name,ids):
        if ids:
            index[name] = [alias(k) for k in ids]
    rng = random.Random(seed)
    for name,ks in sets.items():
        if name.startswith("source/"):
            add("random/"+name,rng.sample(ks,min(len(ks),4)))
    for model,table in rows.items():
        add(model+"/non_ok",[k for k in keys if table[k]["status"]!="ok"])
        add(model+"/uncertain",[k for k in keys if metrics[model][k]["uncertain"]][:10])
        for mode in ("single","batch"):
            valid = [k for k in keys if table[k]["mode"]==mode and table[k]["elapsed"] is not None]
            slow = sorted(valid,key=lambda k:-table[k]["elapsed"])
            add(model+"/"+mode+"/slowest",slow[:12])
            add(model+"/"+mode+"/ge10",[k for k in slow if table[k]["elapsed"]>=10])
    for new,old in comparisons:
        prefix = new+"_minus_"+old+"/"
        for name in ("cer","del","ins","drop6","half","blank","sentence","clause","neg","correction","approx",
                     "number","fact","echo","neg_extra","number_extra"):
            field = RATES[name][0]
            delta = {k:metrics[new][k][field]-metrics[old][k][field] for k in keys}
            for tag,sgn in (("lower",-1),("higher",1)):
                ordered = sorted((k for k in keys if sgn*delta[k]>0), key=lambda k:(-sgn*delta[k],k))
                add(prefix+name+"/"+tag,ordered[:6])
                if name in ("del","cer"):
                    for part,ks in sets.items():
                        if part.startswith(("source/","seen/")):
                            pool = set(ks)
                            add(prefix+name+"/"+tag+"/"+part,[k for k in ordered if k in pool][:3])
    selected = {h for ids in index.values() for h in ids}
    lookup = {}
    for k in keys:
        h = alias(k)
        if h not in selected:
            continue
        item = {f:rows["base"][k][f] for f in ("id","group","sec","ref","seen")}
        item["outputs"] = {m:{f:table[k][f] for f in ("hyp","status","elapsed","mode")} for m,table in rows.items()}
        item["metrics"] = {m:{f:v for f,v in table[k].items() if v} for m,table in metrics.items()}
        lookup[h] = item
    return dict(index=index, cases=lookup)


def analyze(rows,boot=1000,seed=1214):
    keys = check_pairs(rows)
    subsets = make_sets(keys,rows["base"])
    metrics = {m:{k:score(t[k]) for k in keys} for m,t in rows.items()}
    contrasts = [("v51","base")]
    if "new" in rows:
        contrasts += [("new","base"),("new","v51")]
    result = dict(version="R02_metrics_v1", n=len(keys), audio_seconds=round(sum(rows["base"][k]["sec"] for k in keys),6),
                  bootstrap=dict(replicates=boot, seed=seed, method="paired_within_source_percentile"),
                  models={}, paired={})
    for m,t in rows.items():
        result["models"][m] = {"overall":aggregate(keys,t,metrics[m],True),
                               "subsets":{s:aggregate(ks,t,metrics[m]) for s,ks in subsets.items()}}
    for new,old in contrasts:
        result["paired"][new+"_minus_"+old] = {
            "rates":paired(keys,new,old,rows,metrics,boot,seed),
            "latency":paired_latency(keys,new,old,rows,boot,seed)}
    return result,cases(keys,subsets,rows,metrics,contrasts,seed)


def write_json(path,obj):
    # The caller's directory may contain other runs. Atomic per-file private writes.
    fd,tempname = tempfile.mkstemp(dir=path.parent,prefix="."+path.name+".")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(",",":"),sort_keys=True)
            f.write("\n")
        os.replace(tempname,path)
    finally:
        if os.path.exists(tempname):
            os.unlink(tempname)


def selftest():
    def row(k,ref,hyp,**kw):
        x = dict(id=k,ref=ref,hyp=hyp,group="generated",sec=4.1,elapsed=.8,status="ok",mode="single",seen=False)
        x.update(kw)
        return x
    old = row("a","三点……不对，四点左右。","四点。")
    new = row("a",old["ref"],"3点，不对，4点左右。[不确定]")
    a,b = score(old),score(new)
    assert [a[k+"_miss"] for k in ("neg","correction","number","fact","approx")]==[1,1,1,1,1]
    assert [b[k+"_miss"] for k in ("neg","correction","number","fact","approx")]==[0]*5
    assert b["uncertain"] == 1 and b["insert"] == 0
    c = score(row("b","先去市场。路上不要买菜。回来吃饭。","先去市场。回来吃饭。"))
    assert c["drop6"] and c["sentence_miss"]==1 and c["neg_miss"]==1
    assert score(row("c","快去","快去快去快去"))["echo"]
    assert score(row("d","在家","[听不清]"))["blank"]
    assert score(row("e","","您好"))["speech_on_empty"]
    assert numbers("二十三个人，二百零一年，三万四千公斤。") == numbers("23人，201年，34000千克。")
    fail = row("b","买一个苹果","",status="timeout",elapsed=20)
    good = row("b",fail["ref"],fail["ref"],mode="batch",elapsed=None)
    rows = {"base":{"a":old,"b":fail},"v51":{"b":fail,"a":old},"new":{"a":new,"b":good}}
    summary,private = analyze(rows,25,9)
    assert summary["paired"]["new_minus_v51"]["latency"]["single_pairs"]==1
    assert summary["paired"]["new_minus_v51"]["rates"]["del"]["ci95"][1] < 0
    assert summary["models"]["v51"]["overall"]["status"]["timeout"]==1
    assert "买一个苹果" not in json.dumps(summary,ensure_ascii=False)
    assert private["cases"][alias("b")]["ref"]==fail["ref"]
    assert analyze(rows,25,9)==(summary,private)
    for mismatched in ({"a":new},{"a":new,"b":dict(good,ref="不同")},{"a":new,"b":dict(good,seen=True)}):
        try:
            check_pairs(dict(rows,new=mismatched))
        except ValueError:
            continue
        raise AssertionError("pair mismatch went undetected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base","v51","new","out"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--boot",type=int,default=1000)
    parser.add_argument("--seed",type=int,default=1214)
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        selftest()
        return
    if not (args.base and args.v51 and args.out) or args.boot < 0:
        parser.error("--base, --v51 and --out are required; --boot must be nonnegative")
    rows = {m:read_file(path) for m,path in (("base",args.base),("v51",args.v51),("new",args.new)) if path}
    summary,private = analyze(rows,args.boot,args.seed)
    summary["inputs_sha256"] = {m:hashlib.sha256(getattr(args,m).read_bytes()).hexdigest() for m in rows}
    summary["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.out.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(args.out/"examples.json",private)
    write_json(args.out/"summary.json",summary)


if __name__ == "__main__":
    main()
