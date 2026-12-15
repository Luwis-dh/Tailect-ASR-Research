"""TE01. CPU feasibility of local counterfactual tests, F0 vs E2, dev1 only.

No acoustic scoring in this program. All eligibility decisions precede the
sensitivity calculation using cached manuscripts. No item-level exports.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

DEV = "2f92c7c0dfa65c404f619d6f1e781f9ba67e76aef0918958cc240b8d9ab4bdeb"
FILES = {
    "f0": ("runs/R03_c_dev1_R03_F0_1280/pred.jsonl",
           "542757800f22438ced0705a4642dbcecf459b81ba592189950878831fe6355b0"),
    "e2": ("runs/R03_E2_dev_1280/new.jsonl",
           "c6654d7b8f2939f39d558741e4463da5098b36bc88b95b946b18e05cf8de6b56"),
}
SOURCES = {"magic", "scene", "audio/110_audio", "luyin", "douyin", "ttrjs", "yubao_sentence"}
MARK = re.compile(r"\[\s*(?:听不清|不确定)\s*\]")
FLAGS = {
    "neg_surface": re.compile("没有|没|不|勿|未|无|别|莫"),
    "repair_surface": re.compile("不对|说错|说反|改口|口误|更正|改成|改为|我是说|重新说|错了"),
    "number_surface": re.compile("[0-9零二三四五六七八九十百千万亿〇两幺]|一[点个元时年月号斤]"),
    "approx_surface": re.compile("左右|大概|差不多|大约|上下|将近|约莫|大致"),
}
MIN_DISTINCT = {"extension": 8, "rewrite": 12}
MIN_TRIPLES = 24


class Check(Exception):
    pass


def require(ok, code):
    if not ok:
        raise Check(code)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def order(key):
    return sha(("TE01|" + key).encode())


def norm(s):
    u = MARK.sub("", unicodedata.normalize("NFKC", s).casefold())
    return "".join(c for c in u if c.isalnum())


def distance(x, y):
    if x == y:
        return 0
    if len(x) < len(y):
        x, y = y, x
    prev = list(range(len(y)+1))
    for i, a in enumerate(x, 1):
        now = [i]
        for j, b in enumerate(y, 1):
            now.append(min(prev[j]+1, now[-1]+1, prev[j-1]+(a!=b)))
        prev = now
    return prev[-1]


def load():
    contents = {}
    for tag, (name, sign) in FILES.items():
        path = Path(name)
        require(path.resolve(strict=True) == path.absolute() and path.is_file(), "input_location")
        data = path.read_bytes()
        require(sha(data) == sign, "fingerprint_" + tag)
        contents[tag] = data
    runs = {}
    for tag, data in contents.items():
        rows = {}
        for line in data.decode("utf-8-sig").splitlines():
            r = json.loads(line)
            k = r["id"]
            require(re.fullmatch(r"validation-[1-9]\d*",k) and k not in rows, "key")
            require(r["mode"] == "batch" and r["group"] in SOURCES, "scope")
            require(all(type(r[f]) is str for f in ("ref","hyp","a","status")), "fields")
            require(type(r["sec"]) in (int,float) and math.isfinite(r["sec"]) and r["sec"]>0, "duration")
            rows[k] = r
        keys = sorted(rows, key=lambda k:int(k.split("-")[-1]))
        require(len(keys) == 487 and sha(json.dumps(keys).encode()) == DEV, "dev1")
        runs[tag] = rows
    return prepare(runs["f0"], runs["e2"])


def direct(r, text):
    pieces = r.get("pieces")
    if not isinstance(pieces, list) or len(pieces) != 1:
        return False
    p = pieces[0]
    return bool(p.get("status") == "ok" and not p.get("empty")
                and not p.get("used_parts") and p.get("whole_hyp") is None
                and isinstance(p.get("raw"),str) and norm(p["raw"]) == text)


@dataclass(frozen=True, slots=True)
class Pair:
    key: str
    audio: str
    group: str
    sec: float
    f: str
    e: str
    ok: bool
    direct: bool
    marked: bool


def prepare(f0, e2):
    require(f0.keys() == e2.keys(), "pair_index")
    pairs, manuscripts = [], {}
    for k in sorted(f0, key=order):
        l, r = f0[k], e2[k]
        require(all(l[x]==r[x] for x in ("a","ref","group")) and abs(l["sec"]-r["sec"]) <= .001, "pair_metadata")
        f, e = norm(l["hyp"]), norm(r["hyp"])
        marked = any(MARK.search(unicodedata.normalize("NFKC",z["hyp"])) for z in (l,r))
        pairs.append(Pair(k, l["a"], l["group"], l["sec"], f, e,
                          l["status"] == r["status"] == "ok",
                          direct(l,f) and direct(r,e), marked))
        manuscripts[k] = l["ref"]
    return pairs, manuscripts


def prefix(x, y):
    for j,(a,b) in enumerate(zip(x,y)):
        if a != b:
            return j
    return min(len(x),len(y))


def anchored_near(x,y):
    """One edit in the head. Exploratory bound, never qualifies a pair."""
    a,b = sorted((x,y), key=len)
    return (len(a)>=5 and len(b)-len(a)>=4
            and any(distance(a,b[:i])<=1 for i in range(len(a)-1,len(a)+2)
                    if len(b)-i >= 4))


def classify(x):
    k = prefix(x.f,x.e)
    a,b = x.f[k:],x.e[k:]
    n,m = max(len(a),len(b)), min(len(a),len(b))
    suffix = prefix(a[::-1],b[::-1])
    d = distance(a,b)
    common = x.f[:k]
    shape = "same"
    if n:
        if not m:
            shape = "extension" if n>=4 else "short_extension"
        elif sorted(a)==sorted(b):
            shape = "order"
        elif suffix>=2:
            shape = "interior"
        elif n>=4 and m>=3 and 2*d>=n and d>=3:
            shape = "rewrite"
        else:
            shape = "small_or_mixed"
    repeated = any((len(t)>=3 and t in common) or re.search(r"(.{2,})\1",t)
                   for t in (a,b))
    reasons = []
    if not x.ok or not (x.f and x.e):
        reasons.append("empty_or_failed")
    if shape not in MIN_DISTINCT:
        reasons.append("not_primary_shape")
    if k<5:
        reasons.append("short_prefix")
    if n>18 or 20*n>9*(k+n):
        reasons.append("wide_tail")
    if repeated:
        reasons.append("repeat_risk")
    if not x.direct:
        reasons.append("non_direct")
    if not 2 <= x.sec <= 30:
        reasons.append("duration")
    return dict(shape=shape, prefix=k, f=a, e=b, length=n, d=d, suffix=suffix,
                near=(shape!="extension" and anchored_near(x.f,x.e)),
                repeated=repeated, reasons=reasons)


def grams(s):
    return set(zip(s,s[1:]))


def supplies(target, peers, detail):
    """Two distinct same-source counterfactual donors. No labels or audio."""
    size = detail["length"]
    banned = grams(detail["f"]) | grams(detail["e"])
    options = []
    for d in peers:
        if d.group!=target.group or d.audio==target.audio or not d.ok or not d.direct:
            continue
        if not .85*target.sec <= d.sec <= 1.15*target.sec:
            continue
        if {d.f,d.e}.intersection((target.f,target.e)):
            continue
        whole = d.f if int(order(d.key)[0],16)%2 == 0 else d.e
        tail = whole[-size:]
        if len(tail)<size or grams(tail)&banned:
            continue
        options.append((abs(target.sec-d.sec), order(d.key), d.key, d.audio, tail))
    return sorted(options)


def choose(pairs):
    detail = {x.key:classify(x) for x in pairs}
    targets = [x for x in pairs if not detail[x.key]["reasons"]]
    others = [x for x in pairs if detail[x.key]["reasons"]]
    pool = {x.key:supplies(x,others,detail[x.key]) for x in targets}
    # No recorded utterance appears twice across audit targets and assigned controls.
    assignments, used, content = {}, set(), set()
    for x in sorted(targets, key=lambda x:(len(pool[x.key]),order(x.key))):
        q = detail[x.key]
        q["donor_options"] = len({entry[3] for entry in pool[x.key]})
        key = tuple(sorted([x.f,x.e]))
        if key in content or x.audio in used:
            q["reasons"].append("duplicate")
            continue
        taken, snippets = {}, set()
        for _,_,id_,audio,tail in pool[x.key]:
            if audio in used or audio in taken or tail in snippets:
                continue
            taken[audio] = id_
            snippets.add(tail)
            if len(taken)==2:
                break
        if len(taken)<2:
            q["reasons"].append("insufficient_controls")
            continue
        assignments[x.key] = list(taken.values())
        content.add(key)
        used.update(taken)
        used.add(x.audio)
    triples = plan_synthetic([x for x in others if x.audio not in used])
    return detail, assignments, triples


def plan_synthetic(rows):
    """Conservative triples for the later sound-on, sound-off and wrong-tail audit."""
    usable = [x for x in rows if x.ok and x.direct and min(len(x.f),len(x.e))>=4]
    blocked, text, triples = set(), set(), []
    def free(r):
        return r.audio not in blocked and not text.intersection((r.f,r.e))
    def distinct(a,b):
        return a.audio!=b.audio and not {a.f,a.e}.intersection((b.f,b.e))
    for p in sorted(usable,key=lambda r:(-r.sec,order(r.key))):
        if not free(p) or not 3<=p.sec<=12 or min(len(p.f),len(p.e))<6:
            continue
        pool = sorted([m for m in usable if m.group==p.group and free(m) and distinct(m,p)
                       and 1.5<=m.sec<=.8*p.sec],
                      key=lambda r:(-r.sec,order(r.key)))
        picked = None
        for i,m in enumerate(pool):
            for n in pool[i+1:]:
                if n.sec<.85*m.sec:
                    break
                if distinct(m,n):
                    picked = (p,m,n)
                    break
            if picked:
                break
        if picked:
            if int(order(p.key)[1],16)%2:
                picked = p,picked[2],picked[1]
            triples.append([z.key for z in picked])
            for z in picked:
                blocked.add(z.audio)
                text.update((z.f,z.e))
    return triples


def judge(rows, detail, assignments, triples):
    table = {x.key:x for x in rows}
    scopes = {}
    for shape, threshold in MIN_DISTINCT.items():
        chosen = [table[k] for k in assignments if detail[k]["shape"] == shape]
        sources = Counter(x.group for x in chosen)
        clauses = dict(min_pairs=len(chosen)>=threshold,
                       two_sources=sum(n>=2 for n in sources.values())>=2,
                       independent_controls=len(triples)>=MIN_TRIPLES)
        scopes[shape] = dict(n=len(chosen), minimum=threshold, by_source=dict(sources),
                             gates=clauses, recommend_acoustic_pilot=all(clauses.values()))
    return scopes


def describe(rows, detail, assigned):
    shapes, attempted, ready, lost, clues = (Counter() for _ in range(5))
    for x in rows:
        q = detail[x.key]
        kind = q["shape"]
        shapes[kind]+=1
        if q["near"]:
            clues["one_edit_head_extension"]+=1
        if kind not in MIN_DISTINCT:
            continue
        attempted[kind]+=1
        lost.update(q["reasons"])
        clues["one_or_both_marked"]+=int(x.marked)
        if q["length"]>=6:
            clues["max_tail_ge6"]+=1
        if kind=="extension":
            clues["f0_long" if q["f"] else "e2_long"]+=1
        if x.key in assigned:
            ready[kind]+=1
            if kind=="extension":
                clues["ready_f0_long" if q["f"] else "ready_e2_long"]+=1
            for flag,rx in FLAGS.items():
                if rx.search(q["f"]) or rx.search(q["e"]):
                    clues[flag]+=1
    return dict(n=len(rows), shape=dict(shapes), primary_before_gates=dict(attempted),
                primary_ready=dict(ready), exclusions_overlapping=dict(lost), counts=dict(clues))


def sensitivity(rows, detail, assigned, manuscripts):
    """Reference text is used only here, once all selections are final."""
    costs, strata = {}, defaultdict(list)
    for x in rows:
        r = norm(manuscripts[x.key])
        f,e = distance(r,x.f),distance(r,x.e)
        q = detail[x.key]
        require(abs(e-f)<=q["d"], "distance_invariant")
        costs[x.key] = (f, e, len(r), q["d"])
        def add(group):
            strata[group].append(x.key)
        add("all")
        if q["shape"]!="same":
            add("any_difference")
        if q["near"]:
            add("fuzzy_head_only")
        if q["shape"] in MIN_DISTINCT:
            add("shape_union")
            add("shape_"+q["shape"])
        if x.key in assigned:
            add("ready_union")
            add("ready_"+q["shape"])
        if q["shape"]=="extension" or q["near"]:
            add("extension_or_fuzzy")
    f,e,chars,d = map(sum,zip(*costs.values()))
    gap = e-f
    def bounds(keys):
        cur = sum(costs[k][1]-costs[k][0] for k in keys)
        span = sum(costs[k][3] for k in keys)
        low,high = gap-cur-span, gap-cur+span
        return dict(n=len(keys), current_contribution=cur, pair_distance=span,
                    possible_gap_after_reaudit=[low,high],
                    could_reverse=(low<0 if gap>0 else high>0 if gap<0 else None),
                    interval_contains_zero=low<=0<=high)
    names = ("all","any_difference","shape_union","shape_extension","shape_rewrite",
             "fuzzy_head_only","extension_or_fuzzy","ready_union","ready_extension","ready_rewrite")
    return dict(f0=f, e2=e, ref_chars=chars, e2_minus_f0=gap,
                by_subset={s:bounds(strata[s]) for s in names})


def analyze(rows, manuscripts, real=False):
    details, assigned, triples = choose(rows)
    decisions = judge(rows, details, assigned, triples)
    table = {x.key:x for x in rows}
    inventory = dict(count=len(triples), minimum=MIN_TRIPLES,
                     sources=dict(Counter(table[t[0]].group for t in triples)))
    # Whole-plan signature only. No IDs, candidate words, individual fingerprints or scores exported.
    signature = sha(json.dumps([assigned,triples],sort_keys=True,separators=(",",":")).encode())
    report = dict(schema=1, experiment="TE01", phase="cpu_inventory_only",
                  scope="dev1" if real else "synthetic", plan_sha256=signature,
                  acoustic_evidence_obtained=False, gates=decisions,
                  natural=describe(rows,details,assigned), controls=inventory,
                  sources={g:describe([x for x in rows if x.group==g],details,assigned)
                           for g in sorted({x.group for x in rows})})
    bounds = sensitivity(rows,details,assigned,manuscripts)
    if real:
        require((bounds["f0"],bounds["e2"],bounds["ref_chars"])==(1688,1775,6638), "cached_metrics")
        report.update(inputs={k:v[1] for k,v in FILES.items()}, dev_sha256=DEV,
                      script=sha(Path(__file__).read_bytes()))
    report["reaudit_edit_bound"] = bounds
    return report


def self_test():
    from dataclasses import replace
    def pair(k,f,e,sec=6,group="scene"):
        return Pair("anon-"+str(k),"private-path-"+str(k),group,sec,f,e,True,True,False)
    p,t,u = "快把苹果拿给大家","今天有点冷","那边会下雨"
    ext = pair(1,p+t,p)
    require(classify(ext)["shape"]=="extension" and not classify(ext)["reasons"], "extension")
    edit = pair(2,p+t,p+u)
    require(classify(edit)["shape"]=="rewrite", "rewrite")
    require(classify(pair(1,p,p))["shape"]=="same", "same")
    require(classify(pair(1,p+t,p+t[::-1]))["shape"]=="order", "order")
    require(classify(pair(1,p+t+u,p+u))["shape"]=="interior", "middle")
    require(classify(pair(1,p+t,p[:-1]+"家"))["shape"]=="extension", "exact")
    require(classify(pair(1,p+t,p[:-1]+"好"))["near"], "fuzzy")
    require(classify(pair(1,p+p[-4:],p))["repeated"], "repetition")
    require("non_direct" in classify(replace(ext,direct=False))["reasons"], "replaced")
    require(norm("[不确定]Ａ，点！[听不清]")=="a点", "norm")
    require(distance("约四点","约五点")==1, "lev")
    r = dict(group="scene",sec=6.0,a="private-path",ref=p,status="ok",hyp=p,
             pieces=[dict(status="ok",raw=p)])
    packed, refs = prepare({"k":r},{"k":r})
    require(packed[0].direct and refs["k"]==p, "fields")
    try:
        prepare({"k":r},{"k":dict(r,sec=5)})
    except Check as e:
        require(str(e)=="pair_metadata","metadata")
    else:
        raise Check("unpaired")
    single = analyze([ext],{ext.key:p})
    require(single["reaudit_edit_bound"]["by_subset"]["shape_extension"][
            "possible_gap_after_reaudit"]==[-len(t),len(t)], "bound")
    require(not single["gates"]["extension"]["recommend_acoustic_pilot"],"sparse")
    def symbols(k, n):
        return "".join(chr(0x4e00+20*k+j) for j in range(n))
    rows = []
    for i in range(20):
        g = "magic" if i%2 else "scene"
        w = symbols(i,18)
        rows.append(pair(i,w[:13],w[:8] if i<8 else w[:8]+w[13:],6,g))
    for i in range(20,60):
        w=symbols(i,10)
        rows.append(pair(i,w,w,6,"magic" if i%2 else "scene"))
    for i in range(60,132):
        w=symbols(i,10)
        rows.append(pair(i,w,w,4 if i%3==0 else 2,"magic"))
    baseline = analyze(rows,{r.key:r.f for r in rows})
    alternative = analyze(rows[::-1],{r.key:r.e for r in rows})
    require(all(z["recommend_acoustic_pilot"] for z in baseline["gates"].values()),"sufficient")
    require(baseline["controls"]["count"]==24,"triples")
    require(baseline["plan_sha256"]==alternative["plan_sha256"],"blind_selection")
    require(baseline["gates"]==alternative["gates"],"blind_gates")
    a=baseline["reaudit_edit_bound"]
    require(a["e2_minus_f0"]==-alternative["reaudit_edit_bound"]["e2_minus_f0"]>0,"reverse")
    plan, assigned, triples = choose(rows)
    used=[i for k,v in assigned.items() for i in [k]+v]+[i for t in triples for i in t]
    require(len(set(used))==len(used),"reuse")
    require(not judge(rows,plan,assigned,triples[:23])["extension"]["recommend_acoustic_pilot"],"short")
    encoded=json.dumps(baseline,ensure_ascii=False,allow_nan=False)
    require(all(v not in encoded for v in ("anon-", "private-path", symbols(1,4))),"privacy")
    print("[TE01] synthetic tests passed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--out",type=Path,default=Path("runs/R03_TE01"))
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    require(Path.cwd()==Path("/root/autodl-tmp/tt_asr_R01").resolve(strict=True),"workdir")
    require(args.out.parent==Path("runs") and re.fullmatch(r"R03_TE01(?:_[0-9]+)?",args.out.name),"out_scope")
    require(args.out.parent.resolve(strict=True)==args.out.parent.absolute(), "out_parent")
    require(not args.out.exists() and not args.out.is_symlink(),"output_exists")
    result=analyze(*load(),real=True)
    payload=json.dumps(result,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n"
    args.out.mkdir(mode=0o700)
    with (args.out/"summary.json").open("x",encoding="utf-8") as f:
        f.write(payload)
    print("[TE01] counts and eligibility",
          {k:(v["n"],v["recommend_acoustic_pilot"]) for k,v in result["gates"].items()},
          "triples",result["controls"]["count"])


if __name__=="__main__":
    try:
        main()
    except Check as exc:
        print("[TE01] blocked",str(exc),file=sys.stderr)
        sys.exit(2)
    except Exception as exc:
        print("[TE01] blocked",type(exc).__name__,file=sys.stderr)
        sys.exit(2)
