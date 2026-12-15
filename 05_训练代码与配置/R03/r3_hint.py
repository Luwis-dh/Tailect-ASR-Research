"""HINT01: fixed, additive, position-only advice from cached greedy decoding. CPU only.
Advice is independent of source, row identity, manuscript, other systems and evaluation statistics.
"""
import argparse
from collections import Counter,defaultdict
import hashlib,json,math,os,re,sys,time,unicodedata
from pathlib import Path as P

try:
    import R02_metrics as m
except ModuleNotFoundError as e:
    if e.name!="R02_metrics":raise
    sys.path.insert(0,str(P(__file__).resolve().parents[2]/"03_子Agent研究成果"))
    import R02_metrics as m

DEV="2f92c7c0dfa65c404f619d6f1e781f9ba67e76aef0918958cc240b8d9ab4bdeb"
METRICS="2c10c0fc6669aeb26a4d2e1280464436da67dd586f0023fe4d798a303d7b558c"
VOCAB="ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
FILES={
 "f0":("R03_c_dev1_R03_F0_1280/pred.jsonl","542757800f22438ced0705a4642dbcecf459b81ba592189950878831fe6355b0"),
 "e0":("R03_E0_dev_best/new.jsonl","e98298ec4a680721b56e64d21877753ef0aec82dd4eba770ec6f8755cc1ef0d0"),
 "e1":("R03_E1_dev_best/new.jsonl","ddaf34e554492689c79c0bf08cab044c64c2a9fd11779a6487da3d59defe6746"),
 "r02":("R02_lastdev/release.jsonl","cc4f50f953aa06a2266babf7ba47591b22d2d6a3d6ff93c433621e62ef059b21")}
SOURCES={"magic","luyin","scene","ttrjs","douyin","audio/110_audio","110_audio","yubao_sentence","yubao_vocabulary"}
DIRECT=.50
LOW=.28
SHORT=4
RULES=("critical","adjacent","short","predicate_or_unit")
CONTEXT=re.compile(r"可以|能够|愿意|同意|记得|知道|收到|需要|允许|方便|认识|认得|相信|明白|"
                   r"会|能|有|是|肯|敢|要|准|让|用|在|去|来|行|"
                   r"点钟|分钟|小时|公斤|千克|公里|千米|毫升|厘米|个月|"
                   r"点|时|分|秒|年|月|日|号|天|周|元|块|毛|角|斤|米|里|岁|层|楼|个|人|位|次")
MESSAGE="此处及前后建议回听"
TYPES=("edit","delete","insert","sub","neg_miss","number_miss","fact_miss","correction_miss","approx_miss",
       "neg_extra","number_extra","fact_extra","correction_extra","approx_extra","drop6","sentence_miss")

def need(ok,msg):
    if not ok:raise ValueError(msg)

def sha(path):
    with P(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def ratio(n,d):
    return round(n/d,6) if d else None

def byte_vocab(tokens):
    """Invert the GPT-2 byte alphabet. Each integer id maps to original bytes."""
    keep=set(range(33,127))|set(range(161,173))|set(range(174,256))
    mapping={chr(v):v for v in keep}
    mapping.update({chr(256+j):v for j,v in enumerate(sorted(set(range(256))-keep))})
    out={}
    for text,i in tokens.items():
        if all(c in mapping for c in text):
            out[i]=bytes(mapping[c] for c in text)
    return out

def normalized_offsets(s):
    # Return Python string indices in the original displayed text, not UTF-8 bytes.
    indices=[];norm=[]
    for j,c in enumerate(s):
        q=m.norm(c)
        indices.extend([j]*len(q));norm.append(q)
    return indices if "".join(norm)==m.norm(s) else None

def confidence(piece,vocab):
    if piece.get("used_parts") or piece.get("whole_hyp") is not None:return "pause_replaced",None
    if piece.get("status")!="ok" or piece.get("empty"):return "incomplete",None
    raw=piece.get("raw");n=piece.get("tokens");ids=piece.get("token_ids");probs=piece.get("prob")
    if not (type(raw) is str and type(n) is int and n>0 and isinstance(ids,list) and
            isinstance(probs,list) and len(ids)==len(probs)==n):return "missing",None
    if not all(type(p) in (float,int) and 0<=p<=1 for p in probs):return "invalid_probability",None
    if not all(type(i) is int and i in vocab for i in ids):return "unknown_id",None
    chunks=[vocab[i] for i in ids]
    if b"".join(chunks)!=raw.encode("utf8"):return "byte_mismatch",None
    offsets=normalized_offsets(raw)
    if offsets is None:return "normalization",None
    # A multi-byte character split between tokens takes the weakest participating value.
    ps=[p for p,chunk in zip(probs,chunks) for _ in chunk]
    bychar=[];start=0
    for c in raw:
        end=start+len(c.encode("utf-8"))
        bychar.append(min(ps[start:end]));start=end
    return "ok",[bychar[i] for i in offsets]

def number_spans(raw):
    """(normalized value, optional unit, normalized start/end of value and unit)."""
    s=m.clear(raw)
    out=[]
    for z in m.NUM.finditer(s):
        token,unit=z.groups()
        if not unit and token in ("一","两","幺"):continue
        i=len(m.norm(s[:z.start()]))
        j=i+len(m.norm(token));end=j+len(m.norm(unit or ""))
        out.append((m.number_value(token),m.UNITS.get(unit,unit),i,j,end))
    return out

def locations(text):
    n=m.norm(text)
    spans=[z.span() for regex in (m.NEG,m.CORR,m.APPROX) for z in regex.finditer(n)]
    spans.extend((i,end) for _,_,i,j,end in number_spans(text))
    return {i for a,b in spans for i in range(a,b)}

def review(hyp,pieces,status,vocab):
    """The sole inference interface. No reference, source, duration class or corpus features."""
    out=dict(hyp=hyp,added=None,control=None)
    def finish(code):
        out["route"]=code
        return out
    if m.MARK.search(unicodedata.normalize("NFKC",hyp)):return finish("already_marked")
    if status!="ok" or not m.norm(hyp):return finish("empty_or_failed")
    if not isinstance(pieces,list) or not pieces:return finish("missing")
    # No scoring in a crossed window or on replaced text.
    ps=[];shown=[]
    for piece in pieces:
        code,values=confidence(piece,vocab)
        if code!="ok":return finish(code)
        if m.norm(piece["raw"])!=m.norm(piece.get("hyp","")):return finish("piece_mismatch")
        ps.extend(values);shown.append(m.norm(piece["raw"]))
    n=m.norm(hyp)
    offsets=normalized_offsets(hyp)
    if "".join(shown)!=n or len(ps)!=len(n) or offsets is None:return finish("display_mismatch")
    direct=locations(hyp)
    nearby={j for k in direct for j in (k-1,k+1) if j not in direct}
    context={i for z in CONTEXT.finditer(n) for i in range(z.start(),z.end())}
    options=[]
    for i,p in enumerate(ps):
        if i in direct and p<DIRECT:reason=0
        elif i in nearby and p<LOW:reason=1
        elif len(n)<=SHORT and p<LOW:reason=2
        elif i in context and p<LOW:reason=3
        else:continue
        options.append((p,reason,i))
    def advice(i,why):
        return dict(index=i,begin=offsets[i],end=offsets[i]+1,reason=why,message=MESSAGE)
    if options:
        _,rank,i=min(options)
        out["added"]=advice(i,RULES[rank])
    weak=min(range(len(ps)),key=ps.__getitem__)
    if ps[weak]<LOW:out["control"]=advice(weak,"any_low")
    out["minimum"]=min(ps)
    return finish("eligible")


def unmatched_numbers(a,b):
    """Deterministic LCS matching on value or (value, unit), earliest equal match."""
    n,l=len(a),len(b)
    dp=[[0]*(l+1) for _ in range(n+1)]
    for i in range(n-1,-1,-1):
        for j in range(l-1,-1,-1):
            dp[i][j]=1+dp[i+1][j+1] if a[i][0]==b[j][0] else max(dp[i+1][j],dp[i][j+1])
    i=j=0;old=[];extra=[]
    while i<n and j<l:
        if a[i][0]==b[j][0]:i+=1;j+=1
        elif dp[i+1][j]>=dp[i][j+1]:old.append(a[i][1]);i+=1
        else:extra.append(b[j][1]);j+=1
    return old+[z[1] for z in a[i:]],extra+[z[1] for z in b[j:]]

def unmatched_pattern(regex,a,b,bd):
    left=[z.span() for z in regex.finditer(a)]
    right=[z.span() for z in regex.finditer(b)]
    missed=[];taken=set();j=0
    for start,end in left:
        lo,hi=bd[start]-2,bd[end]+2
        while j<len(right) and right[j][1]<=lo:j+=1
        if j<len(right) and right[j][0]<hi:taken.add(j);j+=1
        else:missed.append(bd[start])
    return missed,[s for idx,(s,_) in enumerate(right) if idx not in taken]

def deviations(ref,hyp,status):
    """Map lexical edits to zero-based displayed-content positions or omission gaps."""
    a,b=m.norm(ref),m.norm(hyp)
    op,ins,bd=m.align(a,b)
    events={k:[] for k in TYPES}
    events["insert"].extend(range(bd[0]))
    for i,v in enumerate(op):
        j=bd[i+1]-int(v!="D")
        events["insert"].extend(range(bd[i],j))
        if v=="D":events["delete"].append(j)
        if v=="S":events["sub"].append(j)
    events["insert"].extend(range(bd[-1],len(b)))
    events["edit"]=events["delete"]+events["insert"]+events["sub"]
    if "DDDDDD" in op:events["drop6"]=[bd[op.index("DDDDDD")]]
    for i,j in m.segments(ref,m.SPLIT):
        if 5*op[i:j].count("D")>=4*(j-i):events["sentence_miss"].append(bd[i])
    for field,pattern in (("neg",m.NEG),("correction",m.CORR),("approx",m.APPROX)):
        events[field+"_miss"],events[field+"_extra"]=unmatched_pattern(pattern,a,b,bd)
    for field in ("number","fact"):
        def terms(s):
            return [((v,u) if field=="fact" else v,i) for v,u,i,_,_ in number_spans(s) if field=="number" or u]
        missing,extra=unmatched_numbers(terms(ref),terms(hyp))
        events[field+"_miss"]=[bd[i] for i in missing]
        events[field+"_extra"]=extra
    official=m.score(dict(ref=ref,hyp=hyp,status=status))
    need(all(len(v)==official["errors" if k=="edit" else k] for k,v in events.items()),"R02 metric disagreement")
    return events

def observe(row,vocab):
    # Advice is computed and fixed before the reference is used to score this row.
    hyp=row["hyp"]
    result=review(hyp,row["pieces"],row["status"],vocab)
    need(result["hyp"]==hyp,"modified text")
    base=unicodedata.normalize("NFKC",hyp)
    marks=[len(m.norm(base[:z.start()])) for z in m.MARK.finditer(base)]
    size=len(m.norm(hyp))
    return dict(source=row["group"],length=size,old=marks,old_internal=[p for p in marks if 0<p<size],
        events=deviations(row["ref"],hyp,row["status"]),failed=row["status"]!="ok",
        route=result["route"],minimum=result.get("minimum"),
        added=result["added"],control=result["control"],
        replaced=any(p.get("used_parts",False) for p in (row.get("pieces") or [])))

def distance(index,sites):
    return min((abs(index-p) for p in sites),default=None)

def hit(index,sites,radius=1):
    return any(abs(index-p)<=radius for p in sites)

def chance(n,sites,radius):
    # Expected hit rate for one uniformly chosen normalized character in this very same output.
    good={p+d for p in sites for d in range(-radius,radius+1) if 0<=p+d<n}
    return len(good)/n if n else 0.

def strategy(rows,key):
    alerts=[(r,r[key]["index"]) for r in rows if r[key] is not None]
    opportunities=sum(r["route"]=="eligible" for r in rows)
    n=len(alerts)
    ds=[distance(i,r["events"]["edit"]) for r,i in alerts]
    exact=sum(d is None for d in ds)
    near=sum(d is not None and d<=1 for d in ds)
    triggered=Counter(r[key]["reason"] for r,i in alerts)
    hist=Counter("exact_manuscript" if d is None else str(d) if d<=2 else "3to5" if d<=5 else "6plus" for d in ds)
    ctrls={}
    for d in (0,1,2):
        expected=sum(chance(r["length"],r["events"]["edit"],d) for r,i in alerts)
        actual=sum(v is not None and v<=d for v in ds)
        ctrls[str(d)]=dict(hits=actual,uniform_expected_hits=round(expected,4),
                            difference=round(actual-expected,4),hit_per_alert=ratio(actual,n))
    eligible_exact=sum(r["route"]=="eligible" and not r["events"]["edit"] for r in rows)
    return dict(eligible=opportunities,alerts=n,rate_all=ratio(n,len(rows)),
        rate_eligible=ratio(n,opportunities),triggered=dict(triggered),distances=dict(hist),
        exact_false_proxy=exact,eligible_exact=eligible_exact,fp_rate_on_eligible_exact=ratio(exact,eligible_exact),
        any_mismatch=n-exact,within_one=near,far_mismatch=n-exact-near,
        precision_any_proxy=ratio(n-exact,n),precision_local_proxy=ratio(near,n),
        critical_within_one=sum(any(hit(i,r["events"][k]) for k in TYPES if k.endswith(("_miss","_extra")) and
                                    k!="sentence_miss") for r,i in alerts),
        baseline_total_marked=sum(bool(r["old"]) for r in rows),new_total_marked=sum(bool(r["old"]) for r in rows)+n,
        by_radius=ctrls)

def by_event(rows,key):
    found=[(r,r["events"][key]) for r in rows if r["events"][key]]
    unmarked=[(r,s) for r,s in found if not r["old"]]
    n=len(found);miss=len(unmarked);total=sum(len(s) for r,s in found)
    covered=sum(any(hit(i,s) for i in r["old"]) for r,s in found if r["length"])
    internal=sum(any(hit(i,s) for i in r["old_internal"]) for r,s in found)
    eligible=sum(r["route"]=="eligible" for r,s in unmarked)
    out=dict(rows=n,events=total,old_unmarked=miss,old_unmarked_events=sum(len(s) for r,s in unmarked),
             old_marked=n-miss,old_near1_nonempty=covered,old_near1_internal=internal,
             originally_unmarked_eligible=eligible,
             unmarked_all_p_ge_half=sum(r["minimum"] is not None and r["minimum"]>=DIRECT for r,s in unmarked))
    for key2 in ("added","control"):
        chosen=[(r,s,r[key2]["index"]) for r,s in unmarked if r[key2] is not None]
        near=sum(hit(i,s) for r,s,i in chosen)
        out[key2]=dict(any=len(chosen),exact=sum(hit(i,s,0) for r,s,i in chosen),near1=near,
            near2=sum(hit(i,s,2) for r,s,i in chosen),event_instances_near1=sum(sum(abs(i-v)<=1 for v in s) for r,s,i in chosen),
            uniform_expected_near1=round(sum(chance(r["length"],s,1) for r,s,i in chosen),4),
            still_no_hint=miss-len(chosen),still_no_local_hint_among_unmarked=miss-near,
            recovery_near1=ratio(near,miss))
    return out

def aggregate(rows,full=True):
    plain=[r for r in rows if not r["old"]]
    both=[r for r in rows if r["added"] and r["control"]]
    result=dict(n=len(rows),failed=sum(r["failed"] for r in rows),replaced=sum(r["replaced"] for r in rows),
        routes=dict(Counter(r["route"] for r in rows)),prior_marked=len(rows)-len(plain),
        prior_marked_exact=sum(bool(r["old"]) and not r["events"]["edit"] for r in rows),
        prior_unmarked_exact=sum(not r["events"]["edit"] for r in plain),
        added=strategy(rows,"added"),control=strategy(rows,"control"),
        paired=dict(both=len(both),different_position=sum(r["added"]["index"]!=r["control"]["index"] for r in both),
                    only_added=sum(bool(r["added"]) and not r["control"] for r in rows),
                    only_control=sum(bool(r["control"]) and not r["added"] for r in rows)))
    fields=TYPES if full else ("edit","neg_miss","number_miss","delete","drop6")
    result["event"]={k:by_event(rows,k) for k in fields}
    return result

def summary(rows):
    groups=defaultdict(list)
    for r in rows:
        groups["source/"+r["source"]].append(r)
        groups["length/"+("empty" if not r["length"] else "1to4" if r["length"]<=SHORT else "5plus")].append(r)
    reasons={}
    for label in RULES:
        triggered=[r for r in rows if r["added"] and r["added"]["reason"]==label]
        record=strategy(triggered,"added")
        reasons[label]={k:record[k] for k in ("alerts","distances","exact_false_proxy","any_mismatch",
            "within_one","far_mismatch","precision_any_proxy","precision_local_proxy","by_radius","critical_within_one")}
    return dict(all=aggregate(rows),slices={k:aggregate(v,False) for k,v in sorted(groups.items())},triggers=reasons)


def read_fixed():
    need(sha(m.__file__)==METRICS,"metrics version")
    expected=None
    allrows={}
    for label,(relative,digest) in FILES.items():
        path=P("runs")/relative
        need(path.resolve()==path.absolute() and path.is_file(),"unexpected prediction path")
        packed=path.read_bytes()
        need(hashlib.sha256(packed).hexdigest()==digest,"prediction digest mismatch")
        table={};signature={}
        for raw in packed.splitlines():
            r=json.loads(raw)
            k=r["id"]
            need(re.fullmatch("validation-[1-9][0-9]*",k) and k not in table,"row identity")
            need(r["group"] in SOURCES and r["mode"]=="batch" and r["status"] in m.STATUSES,"row metadata")
            need(isinstance(r["pieces"],list) and type(r["hyp"]) is str,"piece format")
            signature[k]=(r["group"],r["ref"],r["sec"],r["a"])
            table[k]=r
        ids=sorted(table,key=lambda v:int(v.split("-")[1]))
        need(len(ids)==487 and hashlib.sha256(json.dumps(ids).encode()).hexdigest()==DEV,"not the approved development roster")
        if expected is None:expected=signature
        else:need(expected==signature,"different audio or manuscript")
        allrows[label]=table
    return allrows

def run(folder):
    need(folder.parent==P("runs") and re.fullmatch("R03_[A-Za-z0-9_]+",folder.name) and not folder.is_symlink(),"use runs/R03_NAME")
    need(not folder.exists() or not any(folder.iterdir()),"fresh output required")
    path=P("../Qwen3-ASR-1.7B/vocab.json")
    contents=path.read_bytes()
    need(hashlib.sha256(contents).hexdigest()==VOCAB,"base vocabulary fingerprint")
    vocab=byte_vocab(json.loads(contents))
    rows=read_fixed()
    folder.mkdir(exist_ok=True,mode=0o700)
    reports={}
    for name,records in rows.items():
        start=time.monotonic()
        items=[observe(r,vocab) for r in records.values()]
        g=summary(items)
        g["cpu_wall"]=round(time.monotonic()-start,5)
        reports[name]=g
        full=g["all"]
        print("[HINT01]",name,"n",full["n"],"routes",full["routes"],
              "new",full["added"]["alerts"],"proximal",full["added"]["within_one"],
              "exact_mismatch_free",full["added"]["exact_false_proxy"],"cpu",g["cpu_wall"],flush=True)
    result=dict(protocol="HINT01",scope="dev1",models=reports,
        identity=dict(driver=sha(__file__),roster=DEV,metrics=METRICS,vocab=VOCAB,
                      predictions={k:v[1] for k,v in FILES.items()}),
        policy=dict(direct=DIRECT,weak=LOW,short=SHORT,rule_order=list(RULES),max_added=1,
                    unchanged_text=True,control="minimum_content_probability_below_weak",primary_radius=1))
    save=folder/"summary.json"
    with save.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":"))

def selftest():
    import random
    rng=random.Random(31415)
    vocab={i:bytes([i]) for i in range(256)}
    def example(raw,ref=None,at=None,p=.2):
        bs=list(raw.encode("utf8"));ps=[.9]*len(bs)
        if at is not None:ps[len(raw[:at+1].encode("utf-8"))-1]=p
        return dict(ref=raw if ref is None else ref,hyp=raw,status="ok",group="magic",
            pieces=[dict(raw=raw,hyp=raw,prob=ps,token_ids=bs,tokens=len(ps),status="ok",empty=False)])
    def vote(x):
        return review(x["hyp"],x["pieces"],x["status"],vocab)
    a=example("他今天下午四点到。","他今天下午三点到。",5,.41)
    z=vote(a)
    need(z["added"]["reason"]=="critical" and z["added"]["begin"]==5 and not z["control"],"critical hint")
    need(vote({**a,"ref":"另一个标签","group":"scene"})==z,"reference independence")
    b=example("可以来","不可以来",0)
    c=example("来","来",0)
    d=example("他今天下午到。",None,1)
    e=example("他说可以去公园",None,2)
    f=example("请在三点来接我",None,4)
    need(vote(b)["added"]["reason"]=="short" and not vote(d)["added"] and vote(d)["control"],"short vs weak")
    need(vote(e)["added"]["reason"]=="predicate_or_unit" and vote(f)["added"]["reason"]=="adjacent","context")
    need(vote(example("四点钟",None,0,.5))["added"] is None and vote(example("来",None,0,.28))["added"] is None,"strict cutoffs")
    old=example("可以来","不可以来",0);old["hyp"]="[不确定]可以来"
    paused=example("没来",None,0);paused["pieces"][0]["used_parts"]=True
    damaged=example("没来",None,0);damaged["pieces"][0]["token_ids"][0]=12
    need(vote(old)["route"]=="already_marked" and vote(paused)["route"]=="pause_replaced" and
         vote(damaged)["route"]=="byte_mismatch","guard")
    vals=[observe(x,vocab) for x in [a,b,c,d,old,paused,damaged]]
    result=summary(vals);allg=result["all"]
    need(allg["added"]["alerts"]==3 and allg["added"]["exact_false_proxy"]==1,"misalignment")
    need(allg["event"]["neg_miss"]["added"]["near1"]==1 and allg["event"]["number_miss"]["added"]["near1"]==1,"critical misses")
    need("今天" not in json.dumps(result,ensure_ascii=False),"private text")
    need(byte_vocab({"Ġ":3,"Â":6,"a":1})=={3:b" ",6:b"\xc2",1:b"a"},"byte alphabet")
    need(chance(1,[0],1)==1 and chance(5,[0],1)==.4,"chance baseline")
    for _ in range(2500):
        def one():
            return "".join(rng.choices(["错了","不对","没有","没","4","两只","二点钟","３","   ","元","人","，","。","幺","。","百分之","十","左右","[不确定]"],k=rng.randrange(14)))
        ref,hyp=one(),one()
        ev=deviations(ref,hyp,"ok")
        need(all(0<=i<=len(m.norm(hyp)) for vs in ev.values() for i in vs),"out of range")
    print("[HINT01 PASS] synthetic actions, byte splits, thresholds, display guards, 2500 metric cross-checks")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=P,default=P("runs/R03_hint"))
    parser.add_argument("--self-test",action="store_true")
    a=parser.parse_args()
    if a.self_test:return selftest()
    run(a.out)

if __name__=="__main__":main()

