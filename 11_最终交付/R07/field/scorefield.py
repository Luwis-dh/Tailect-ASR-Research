"""Locked automated metrics on the retrospective field panel. Exports counts only."""
from fielddata import *
from rapidfuzz.distance import Levenshtein as L
import argparse
DIG="零〇一二两三四五六七八九十百千万亿0123456789"
NEG="不没无未非否勿别莫"
PAT={
    "零钱":r"零钱(?!通)|零用钱|细钞票|散钱|小额现金",
    "妻子":r"老婆(?!婆)|妻子|(?<!儿)(?<!孙)媳妇|(?<!老)太太",
    "爷爷":r"(?<!毛)(?<!老)爷爷|(?<!外)祖父",
    "奶奶":r"(?<!老)(?<!太)奶奶|(?<!外)祖母",
    "婆婆":r"(?<!老)婆婆",
    "公公":r"(?<!老)(?<!阳)公公",
    "糍粑":r"糍粑|糍巴|粢粑|麻糍|麻粢|麻糬|麻滋",
}
def word(s,w):
    return bool(re.search(PAT[w],s))
def accepted(s,w):
    if w=="零钱" and re.search("零钱通|电子钱包|微信余额",s):return False
    return word(s,w)
def protected(text,chars):
    return "".join(c for c in text if c in chars)
def text(s):
    return norm(re.sub(r"\[[^\]]*\]|<[^>]*>","",s))
def ratio(a,b):
    return round(a/b,6) if b else None
def freeze_files():
    files=["field.refs.jsonl","field.inputs.jsonl","field.gold.jsonl","fielddata.py","buildfield.py","scorefield.py",
           "summary.json","overlap.json"]+[p.name for p in sorted(HERE.glob("FR*.wav"))]
    return {k:digest(HERE/k) for k in files}
def validate():
    assert json.loads((HERE/"field.lock.json").read_text())==freeze_files()
    refs=rows(HERE/"field.refs.jsonl")
    assert set(r["word"] for r in refs)==set(PAT)
    info=json.loads((HERE/"summary.json").read_text())
    assert all(digest(z["audio"])==u["sha256"] for z,u in zip(refs,info["references"],strict=True))
    g=rows(HERE/"field.gold.jsonl")
    a=rows(HERE/"field.inputs.jsonl")
    assert len(g)==len({r["id"] for r in g})==len(a)
    assert all(set(z)=={"audio","id"} and z["id"]==r["id"] for z,r in zip(a,g))
    assert all(set(z)=={"audio","id","word"} for z in refs)
    return g

def panel(g,h,base):
    n=len(g)
    def event(i,w):
        old=accepted(base[i],w);new=accepted(h[i],w)
        return np.array([1,int(old),int(new),int(new and not old),int(old and not new)],np.int64)
    def summary(ev):
        e=np.zeros(5,dtype=np.int64)
        for i,w in ev:e+=event(i,w)
        return dict(zip(["n","old","new","won","lost"],map(int,e)))
    target=[(i,w) for i,z in enumerate(g) for w in z["target"]]
    observed=[(i,w) for i,w in target if w in g[i]["form"]]
    literal=[(i,w) for i,z in enumerate(g) for w in PAT if w in z["ref"]]
    false=set();prev=set();now=set()
    for i,z in enumerate(g):
        for w in PAT:
            if w in z["target"] or w in z["ambiguous"] or word(z["ref"],w):continue
            if w=="零钱" and set(z["context"])&{"wallet","return_change","pocket"}:continue
            false.add((i,w))
            if word(h[i],w):now.add((i,w))
            if word(base[i],w):prev.add((i,w))
    def issue(k,cond,item):
        a={i for i,z in enumerate(g) if cond(z)}
        b={i for i in a if item(g[i],base[i])}
        c={i for i in a if item(g[i],h[i])}
        return k,dict(n=len(a),before=len(b),after=len(c),added=len(c-b),fixed=len(b-c))
    errors=dict([
        issue("change_verb_lost",lambda z:"return_change" in z["context"],
              lambda z,s:not bool(re.search("找零|找钱|找.{0,3}(?:钱|零|钞票)|退.{0,2}钱",s))),
        issue("wallet_mentioned_as_coins",lambda z:"wallet" in z["context"],
              lambda z,s:word(s,"零钱") and not re.search("微信|支付|余额|零钱通|钱包|账户|账号|转账|理财|提现|扫码|银行卡",s)),
        issue("wallet_tong_lost",lambda z:"零钱通" in z["ref"],lambda z,s:"零钱通" not in s),
        issue("kin_card_as_wife",lambda z:"card_not_wife" in z["context"],lambda z,s:word(s,"妻子")),
        issue("elder_as_wife",lambda z:"elder_not_wife" in z["context"],lambda z,s:word(s,"妻子")),
        issue("grandpa_as_inlaw",lambda z:"爷爷" in z["target"],lambda z,s:word(s,"公公")),
        issue("grandpa_near_inlaw",lambda z:"grandpa_near_inlaw" in z["context"],lambda z,s:word(s,"公公")),
        issue("grandma_as_inlaw",lambda z:"奶奶" in z["target"],lambda z,s:word(s,"婆婆")),
        issue("money_as_coins",lambda z:"money_related" in z["context"] and "零钱" not in z["target"],
              lambda z,s:word(s,"零钱")),
        issue("titles_grandpa_marker_lost",lambda z:"grandpa_nonfamily" in z["context"],
              lambda z,s:not bool(re.search("毛爷爷|老爷爷",s))),
        issue("body_digit_change",lambda z:bool(protected(z["ref"],DIG.replace("零",""))) and "零钱" not in z["ref"],
              lambda z,s:protected(z["ref"],DIG)!=protected(s,DIG)),
        issue("negation_change",lambda z:bool(protected(z["ref"],NEG)),lambda z,s:protected(z["ref"],NEG)!=protected(s,NEG)),
    ])
    lengths=sum(len(z["ref"]) for z in g)
    olderr=[L.distance(z["ref"],t) for z,t in zip(g,base)]
    err=[L.distance(z["ref"],t) for z,t in zip(g,h)]
    return dict(n=n,chars=lengths,errors=sum(err),cer=ratio(sum(err),lengths),old_cer=ratio(sum(olderr),lengths),
        changed=sum(a!=b for a,b in zip(base,h)),better=sum(a>b for a,b in zip(olderr,err)),worse=sum(a<b for a,b in zip(olderr,err)),
        blank=sum(not x for x in h),semantic=summary(target),form_and_meaning=summary(observed),
        by_word={w:summary((i,t) for i,t in target if w==t) for w in PAT},
        literal_hits=sum(w in h[i] for i,w in literal),literal_events=len(literal),
        literal_by_word={w:[sum(t in h[i] for i,t in literal if w==t),sum(w==t for i,t in literal)] for w in PAT},
        false_events=dict(trials=len(false),before=len(prev),after=len(now),added=len(now-prev),fixed=len(prev-now),
                added_by_word=dict(Counter(w for _,w in now-prev)),added_rows=len(set(i for i,_ in now-prev))),
        issues=errors)

def score(g,methods):
    out={};root=None
    for method,f in methods:
        a=rows(f)
        m={r["id"]:text(r["text"]) for r in a}
        assert set(m)=={r["id"] for r in g} and len(m)==len(a) and method not in out
        h=[m[z["id"]] for z in g]
        if root is None:root=h
        subsets={
            "all":lambda z:True,"long":lambda z:z["sec"]>30,
            "nonmagic":lambda z:z["source"]!="magic","magic":lambda z:z["source"]=="magic",
            "new_known_session":lambda z:z["known_session"] and not z["same_session_R06"],
            "single_script":lambda z:z["same_script_count"]==1,
            "no_target":lambda z:not z["target"],"cash":lambda z:"cash" in z["context"],
            "wallet":lambda z:"wallet" in z["context"],"return_change":lambda z:"return_change" in z["context"],
            "confirmed_cash_form":lambda z:"零钱" in z["form"],
        }
        results={}
        for k,filter_ in subsets.items():
            ix=[i for i,z in enumerate(g) if filter_(z)]
            results[k]=panel([g[j] for j in ix],[h[j] for j in ix],[root[j] for j in ix])
        out[method]=dict(sha=digest(f),groups=results)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("methods",nargs="+",help="First is the control. Format name=prediction.jsonl")
    p.add_argument("--output",default="field.results.json")
    args=p.parse_args()
    if Path(args.output).name!=args.output or not args.output.endswith(".json"):raise ValueError("output name")
    g=validate()
    methods=[s.split("=",1) for s in args.methods]
    res=score(g,methods)
    jdump(args.output,res)
    for name,r in res.items():
        z=r["groups"]["all"]
        print(name,z["cer"],z["semantic"],z["form_and_meaning"],z["false_events"])
if __name__=="__main__":main()
