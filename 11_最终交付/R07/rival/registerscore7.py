"""Evaluate only added words, only after all blind candidates are frozen. No changes to R07."""
from register7 import *
from sklearn.metrics import average_precision_score
import re,sys
sys.path.insert(0,str(Path("R07/field").resolve()))
import scorefield as field
ALT={"不认识":["不认得","不相识"],"肚子疼":["肚子痛","肚疼","肚痛"],"拉肚子":["闹肚子","腹泻"]}

def supports(t,w):
    return w in t or any(c in t for c in ALT.get(w,[]))
def reads(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]
def norm(t):
    return "".join(c.lower() for c in re.sub(r"\[[^\]]*\]|<[^>]*>","",t) if c.isalnum())

def truth(part,ids,words):
    if part=="field":
        g=field.validate()
        valid=field.accepted
        neg=lambda r,w:not (w in r["target"] or w in r["ambiguous"] or field.word(r["ref"],w) or
                              w=="零钱" and set(r["context"])&{"wallet","return_change","pocket"})
        pos=lambda r,w:w in r["target"]
        risk=lambda r,w:bool(neg(r,w) and (
            (w=="奶奶" and "爷爷" in r["target"]) or (w=="爷爷" and "奶奶" in r["target"]) or
            (w=="妻子" and set(r["context"])&{"elder_not_wife","card_not_wife"}) or
            (w=="公公" and "爷爷" in r["target"]) or (w=="婆婆" and "奶奶" in r["target"]) or
            (w=="零钱" and "money_related" in r["context"])))
    else:
        g=reads(f"R07/panel/{part}.gold.jsonl")
        valid=supports
        neg=lambda r,w:not supports(r["ref"],w)
        pos=lambda r,w:w in r["positive"]
        risk=lambda r,w:r["target"]==w
    assert ids==[r["id"] for r in g]
    def label(fn):return np.array([[fn(r,w) for w in words] for r in g],bool)
    y,negative,trap=map(label,(pos,neg,risk))
    assert not (y&negative).any()
    hy={}
    for k in ("V51","R07"):
        a=reads(f"R07/{part}.{k}.jsonl")
        h={r["id"]:norm(r["text"]) for r in a}
        assert len(h)==len(g) and set(h)==set(ids)
        hy[k]=label(lambda r,w:valid(h[r["id"]],w))
    return y,negative,trap,hy

def score(part):
    a=dict(np.load(L/f"register-{part}.npz",allow_pickle=False))
    ids=a.pop("ids").tolist();words=a.pop("words").tolist()
    y,negative,trap,hy=truth(part,ids,words)
    out=dict(rows=len(y),words=len(words),positives=int(y.sum()),absent=int(negative.sum()),trap_n=int(trap.sum()),
             n_by_word={w:int(y[:,i].sum()) for i,w in enumerate(words)},models={})
    for name,taken in hy.items():
        missed=y&~taken
        absent=negative&~taken
        stats=dict(missed=int(missed.sum()),present=int((y&taken).sum()),ranks={},points={})
        for k,s in a.items():
            rank=(-s).argsort(1).argsort(1)+1
            allmask=y|negative
            missmask=missed|absent
            ap=average_precision_score(y[allmask],s[allmask]) if y.any() else 0.
            apmiss=average_precision_score(missed[missmask],s[missmask]) if missed.any() else 0.
            stats["ranks"][k]=dict(top1=int((y&(rank==1)).sum()),miss_top1=int((missed&(rank==1)).sum()),
                ap=round(float(ap),5),apmiss=round(float(apmiss),5))
        for tag,(k,t) in POINTS.items():
            found=a[k]>=t
            add=found&missed
            fp=found&absent
            stats["points"][tag]=dict(total=int(found.sum()),true=int((found&y).sum()),false=int((found&negative).sum()),
                unknown=int((found&~(negative|y)).sum()),new_hits=int(add.sum()),new_fp=int(fp.sum()),rows_added_fp=int(fp.any(1).sum()),
                trap_fp=int((found&trap).sum()),new_trap_fp=int((found&trap&~taken).sum()),
                perword={w:dict(added=int(add[:,j].sum()),fp=int(fp[:,j].sum())) for j,w in enumerate(words)})
        out["models"][name]=stats
    return out

def run():
    sealed()
    assert all(Path(f"R07/{p}.R07.jsonl").is_file() for p in PARTS)
    assert {p:sha(L/f"register-{p}.npz") for p in PARTS}==json.loads((L/"register7.predictions.json").read_text())
    complete={p:score(p) for p in PARTS}
    with (L/"registration.results.json").open("x") as f:json.dump(complete,f,ensure_ascii=False,indent=1)
    for p,v in complete.items():
        r=v["models"]["R07"]
        print(p,v["rows"],v["positives"],r["missed"],v["trap_n"])
        for tag,m in r["points"].items():print(tag,m["true"],m["false"],m["new_hits"],m["new_fp"],m["new_trap_fp"])
if __name__=="__main__":run()
