"""Score the immutable prediction archive. No train/tune calls."""
from blind import L,SETS,POINTS,manifest,digest
from evaluate import *
from collections import Counter

def evaluate_panel(p,words,ids):
    if p=="diag":
        # Only this old diagnostic is authorized under R07/panel.
        root=Path("R07/panel")
        g=rows(root/"diag.gold.jsonl")
        tags=[norm(r["old"]) for r in g]
    else:
        root=Path("R06/panel")
        g=rows(root/f"{p}.gold.jsonl")
        h=rows(Path("R06")/f"{p}.V51.jsonl")
        assert ids==[r["id"] for r in h]
        tags=[norm(r["text"]) for r in h]
    inputs=rows(root/f"{p}.inputs.jsonl")
    assert [r["id"] for r in g]==ids==[r["id"] for r in inputs]
    # Never use the census focus ("word") as a reference for selecting candidates.
    text=[norm(r["ref"]) for r in g]
    y=np.array([[(w in t if p=="diag" else w in r["keywords"]) and valid(t,w)
                 for w in words] for t,r in zip(text,g)])
    take=np.array([[present(x,w,True) for w in words] for x in tags])
    other=np.array([[not present(t,w,True) for w in words] for t in text])
    foil=np.broadcast_to(np.array([z.get("kind")=="foil" for z in g])[:,None],y.shape)
    nat=np.array([z.get("source") in ("scene","douyin","luyin","ttrjs") for z in g])
    names=[r["audio"] for r in inputs]
    return (y,take,other,foil,nat),names,text,tags

def report(sc,ref,words,gram,text,tags):
    y,take,other,foil,nat=ref
    # Only sensitivity analysis. These strings are possibilities for alternate realizations.
    # No hard claim that the two expressions are necessarily equivalent in context.
    alias={"忘记":("忘了","忘掉","忘啦","不记得"),"难过":("难受",),"爸爸":("爸","父亲","爹"),
           "哥哥":("哥",),"姐姐":("姐",)}
    approx=np.array([[any(v in s for v in alias.get(w,())) for w in words] for s in tags])
    eligible=y&~take&~approx
    near=(y.astype(np.int16) @ (gram>.5).astype(np.int16)>0)&other&~take
    broad=(other&~take)
    sister=words.index("姐姐")
    hat=words.index("帽子")
    risk=np.array([any(c in t for c in "大打带戴代袋搭答达") for t in text])&other[:,sister]&~take[:,sister]
    report={"counts":counts(ref),"sensitivity_miss":int(eligible.sum()),"near_trials":int(near.sum()),
            "sister_trials":int(risk.sum()),"ranks":{},"points":{}}
    for method,s in sc.items():
        report["ranks"][method]=examine(s,ref)
    for label,(key,thr) in POINTS.items():
        s=sc[key];q=s>=thr
        a=actions(s,ref,thr)
        a.update(sensitivity_hit=int((eligible&q).sum()),near_fp=int((q&near).sum()),
                 sister_risk_fp=int((risk&q[:,sister]).sum()),
                 words_found=int((q&y&~take).any(0).sum()),
                 uncertain=int((q&~(y|other)).sum()))
        for j,tag in ((sister,"sister"),(hat,"hat")):
            a[tag]=dict(events=int(y[:,j].sum()),miss=int((y&~take)[:,j].sum()),
                        hit=int((q&y)[:,j].sum()),rescued=int((q&y&~take)[:,j].sum()),
                        new_fp=int((q&broad)[:,j].sum()))
        report["points"][label]=a
    return report

def summarize():
    assert manifest()==json.load((L/"code-lock.json").open())
    lock=json.load((L/"prediction-lock.json").open())
    assert all(lock[p]==digest(L/f"blind_{p}.npz") for p in SETS)
    output={};parts={}
    for p in SETS:
        z=dict(np.load(L/f"blind_{p}.npz",allow_pickle=False))
        words=z.pop("words").tolist();ids=z.pop("ids").tolist();gram=z.pop("gram")
        ref,paths,text,tags=evaluate_panel(p,words,ids)
        parts[p]=(z,ref,paths,text,tags)
        output[p]=report(z,ref,words,gram,text,tags)
    for name,keys in (("development",["dev","lock"]),("external",["reserve","transfer","general"]),
                      ("stress",["diag","general","reserve","transfer","dev","lock"])):
        sc,ref=combine([parts[k][0] for k in keys],[parts[k][1] for k in keys])
        paths,text,tags=[sum((parts[k][i] for k in keys),[]) for i in (2,3,4)]
        _,ix=np.unique(paths,return_index=True)
        if name!="stress":ix=np.arange(len(paths))
        out=report({k:s[ix] for k,s in sc.items()},tuple(r[ix] for r in ref),words,gram,
                   [text[i] for i in ix],[tags[i] for i in ix])
        out["duplicates_removed"]=len(paths)-len(ix)
        output[name]=out
    with (L/"results.json").open("x") as f:json.dump(output,f,ensure_ascii=False,indent=1)

if __name__=="__main__":summarize()
