"""Predeclared sensitivity and paired controls for newly registered words.
Run only when V51, R07, only64 and wrong have each produced the entire field panel.
"""
from scorefield import *
METHODS=("V51","R07","only64","wrong")
ORDER=("V51","only64","wrong","R07")

def hidden_old(g):
    tr=set(map(int,open("R05/train.ids")))
    old={z["blind"]:z for z in rows(M/"strata.jsonl")}
    cash={z["id"]:z for z in rows(M/"cashgold.v2.jsonl")}
    def in05(r):
        return r["record"].startswith("train-") and int(r["record"][6:]) in tr
    def screened(r):
        return any((t in old and old[t]["mode"]=="exclude") or t.startswith("L") or (t in cash and cash[t]["panel"]) for t in r["origins"])
    def clean(r):return not in05(r) and not screened(r)
    def genuine(r):return clean(r) and r["source"]!="magic"
    return {
        "all":list(range(len(g))),
        "without_R05_train":[i for i,r in enumerate(g) if not in05(r)],
        "without_R05_train_screened_extra":[i for i,r in enumerate(g) if clean(r)],
        "nonmagic_without_R05_train_screened_extra":[i for i,r in enumerate(g) if genuine(r)],
        "four_rare_or_family":[i for i,r in enumerate(g) if {"爷爷","奶奶","零钱","糍粑"}&set(r["target"])],
        "singleton_script_clean":[i for i,r in enumerate(g) if r["same_script_count"]==1 and clean(r)],
        "C14":[i for i,r in enumerate(g) if "C14" in r["origins"]],
        "C21":[i for i,r in enumerate(g) if "C21" in r["origins"]],
        "negative_no_ambiguity":[i for i,r in enumerate(g) if not r["target"] and not r["ambiguous"]],
    }

def compare(g,hyp):
    base=hyp["V51"]
    current=hyp["R07"]
    only=hyp["only64"]
    wrong=hyp["wrong"]
    reports={}
    for key,rows_ in hidden_old(g).items():
        ss=[g[j] for j in rows_]
        methods={name:[h[j] for j in rows_] for name,h in hyp.items()}
        report=dict(n=len(ss))
        for method,values in methods.items():
            z=panel(ss,values,methods["V51"])
            report[method]={l:z[l] for l in ("chars","errors","cer","semantic","form_and_meaning","by_word","false_events")}
        controls={}
        for prev in ("only64","wrong"):
            z=panel(ss,methods["R07"],methods[prev])
            controls[prev]={l:z[l] for l in ("changed","better","worse","semantic","form_and_meaning","by_word","false_events","issues")}
        report["paired"]=controls
        pattern=defaultdict(Counter)
        form=defaultdict(Counter)
        for i in rows_:
            for w in g[i]["target"]:
                code="".join(str(int(accepted(hyp[m][i],w))) for m in ORDER)
                pattern[w][code]+=1
                if w in g[i]["form"]:form[w][code]+=1
        report["ordered_hits"]=dict(pattern)
        report["ordered_form_hits"]=dict(form)
        report["only_registered_win"]=sum(v["0001"] for v in pattern.values())
        report["only_registered_loss"]=sum(v["1110"] for v in pattern.values())
        report["changes_unique_to_registration"]=sum(current[j]!=only[j] and current[j]!=wrong[j] and current[j]!=base[j] for j in rows_)
        report["same_all"]=sum(len(set(h[j] for h in hyp.values()))==1 for j in rows_)
        reports[key]=report
    def cash_event(name):
        ix=hidden_old(g)[name]
        assert len(ix)==1
        i=ix[0]
        return {k:dict(change_verb=bool(re.search("找零|找钱|找.{0,3}(?:钱|零|钞票)|退.{0,2}钱",v[i])),
                     change_noun=accepted(v[i],"零钱"),generic_cash="钞票" in v[i] or "现金" in v[i],
                     err=L.distance(v[i],g[i]["ref"])) for k,v in hyp.items()}
    return dict(order=ORDER,groups=reports,C14=cash_event("C14"),C21=cash_event("C21"))

def run():
    assert digest(HERE/"contrastfield.py")==json.load((HERE/"contrast.lock.json").open())["contrastfield.py"]
    g=validate()
    pred={}
    for method in METHODS:
        f=HERE.parent/f"field.{method}.jsonl"
        z=rows(f)
        table={r["id"]:text(r["text"]) for r in z}
        assert len(table)==len(z)==len(g) and set(table)=={r["id"] for r in g}
        pred[method]=[table[r["id"]] for r in g]
    out=compare(g,pred)
    jdump("contrast.results.json",out)
    print("control order",ORDER)
    for name,o in out["groups"].items():
        print(name,o["n"],"correct",[(k,o[k]["semantic"]["new"],o[k]["semantic"]["n"]) for k in ORDER],
                    "only_registered_win",o["only_registered_win"],"only_registered_loss",o["only_registered_loss"])
if __name__=="__main__":run()
