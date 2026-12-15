"""Independent post-freeze checks, read only. Run with cwd tt_asr_R01/R04."""
import collections as c
import json,hashlib,re,unicodedata as u
from pathlib import Path as P
from rapidfuzz.distance import Levenshtein as L
def load(p):return json.loads(P(p).read_text(encoding="utf-8"))
def rows(p):return [json.loads(x) for x in P(p).read_text(encoding="utf-8").splitlines()]
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def norm(s):return re.sub(r"[\W_]+","",u.normalize("NFKC",s.lower()))
def main():
    assert sha("frozen.sha256")=="e3a9b547adb797f4a17f8a4cdda2fef49d4d0a95cdeebc3125c555f871faea7d"
    s=load("natural/result/summary.json")
    assert s["scorer"]==sha("natural/score.py")=="51d37786a95f339bf7d116a312284006eac403feaa0e987c7ac871d77087b78a"
    assert s["near"]==sha("natural/near.jsonl")
    assert s["cohort"]==sha("natural/cohort.json")
    g=rows("natural/result/review.jsonl");d=load("natural/targets.json")
    assert len(g)==len({x["id"] for x in g})==304
    p={}
    for name,h in s["files"].items():
        path=name+".jsonl"
        assert sha(path)==h
        z=rows(path)
        assert len(z)==304 and {x["id"] for x in z}=={x["id"] for x in g}
        p[name]={x["id"]:norm(x["text"])for x in z}
    near={x["id"]:x for x in rows("natural/near.jsonl")}
    def strict(x):
        return near[x["id"]]["stratum"]=="distinct" and len(norm(x["ref"]))>=6 and 1.1<=len(norm(x["ref"]))/x["sec"]<=7
    assert all(strict(x)==x["strict"]for x in g)
    r={x["id"]:norm(x["ref"])for x in g}
    print("CER denominators and errors",sum(map(len,r.values())),{name:sum(L.distance(r[i],z[i])for i in r)for name,z in p.items()})
    for split in ("validation","long_train"):
        panel=[x for x in g if strict(x) and x["split"]==split]
        expected=s["reports"][split+"_strict"]
        assert expected["rows"]==len(panel)
        for name in ("V51","R04"):
            counts=c.Counter();hits=c.Counter()
            for x in panel:
                for k,n in x["truth"].items():
                    if not d.get(k,{}).get("yubao"):continue
                    pat="|".join(map(re.escape,sorted(d[k]["aliases"],key=len,reverse=True)))
                    a=min(n,len(re.findall(pat,p[name][x["id"]])))
                    assert a==x["score"][name]["hits"].get(k,0),("inspect overlapping aliases",x["id"],k)
                    counts[k]+=n;hits[k]+=a
            macro=sum(hits[k]/n for k,n in counts.items())/len(counts)
            micro=sum(hits.values())/sum(counts.values())
            target=expected["yubao"][name]
            assert abs(target["macro"]-macro)<1e-10 and abs(target["micro"]-micro)<1e-10
            print(split,name,len(panel),sum(hits.values()),sum(counts.values()),len(counts),macro)
    source=[load(path) for path in P("natural.results").glob("*.json")]
    assert len(source)==304 and {x["id"] for x in source}==set(r)
    for x in source:
        z=x["segments"]
        assert z[0]["start"]==0 and all(b["start"]==a["end"]for a,b in zip(z,z[1:]))
        for key,name in [("hyp","R04"),("old_hyp","V51"),("f1_hyp","F1"),("experiment","Vote"),("ctc","CTC")]:
            text="".join(re.sub(r"\[[^\]]*\]","",q[key])for q in z)
            assert norm(text)==p[name][x["id"]]
    print("checked",sha("natural/result/summary.json"))
if __name__=="__main__":main()
