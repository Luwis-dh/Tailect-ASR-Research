"""Contrast families chosen solely from historical hearing registers.
Requires only score.py's anonymous per-check booleans, not text or predictions.
Overlapping families cannot be totaled into an accuracy.
"""
from pathlib import Path
from collections import defaultdict
import csv, io, json, os, sys, re
from prepare import HERE,digest,sha,check,rows,write

def main(label):
    os.umask(0o077)
    check(re.fullmatch("[a-zA-Z0-9_][a-zA-Z0-9_-]*",label),"report label")
    base=HERE/("audit_"+label)
    summary=json.loads((base/"summary.json").read_text(encoding="utf-8"))
    source=base/"items.jsonl"
    check(digest(source)==summary["items_sha256"] and summary["score_lock"]==digest(HERE/"score.sha256"),"unexpected scores")
    subset=[]
    for j,line in enumerate((HERE/"families.tsv").read_text(encoding="utf-8").splitlines(),1):
        name,desc,ids=line.split("\t")
        subset.append((j,name,desc,ids.split()))
    assert len(subset)==21
    records=defaultdict(dict)
    for a in rows(source):
        key=a["system"]
        check(key in summary["systems"] and a["tag"] not in records[key],"unknown system or duplicate cue")
        records[key][a["tag"]]=a
    report=[]
    for j,name,desc,tags in subset:
        for key,items in records.items():
            check(len(items)==440,"missing observations")
            selected=[items[t] for t in tags]
            check(all(a["scored"] for a in selected),"non-scored cue in family")
            failed=[a["tag"] for a in selected if not a["passed"]]
            report.append(dict(group=j,title=name,reading=desc,tags=tags,system=key,
                    recordings=len({a["id"] for a in selected}),scripts=len({a["script"] for a in selected}),
                    checks=len(selected),literal=sum(a["literal"] for a in selected),
                    passed=len(tags)-len(failed),all_pass=not failed,failed=failed,
                    conflicts=[a["tag"] for a in selected if a["clash"]],
                    all_old_reference_pass=all(a["reference_pass"] for a in selected)))
    names={"old_reference":"旧题稿","all_registered_words":"全词库照抄","empty":"空稿","unrelated_sentence":"循环错配"}
    out=io.StringIO()
    w=csv.writer(out,lineterminator="\n")
    w.writerow(["组","问题","听辨重点","系统","录音数","稿数","判据数","含目标字串","过判据","整组过关","旧编号","未过项","冲突项"])
    for r in report:
        w.writerow([r["group"],r["title"],r["reading"],names.get(r["system"],r["system"]),r["recordings"],r["scripts"],
                    r["checks"],r["literal"],r["passed"],"是" if r["all_pass"] else "否",
                    "、".join(r["tags"]),"、".join(r["failed"]),"、".join(r["conflicts"])])
    result=dict(source=summary["items_sha256"],families=digest(HERE/"families.tsv"),data=report)
    write(base,{"逐组对照.csv":"\ufeff"+out.getvalue(),"families.json":json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n"})
    print(len(subset),"groups",len(records),"anonymous or control arms")
if __name__=="__main__":
    main(sys.argv[1])

