"""Historical registers only. Create the two de-identified lookup sheets without model predictions."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,io,json
from prepare import HERE as D,rows,write,digest,check

def csvbody(columns,lines):
    o=io.StringIO()
    w=csv.writer(o,lineterminator="\n")
    w.writerow(columns.split())
    w.writerows(lines)
    return "\ufeff"+o.getvalue()

def main():
    old=D/"audit_controls"
    meta=json.loads((old/"summary.json").read_text(encoding="utf-8"))
    check(meta["mode"]=="text_controls" and not meta["runs"],"only controls permitted")
    check(meta["items_sha256"]==digest(old/"items.jsonl"),"controls changed")
    info=list(rows(D/"meaning.overlap.jsonl"))
    demos={r["word"]:r for r in info if r["word"]}
    query={r["record"]:r for r in info if not r["word"]}
    inventory={z["word"]:z for z in rows(D/"bank.jsonl")}
    cat=list(rows(D/"catalog.jsonl"))
    selected={s.split("\t")[0] for s in (D/"listening.tsv").read_text(encoding="utf-8-sig").splitlines()}
    checks=[r for r in rows(old/"items.jsonl") if r["system"]=="old_reference"]
    byid={r["id"]:r["record"] for r in checks}
    units=defaultdict(list)
    for a in checks:units[a["word"]].append(a)
    grouped=[]
    looked=[]
    for r in cat:
        rec=byid.get(r["id"],r["record"])
        q=query[rec]
        c=r["checks"]
        tags=[a["tag"] for a in c]
        codes="、".join(t for t in tags if t in selected)
        span="、".join(a["tag"]+" "+str(a["span"]) for a in c if a["span"])
        spkr="不明" if q["speaker_seen"] is None else "已见" if q["speaker_seen"] else "未匹配"
        looked.append([rec,q["source"],round(q["sec"],4),q["speaker"] or "",spkr,
                       "、".join(q["pcm_seen"]),"、".join(q["script_seen"]),"、".join(q["same_script_here"]),
                       "、".join(tags) or r.get("old_m",""),codes,span,r["id"]])
    check(len(looked)==len(query)==406 and len(set(x[0] for x in looked))==406,"source mapping")
    for w in sorted(set(demos)|set(units)):
        role={"factory":"出厂","add":"附加","none":"无示范"}[inventory.get(w,{}).get("role","none")]
        d=demos.get(w,{})
        heard=units[w]
        pre=[a for a in heard if a["tier"]=="pre" and not a["contact"]]
        support=[a for a in pre if a["kind"]=="support"]
        near=[a for a in support if a["strict_near"]]
        foil=[a for a in pre if a["kind"]=="foil"]
        caveat="通用词义对照" if not d else "旧题无相应判据" if not heard else "原音与训练重合" if d["pcm_seen"] else "示范未查到同原音"
        grouped.append([w,role,d.get("record",""),"、".join(d.get("pcm_seen",[])),"、".join(d.get("script_seen",[])),len(heard),
                        len(support),len(near),sum(r['voice']=="other_label" for r in near),sum(r["voice"]=="unknown" for r in near),
                        len(foil),sum(r["strict_near"] for r in foil),sum(r["kind"]=="shared" for r in pre),
                        sum(r["kind"]=="review" for r in heard),caveat,"、".join(a["tag"] for a in near),
                        "、".join(sorted(a["tag"] for a in heard if a["tag"] in selected))])
    result={"词项接触与证据.csv":csvbody(
        "词项 示范类型 原音编号 同PCM训练编号 同全文训练编号 全部判据 预听正向 预听近音正向 其中训练未匹配声标 其中声标不明 预听反例 预听近音反例 预听跨义 全部待核 说明 预听近音正向编号 本机试听编号",grouped),
        "录音定位与重合.csv":csvbody(
        "原声编号 来源 秒 声标代号 训练声标接触 同PCM训练编号 同全文训练编号 内部同稿 听记编号 本机试听编号 原听记全句时窗秒 组卷号",sorted(looked))}
    write(D,result)
    print("catalog",len(looked),"term rows",len(grouped),"local cards",sum(bool(r[9]) for r in looked))

if __name__=="__main__":main()

