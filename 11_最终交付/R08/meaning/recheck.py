"""Compare local reviewer exports with prior hearing cues, without saving audio or free text.
Run python -B -X utf8 recheck.py --out review1 A=...json B=...json
"""
from pathlib import Path
from collections import Counter,defaultdict
import itertools, argparse, json, os, re
import hear
from prepare import write,dump,sha,check

def assess(item,c,source):
    check(c["sha"]==item["clipHash"] and c["tag"]==item["tag"],"clip mismatch")
    check(type(item["stage"]) is int and item["stage"] in range(4),"invalid stage")
    for key in ("skipped","assisted"):check(type(item[key]) is bool,"missing audit flag")
    v=item["coverageBeforeTarget"]
    check(type(v) is list and len(v)==2 and all(type(s) in (int,float) and 0<=s<=1 for s in v),"invalid audio coverage")
    check(item["firstSound"] in ("很接近","部分相似","没听到","拿不准",""),"unrecognized sound rating")
    check(item["firstSense"] in ("同一个意思","意思不同","没有这个词","无法判断",""),"unrecognized sense rating")
    completed=bool(item["stage"]==3 and item["firstSound"] and item["firstSense"])
    why=[]
    if not completed:why.append("未完成")
    if item["skipped"]:why.append("直接查看")
    if item["assisted"]:why.append("关联提示")
    if item["sameTargetSeen"] is not False:why.append("本轮见过同词或未记录")
    if min(v)<.9:why.append("展示词义前播放不足九成")
    if item["started"]!=[True,True]:why.append("未启动两段")
    sense=item["firstSense"]
    effective=sense not in ("无法判断","")
    supported=True if c["kind"]=="原注倾向目标义" else False if c["kind"]=="另一种含义" else None
    contradiction=(sense=="同一个意思")!=supported if not why and supported is not None and effective else None
    sound=item["firstSound"]
    conflict=None
    if not why and sound in ("很接近","没听到") and c["form"] in ("听来接近","读法不同"):
        conflict=(sound=="很接近")!=(c["form"]=="听来接近")
    return dict(listener=source,tag=c["tag"],word=c["word"],old=c["kind"],old_sound=c["form"],
                hearing=sound,sense=sense,has_correction=bool(item["correction"].strip()),analytic=not why,
                exclusions=why,sense_disagreement=contradiction,sound_disagreement=conflict)

def parse(payload,source,answers):
    check(payload["schema"]=="r08-old-hearing-v1","unsupported export format")
    seen=set()
    logs=[]
    for item in payload["items"]:
        tag=item["tag"]
        check(tag in answers and tag not in seen,"unknown or repeated listening ID")
        seen.add(tag)
        logs.append(assess(item,answers[tag],source))
    return logs

def aggregate(rows):
    by=defaultdict(dict)
    for r in rows:
        if r["analytic"]:by[r["listener"]][r["tag"]]=r
    agreement=[]
    for a,b in itertools.combinations(sorted(by),2):
        shared=set(by[a])&set(by[b])
        x=[k for k in shared if "无法判断" not in (by[a][k]["sense"],by[b][k]["sense"])]
        same=sum(by[a][k]["sense"]==by[b][k]["sense"] for k in x)
        agreement.append(dict(pair=[a,b],both=len(shared),comparable=len(x),same_sense=same))
    return dict(total=len(rows),retained=sum(r["analytic"] for r in rows),
                listeners=len({r["listener"] for r in rows}),pairwise=agreement,
                reasons=Counter(v for r in rows for v in r["exclusions"]),
                sound_disagreement=[(r["listener"],r["tag"]) for r in rows if r["sound_disagreement"]],
                sense_disagreement=[(r["listener"],r["tag"]) for r in rows if r["sense_disagreement"]],
                with_comment=[(r["listener"],r["tag"]) for r in rows if r["has_correction"]])

def main():
    os.umask(0o077)
    args=argparse.ArgumentParser()
    args.add_argument("--out",required=True,help="new report subdirectory")
    args.add_argument("exports",nargs="+",help="A=report.json B=report2.json")
    a=args.parse_args()
    check(re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_-]*",a.out),"invalid output label")
    answers={c["answer"]["tag"]:c["answer"] for c in hear.create_cards(shuffle=False)}
    logs=[];seen={}
    for e in a.exports:
        name,_,path=e.partition("=")
        check(re.fullmatch("[A-Z][0-9]?",name) and name not in seen,"invalid anonymous label")
        raw=Path(path).read_bytes()
        h=sha(raw)
        check(h not in seen.values(),"duplicate export")
        seen[name]=h
        logs.extend(parse(json.loads(raw.decode("utf-8-sig")),name,answers))
    result=aggregate(logs)
    result["files"]=seen
    output={"summary.json":json.dumps(result,ensure_ascii=False,indent=2)+"\n",
            "ratings.jsonl":"".join(dump(z)+"\n" for z in logs)}
    write(hear.HERE/("local_review_"+a.out),output)
    print("听记",result["total"],"条，本轮首次无提示且播放达到阈值",result["retained"],"条")

if __name__=="__main__":main()

