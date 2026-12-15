"""本机匿名统计复核。Python -B 执行，无参数，无写入。不能从汇总重建聚类重抽。"""
import gzip
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

if not __debug__:
    raise RuntimeError("请关闭 Python 优化模式，以保留复核断言。")

root = Path(__file__).resolve().parents[1]
p = root / "06_实验记录/R03/blind_lock"
code = root / "05_训练代码与配置/R03"

def read(name):
    return json.loads((p / (name + ".json")).read_bytes())

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

frozen, decision = read("R03_frozen"), read("R03_lock_decision")
report, receipts = read("report"), read("receipts")
sl, complete = read("slices"), read("complete")
un, audit = read("uncertainty_summary"), read("audited_binding")
exposure, hearing = read("exposures"), read("heard_summary")
tab = json.loads(gzip.decompress((p / "tables.json.gz").read_bytes()))
lock = tab["scopes"]["lock"]
for tag, spec in frozen["manifest"].items():
    canonical = json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(",",":")).encode()
    assert sha256(canonical).hexdigest() == frozen["all_models"][tag]
for name, expected in {
        "heard_summary.json":"d9f1add9c1900b7af9759054462cb6544b4300b065ec0430cb905b9e11f8e05b",
        "complete.json":"28a7ef15ef0ee3fa029e22c1bde093cbc03107c9bc644f3674267691c2cd05fb",
        "audited_binding.json":"9ed03b413ae4c8896acd098a61e0413fb751098da140ed64ffe5307a49a49aa5"}.items():
    assert digest(p/name) == expected
assert frozen["decision"] == digest(p / "R03_lock_decision.json")
assert decision["candidates"] == ["F1@4000"] and frozen["manifest"]["new"]["spec"] == ["R03_F1", "4000"]
assert report["freeze"] == "119a5a9365c1062409c2e04d2d976e58ceff6f09173758abaf16560c7be6ca8f"
for field, file_name in dict(freeze="R03_frozen.json", outputs="receipts.json", slices="slices.json",
                             tables="tables.json.gz", exposures="exposures.json",
                             uncertainty="uncertainty_summary.json").items():
    assert report[field] == digest(p / file_name)
for name in ("r3_uncertainty.py", "r3_slices3.py", "r3_register6.py"):
    assert frozen["technical"][name] == digest(code / name)
for file_name in ("05_训练代码与配置/R03/r3_complete2.py", "05_训练代码与配置/R03/r3_report_tables2.py",
                  "07_评估报告/R03/dev2选型.md", "07_评估报告/R03/dev2自动表.md"):
    assert decision["evidence"][file_name] == digest(root / file_name)
assert complete["script"] == digest(code / "r3_complete2.py")
assert complete["report"] == digest(p / "report.json") and complete["outputs"] == report["outputs"]
assert complete["freeze"] == audit["freeze"] == un["binding"]["freeze_sha256"] == report["freeze"]
assert un["binding"] == tab["binding"] and un["tables_sha256"] == report["tables"]
assert all(un["binding"][k] == v for k,v in frozen["uncertainty"].items())
assert audit["lineage"] == exposure["new"] and audit["files"] == un["binding"]["predictions_sha256"]
assert audit["raw"] == {k: receipts[k + "_batch"]["sha256"] for k in frozen["models"]}
assert frozen["models"] == {k:frozen["all_models"][k] for k in audit["files"]}
for tag, ctrl in (("v51", "vcontrol"), ("base", "bcontrol")):
    assert frozen["manifest"][tag]["model"]["model"]["weights"] == frozen["manifest"][ctrl]["model"]["model"]["weights"]
    assert frozen["manifest"][ctrl]["model"]["scripts"] == frozen["manifest"]["new"]["model"]["scripts"]

tags = tuple(sl["inputs"]["tags"])
rx = sl["rows"]
assert rx["columns"] == ["alias", *tags]
rows = {r[0]: {tag: dict(zip(rx["model_fields"], arr)) for tag, arr in zip(tags, r[1:])} for r in rx["data"]}
assert len(rows) == len(rx["data"]) == 4284
assert set(tags) == set(frozen["all_models"]) and len(receipts) == 12
for mode, n in (("batch", 4284), ("single", 108)):
    col = sl[mode]
    counts = {tag:col["models"][tag]["counts"] for tag in tags}
    for tag, c in counts.items():
        rc = receipts[tag + "_" + mode]
        assert rc["mode"] == mode
        assert rc["ts"] > (frozen["ts"] if mode == "batch" else receipts[tag + "_batch"]["ts"])
        if mode == "single":
            timed = sl["timing"]["single"][tag]["all"]
            assert timed["measured"] == n and abs(sl["timing"]["single_anomalies"][tag][0]["elapsed"] - timed["seconds"]["max"]) < 1e-8
        assert rc["n"] == c["n"] == n and rc["resume_rows"] == 0
        assert rc["identity"] == frozen["all_models"][tag] and rc["freeze"] == report["freeze"]
        assert rc["sha256"] == sl["inputs"]["sha256"][mode][tag]
        assert c["errors"] == c["delete"] + c["sub"] + c["insert"]
        assert c["at_risk"] == c["unmarked_risk"] + c["marked_risk"]
        a = complete[mode][tag]["counts"]
        assert c["failed"] == a["status_failed"] and a["incomplete"] == c["failed"] + a["extra_vs_status"]
        assert c["output_empty"] == a["no_body"]
        for prefix in ("source/", "seconds/", "seen/"):
            src = [v for k,v in col["slices"].items() if k.startswith(prefix) and v["n"]]
            assert all(sum(g["models"][tag]["counts"][k] for g in src) == v for k,v in c.items())
        if mode == "batch":
            for k in rx["model_fields"]:
                assert sum(v[tag][k] for v in rows.values()) == c[k]
    for lhs, paired in col["paired"].items():
        for rhs, pair in paired.items():
            if mode == "single":
                tm = sl["timing"]["paired"][lhs][rhs]
                assert tm["common"] == tm["faster"] + tm["slower"] + tm["tied"] == n
            for k, x in pair["fields"].items():
                assert x["delta"] == counts[lhs][k] - counts[rhs][k]
                assert x["lower"] + x["same"] + x["higher"] == n
                for prefix in ("source/", "seconds/"):
                    parts = [v[k] for name,v in pair["by_slice"].items() if name.startswith(prefix)]
                    assert [sum(a) for a in zip(*parts)] == [x[j] for j in ("lower","same","higher","delta")]
                if mode == "batch" and k in rx["model_fields"]:
                    changes = [v[lhs][k] - v[rhs][k] for v in rows.values()]
                    assert (sum(changes), sum(x<0 for x in changes), sum(x>0 for x in changes)) == (x["delta"],x["lower"],x["higher"])
    print(mode, "各版删除、插入、字差、未提示", {k: [v[f] for f in ("delete","insert","errors","unmarked_risk")] for k,v in counts.items()})
    for tag in tags:
        sources = [g["models"][tag]["counts"] for name,g in col["slices"].items() if name.startswith("source/") and g["n"]]
        print(tag, "来源等权删除率 %", round(100 * mean(g["delete"]/g["chars"] for g in sources), 6))

# 独立计算计数、分母与汇总表间的关系。表中同一条上可多次发生事件。
def columns(k):
    if k in ("cer","del","ins","sub"):
        return {"cer":"errors","del":"delete","ins":"insert","sub":"sub"}[k], "chars"
    if k in ("neg","correction","approx","number","fact","sentence","clause"):
        return k + "_miss", k + "_n"
    return k, {"blank":"ref_nonempty","speech_on_empty":"ref_empty","drop6":"long6","half":"long8"}.get(k, "n")

def compare(full, brief):
    for surname, items in brief["paired"].items():
        for name,item in items.items():
            x = full["paired"][surname][name]
            assert all(v == (x[k] if k != "ci95" else {m:u["ci95"] for m,u in x["intervals"].items()}) for k,v in item.items())

def point(group):
    counts = {tag:it["counts"] for tag,it in group["models"].items()}
    for key, metrics in group["paired"].items():
        tag = key.split("_minus_")[1]
        for k,v in metrics.items():
            a,b = columns(k)
            den = counts["new"][b]
            assert den == counts[tag][b] == v["denominator"]
            num = counts["new"][a] - counts[tag][a]
            assert (round(num / den,8) if den else None) == v["delta"], (k, num, den, v)
            assert v["lower_rows"] + v["higher_rows"] + v["tied_rows"] == group["n"]
            assert v["no_denominator_rows"] + v["eligible_rows"] == group["n"]
            for m,r in v["intervals"].items():
                assert r["valid_draws"] + r["missing_draws"] == 5000
                assert (r["ci95"] is None) == (r["reason"] is not None)
                if r["ci95"] is not None:
                    assert r["valid_draws"] >= 4750 and r["eligible_units"] >= 10 and r["discordant_units"] >= 5

assert tab["resampling"] == un["resampling"]
assert tab["resampling"]["seed"] == 121403 and tab["resampling"]["replicates"] == 5000
assert lock["text_clusters"] == lock["design"]["text"]["units"] == 4145
assert lock["known_clusters"] + lock["unknown"] == lock["design"]["speaker_plus_unknown_rows"]["units"] == 728
for scope, group in tab["scopes"].items():
    point(group)
    compare(group,un["scopes"][scope])
    compare(group["equal_source"],un["scopes"][scope]["equal_source"])
    for src, g in group["sources"].items():
        point(g)
        if scope == "lock":
            compare(g,un["scopes"][scope]["sources"][src])
            for tag, model in g["models"].items():
                c = model["counts"]
                from_slices = sl["batch"]["slices"]["source/" + src]["models"][tag]["counts"]
                assert all(c[k] == from_slices[k] for k in c.keys() & from_slices.keys())
            print(src, g["n"], "删字差",g["models"]["new"]["counts"]["delete"]-g["models"]["v51"]["counts"]["delete"])
    for tag, model in group["models"].items():
        assert all(sum(g["models"][tag]["counts"][k] for g in group["sources"].values()) == v for k,v in model["counts"].items())
    v = group["paired"]["new_minus_v51"]["del"]
    print(scope, group["n"], "删除差百分点", round(v["delta"] * 100, 6), "封存区间（比例）", {k:u["ci95"] for k,u in v["intervals"].items()})
for tag,model in lock["models"].items():
    c = model["counts"]
    sc = sl["batch"]["models"][tag]["counts"]
    assert all(c[k] == sc[k] for k in c.keys() & sc.keys())
    for pref in ("candidate_seen candidate_unseen", "train_seen train_unseen", "known unknown"):
        assert all(sum(tab["scopes"][x]["models"][tag]["counts"][k] for x in pref.split()) == n for k,n in c.items())
for tag in ("v51","base","r02"):
    for name, metric in lock["paired"]["new_minus_"+tag].items():
        k, _ = columns(name)
        if k in sl["batch"]["paired"]["new"][tag]["fields"]:
            x = sl["batch"]["paired"]["new"][tag]["fields"][k]
            assert (metric["lower_rows"], metric["higher_rows"]) == (x["lower"], x["higher"])
    ds = [(g["models"]["new"]["counts"]["delete"]-g["models"][tag]["counts"]["delete"])/g["models"]["new"]["counts"]["chars"] for g in lock["sources"].values()]
    assert abs(mean(ds) - lock["equal_source"]["paired"]["new_minus_"+tag]["del"]["delta"]) < 1e-8

for tag in ("v51","vcontrol","r02","base","bcontrol"):
    pairs = [(v["new"],v[tag]) for v in rows.values()]
    diff = [a["delete"]-b["delete"] for a,b in pairs]
    print(tag, "少删条/多删条，少删字/多删字", sum(x<0 for x in diff),sum(x>0 for x in diff),-sum(min(x,0) for x in diff),sum(max(x,0) for x in diff))
    print("少删但总字差上升",sum(a["delete"]<b["delete"] and a["errors"]>b["errors"] for a,b in pairs))
    for k in ("drop6","neg_miss","number_miss","fact_miss","critical"):
        changed = [a for a,b in pairs if a[k]>b[k]]
        print(k, "增加条、其中未提示", len(changed), sum(not a["uncertain"] for a in changed))
    removed = [a for a,b in pairs if b["uncertain"] and not a["uncertain"]]
    print("提示消失，F1有关键事件",len(removed),sum(a["critical"] for a in removed))
    skip = set(complete["anomalies"]["batch"][tag]) | set(complete["anomalies"]["batch"]["new"])
    print("对称剔除未完成或无正文后删字净差", sum(v["new"]["delete"]-v[tag]["delete"] for k,v in rows.items() if k not in skip))
    baseline = {k:Counter((bool(a[k]),bool(b[k])) for a,b in pairs) for k in ("errors","drop6","critical")}
    print("逐项同时发生 (F1,对照)",baseline)
    print("两版都有关键事件且仅对照提示",sum(a["critical"] and b["critical"] and not a["uncertain"] and b["uncertain"] for a,b in pairs))

# 以下按对照输出的变化事后分组，仅检查量级。
for status in (-1, 0, 1):
    selected = [v for v in rows.values() if (v["vcontrol"]["delete"]>v["v51"]["delete"]) - (v["vcontrol"]["delete"]<v["v51"]["delete"]) == status]
    print("V5.1 流程改变的删字方向",status,"条数",len(selected),"F1、同流程、原版", [sum(v[tag]["delete"] for v in selected) for tag in ("new","vcontrol","v51")])
for stratum, totals in hearing["totals"].items():
    group = {k:v["ratings"] for k,v in hearing["items"].items() if ("source" if v["stratum"]=="source" else "extra")==stratum}
    for tag, total in totals.items():
        assert Counter(r[tag] for r in group.values()) == total
    print(stratum, "F1与V5.1异码", [(k,r["new"],r["v51"])for k,r in group.items() if r["new"]!=r["v51"]])
print("匿名核算通过。区间仅校核声明、记录和源码方法，未重新抽样。")

