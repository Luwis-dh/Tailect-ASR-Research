"""Aggregate-only R03 audit tables. The self-test never reads a real run."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = HERE.parents[1]
MODES = ("batch", "single")
CLASSIC = {"v51", "r02", "base", "vcontrol", "bcontrol"}
LABELS = {"v51": "V5.1", "r02": "R02", "base": "原始千问", "new": "冻结候选",
          "vcontrol": "V5.1 同流程", "bcontrol": "千问同流程"}
SOURCES = ["magic", "luyin", "110_audio", "audio/110_audio", "scene", "yubao_sentence",
           "yubao_vocabulary", "douyin", "ttrjs"]
STATUS = {"ok": "正常", "silent": "静音", "timeout": "超时", "cap": "触顶",
          "repeat": "复读停止", "partial": "部分", "error": "出错", "empty": "空答"}
DETAIL = {"incomplete": "未完整", "status_failed": "失败", "extra_vs_status": "状态外未完整",
          "timeout": "超时", "partial": "部分", "repeat": "复读停止", "cap": "触顶",
          "error": "出错", "empty": "空答", "unexpected_speech": "静音有词",
          "check_incomplete": "复核未全", "no_body": "无正文", "all_silent": "全静音",
          "any_silent": "有静音段", "incomplete_or_no_body": "未完整或无正文", "review_timeout": "复核超时", "retry_timeout": "重试超时",
          "any_observed_timeout": "观察到超时", "recovered": "重试恢复",
          "any_observed_first_stop": "初停", "multiple_outer_pieces": "多段"}
TRACE = {"first_failed": "首轮失败", "first_stopped": "初停", "retried": "重试",
         "recovered": "重试恢复", "retry_failed": "重试失败", "restored_from_empty": "空答补回",
         "check_incomplete": "复核未全", "failed": "失败", "ge5": "本批≥5秒",
         "top12": "最慢十二", "ge2": "≥2秒", "unmeasured": "无计时"}
KEYS = ["neg", "correction", "approx", "number", "fact"]
UNKNOWN = "未知"


def check(ok, what="摘要结构不符"):
    if not ok:
        raise ValueError(what)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(v, length=64):
    check(isinstance(v, str) and re.fullmatch("[a-f0-9]{%d}" % length, v), "摘要标识非法")
    return v


def no_duplicate(items):
    obj = dict(items)
    check(len(obj) == len(items), "重复的 JSON 键")
    return obj


def verified(raw, scope, size, pins):
    # A receipt binds a numeric table to a registered input hash, not to the truth of the transcript.
    h = {k: sha(v) for k, v in raw.items()}
    objs = {k: json.loads(v, object_pairs_hook=no_duplicate) for k, v in raw.items()}
    p, c, r, s = (objs[k] for k in ("report", "complete", "receipts", "slices"))
    u = objs.get("uncertainty_summary")
    auth = fingerprint(p["freeze"])
    for name, pin in pins.items():
        if pin is not None:
            check(fingerprint(pin) == (auth if name == "freeze" else h[name]), "外部锚点不符")
    check(p["scope"] == scope == c["scope"] and c["freeze"] == auth, "分区或冻结摘要不符")
    check(c["report"] == h["report"] and h["receipts"] == c["outputs"] == p["outputs"]
          and h["slices"] == p["slices"], "登记报告、收据、完整性复算或分层摘要不同源")
    fingerprint(c["judged"])
    check(c["script"] == sha((HERE/"r3_complete2.py").read_bytes()), "完整性脚本摘要不符")
    check(s["schema"] == "R03-slices-v3" and s["batch"]["n"] == size)
    tags = s["inputs"]["tags"]
    check(len(tags) == len(set(tags)) and CLASSIC < set(tags))
    if scope == "lock":
        check(set(tags) == CLASSIC | {"new"})
    else:
        check(all(re.fullmatch(r"E[A-Za-z]*[0-9]+|F[012]", k) for k in set(tags)-CLASSIC))
    check(set(r) == {k+"_"+m for k in tags for m in MODES})
    check(0 < s["single"]["n"] <= size)
    roster = {fingerprint(v[0], 16) for v in s["rows"]["data"]}
    check(len(roster) == len(s["rows"]["data"]) == size and
          s["rows"]["columns"] == ["alias"]+tags, "匿名行清单不符")
    check(all(x["alias"] in roster and set(x["models"]) == set(tags) for x in s["cases"]))
    temp = {}
    for mode in MODES:
        g = s[mode]
        nn = g["n"]
        check(set(c[mode]) == set(s["timing"]["first_pass"][mode]) == set(tags)
              == set(s["inputs"]["sha256"][mode]) == set(g["models"])
              == set(c["anomalies"][mode]))
        src = [v for key, v in g["slices"].items() if key.startswith("source/")]
        check(sum(x["n"] for x in src) == nn)
        for k in tags:
            rec = r[k+"_"+mode]
            check(rec["freeze"] == auth and rec["mode"] == mode and rec["n"] == nn)
            check(fingerprint(rec["identity"]) == temp.setdefault(k, rec["identity"]))
            check(s["inputs"]["sha256"][mode][k] == fingerprint(rec["sha256"]))
            cc, sc = c[mode][k]["counts"], g["models"][k]["counts"]
            check(cc["n"] == sc["n"] == nn and
                  cc["incomplete"] == cc["status_failed"] + cc["extra_vs_status"]
                  and cc["status_failed"] == sc["failed"])
            check(s["timing"]["first_pass"][mode][k]["recordings"]["n"] == nn)
            for metric in sc:
                check(sum(x["models"][k]["counts"][metric] for x in src if x["n"]) == sc[metric],
                      "分来源总计不符")
            case = c["anomalies"][mode][k]
            check(case.keys() <= roster, "分段事件编号未在本批出现")
            for alias, facts in case.items():
                fingerprint(alias, 16)
                check(facts and set(facts) <= set(DETAIL))
            for fact in DETAIL:
                check(cc[fact] == sum(fact in reasons for reasons in case.values()), "分段明细不符")
    if u is not None:
        check(scope == "lock" and h["uncertainty_summary"] == p["uncertainty"]
              and u["tables_sha256"] == fingerprint(p["tables"]))
        b = u["binding"]
        check(b["scope"] == "lock" and b["freeze_sha256"] == auth
              and b["script_sha256"] == sha((HERE/"r3_uncertainty.py").read_bytes()))
        focus = ("new", "base", "v51", "r02")
        check(b["models"] == {k: temp[k] for k in focus})
        base_predictions = {k: r[k+"_batch"]["sha256"] for k in focus}
        audit = objs.get('audited_binding')
        if audit is None:
            check(b["predictions_sha256"] == base_predictions)
        else:
            check(h["audited_binding"] == "9ed03b413ae4c8896acd098a61e0413fb751098da140ed64ffe5307a49a49aa5")
            check(audit['raw'] == base_predictions and audit['freeze']==auth)
            check(h['exposures']==p['exposures'] and audit['lineage']==objs['exposures']['new'])
            check(b['predictions_sha256']==audit['files'] and set(audit['files'])==set(focus))
            check(audit['lineage']['exposed']==u['scopes']['candidate_seen']['n'])
        check(u["scopes"]["lock"]["n"] == size)
        for k in focus:
            x = u["scopes"]["lock"]["models"][k]["counts"]
            check(all(x[j] == s["batch"]["models"][k]["counts"][j]
                      for j in ("n", "chars", "delete", "insert", "errors")))
    return s, c, u, dict(h, freeze=auth)


def fmt(v, digits=3):
    if v is None:
        return UNKNOWN
    check(type(v) in (int, float) and math.isfinite(v))
    return format(v, f".{digits}f")


def count(v):
    check(type(v) is int and v >= 0, "计数非法")
    return str(v)


def frac(a, b):
    return count(a)+"/"+count(b) if b else "无分母"


def pair(x, keys):
    return "/".join(count(x[k]) for k in keys.split())


def source(name):
    check(name in SOURCES or re.fullmatch("other_[0-9a-f]{16}", name or ""))
    return name


def label(k):
    return LABELS.get(k, k)


def table(out, columns, rows):
    out.extend(["", "| " + " | ".join(columns) + " |", "|" + "---|"*len(columns)])
    for row in rows:
        check(len(row) == len(columns))
        out.append("| " + " | ".join(row) + " |")
    out.append("")


def groups(x):
    yield "全部", x
    for key, group in sorted(x["slices"].items()):
        if key.startswith("source/") and group["n"]:
            yield source(key[7:]), group


def scores(out, s, c, mode, tags):
    g = s[mode]
    current = list(groups(g))
    missing = [k for k in SOURCES if "source/"+k not in g["slices"] or not g["slices"]["source/"+k]["n"]]
    out.append("没有录音的来源为 " + "、".join(missing) + "。" if missing else "九个列明来源均有录音。")
    out.append("只有极少录音或事件的来源仅供定位。来源名称沿用清单，不能据名称判断是否人工复核。")
    for group, d in current:
        out.append("")
        out.append("### " + group + "　" + count(d["n"]) + " 条")
        rows, obs = [], []
        for k in tags:
            x = d["models"][k]["counts"]
            check(x["n"] == d["n"] and x["errors"] == x["delete"] + x["insert"] + x["sub"])
            rows.append([label(k), count(x["chars"]), count(x["errors"]),
                         pair(x, "delete insert sub"),
                         fmt(x["delete"]*100/x["chars"], 2)+"%" if x["chars"] else "无分母",
                         frac(x["drop6"], x["long6"]), frac(x["sentence_miss"], x["sentence_n"]),
                         frac(x["clause_miss"], x["clause_n"]), pair(x, "echo blank"),
                         pair(x, "failed timeout"), count(x["uncertain"])])
            obs.append([label(k)]+[pair(x, t+"_miss "+t+"_n "+t+"_extra") for t in KEYS])
        table(out, ["版本", "稿字", "字差", "删/插/换", "删除率", "长删", "整句", "分句",
                    "复读/空答", "失败/超时", "标疑"], rows)
        table(out, ["版本", "否定", "改口", "约数", "数字", "数值与单位"], obs)
    out.append("### 首轮和最终返回")
    out.append("首轮异常列按明确出现 / 未能判断列出录音数。各事件可能在同条里重合。"
               "重试恢复指至少一个片段恢复，不能推出整条最终完整。")
    rows, status = [], []
    for k in tags:
        z = s["timing"]["first_pass"][mode][k]["recordings"]
        q = c[mode][k]["counts"]
        rows.append([label(k), count(z["complete"])]+[
            pair(z["events"][event], "yes unknown")
            for event in ("first_failed", "first_stopped", "retried", "recovered", "retry_failed",
                          "restored_from_empty", "check_incomplete")])
        status.append([label(k), count(q["status_failed"]), count(q["extra_vs_status"]),
                       count(q["incomplete"]), count(q["no_body"]), count(q["incomplete_or_no_body"]),
                       count(q["partial"]), pair(q, "timeout review_timeout retry_timeout"),
                       count(q["any_observed_timeout"])])
    table(out, ["版本", "轨迹齐", "首轮失败", "初停", "重试", "重试恢复", "重试失败", "空答补回", "复核未全"], rows)
    out.append("分段完整性复算只检查已记录的段。无正文包含可能有效的静音，不能一概认作漏句。"
               "超时列分列最终段、停顿复核和重试，末列只计发生过超时的不同录音。")
    table(out, ["版本", "状态失败", "额外未完整", "未完整", "无正文", "两者并集", "部分",
                "段/复核/重试超时", "超时并集"], status)


def differences(out, g, tags):
    out.append("### 同一录音的变化方向")
    out.append("每格为**减少条数 / 增加条数 / 净变化量**，按本版减对照。"
               "例如一条少漏两个数字，第一列增加一，第三列减少二。"
               "删除和插入的净变化按字计，长删与失败按录音计，其余按事件计。"
               "这些变化只反映对稿计数。")
    rows, facts = [], []
    for lhs in tags:
        peers = {"vcontrol": ("v51",), "bcontrol": ("base",), "r02": ("v51",), "v51": (), "base": ()}
        for rhs in peers.get(lhs, ("v51", "vcontrol", "r02", "base", "bcontrol")):
            pos = rhs in g["paired"].get(lhs, {})
            x, y = (lhs, rhs) if pos else (rhs, lhs)
            fields = g["paired"][x][y]["fields"]
            def one(metric):
                f = fields[metric]
                lo, hi = (f["lower"], f["higher"]) if pos else (f["higher"], f["lower"])
                net = f["delta"] if pos else -f["delta"]
                check(type(net) is int and lo + hi + f["same"] == g["n"])
                check(net == g["models"][lhs]["counts"][metric] - g["models"][rhs]["counts"][metric],
                      "配对方向不符")
                return count(lo)+"/"+count(hi)+"/"+format(net, "+d")
            names = [label(lhs), label(rhs)]
            rows.append(names+[one(m) for m in ("delete", "insert", "drop6", "sentence_miss",
                                                 "clause_miss", "failed")])
            facts.append(names+[one(t+"_miss") for t in KEYS])
    table(out, ["本版", "对照", "删除", "插入", "长删", "整句漏", "分句漏", "失败"], rows)
    table(out, ["本版", "对照", "否定漏", "改口漏", "约数漏", "数字漏", "带单位漏"], facts)


def timing(out, s, mode, tags):
    z = s["timing"]
    rows = []
    out.append("### 耗时（秒）")
    if mode == "batch":
        out.append("按推理批次统计，计时不按批内条数均摊。每批可能含多条。")
        for k in tags:
            a = z["batch"][k]
            if not a["available"]:
                rows.append([label(k)]+[UNKNOWN]*7)
                continue
            w = a["wall_seconds"]
            rows.append([label(k), count(a["groups"]), fmt(a["total_group_wall"]),
                         *[fmt(w[t]) for t in ("p50", "p95", "p99", "max")],
                         count(len(a["slow_ge_5s"]))])
        table(out, ["版本", "批数", "总墙时", "P50", "P95", "P99", "最长", "≥5 秒批数"], rows)
    else:
        out.append("有计时的单次整请求，含过程内复查与异常。没有冷启动、外部排队、监督进程和独立首轮耗时。"
                   "抽样较小，P99 接近最慢几条，不能当作线上等待概率。")
        for k in tags:
            a = z["single"][k]["all"]
            x = a["seconds"]
            drift = s["single"]["versus_own_batch"][k]
            rows.append([label(k), frac(a["measured"], a["n"]),
                         *[fmt(x[t]) for t in ("p50", "p90", "p95", "p99", "max")],
                         pair(a["ge_seconds"], "2 5 10 20 30 60"),
                         pair(drift, "changed status_changed mark_changed")])
        table(out, ["版本", "已计时/条", "P50", "P90", "P95", "P99", "最长",
                    "≥2/5/10/20/30/60", "相对同批变文/状态/标疑"], rows)


def case_table(out, s, c, mode, tags):
    # The time of any request not in slices.cases cannot be reconstructed from marginal distributions.
    batch = mode == "batch"
    cases = {v["alias"]: v for v in s["cases"]}
    check(len(cases) == len(s["cases"]))
    anomalies = c["anomalies"][mode]
    keep = {alias for alias, x in cases.items() if any(r.startswith(mode+"_") for r in x["reasons"])}
    keep.update(ident for k in tags for ident in anomalies[k])
    if batch:
        out.append("### 异常录音与慢批")
        out.append("各格为同一条所在批的墙时和该条最终状态。同批时间会重复出现。"
                   "包括每批至少 5 秒的全部成员，不将慢批直接认作单条慢例。")
    else:
        out.append("### 最慢前十二并集和异常单条")
        out.append("合并每版有计时的最慢十二、至少 2 秒、计时缺失及异常项。各格为同一录音的请求墙时和状态。")
        for k in tags:
            slow = {x["alias"] for x in s["timing"]["single_anomalies"][k]}
            check(slow <= keep and slow <= cases.keys(), "单条异常未成对")
    out.append("补入完整性复算的异常、静音段及多段项。若只有后者记载编号，原表未保留该条耗时、状态或来源，按未知处理。仅列可观察到的事件。")
    if not keep:
        out.append("按以上条件未筛出记录。")
        return
    elapsed = "group_wall" if batch else "elapsed"
    def key(a):
        records = cases.get(a, {}).get("models", {}).values()
        values = [z[elapsed] for z in records if z[elapsed] is not None]
        return (-max(values, default=-1), a)
    grid, details = [], []
    for alias in sorted(keep, key=key):
        x = cases.get(alias)
        info = [source(x["source"]), fmt(x["sec"])] if x else [UNKNOWN, UNKNOWN]
        row = [fingerprint(alias, 16), *info]
        for k in tags:
            z = x["models"][k] if x else None
            st = z[mode+"_status"] if z else None
            row.append(fmt(z[elapsed]) + " " + STATUS[st] if st is not None else UNKNOWN)
            notes, unit = [], []
            if z:
                notes.extend(TRACE[r[len(mode)+1:]] for r in z["reasons"] if r.startswith(mode+"_"))
            notes.extend(DETAIL[t] for t in anomalies[k].get(alias, []) if t != "incomplete_or_no_body")
            if not notes:
                continue
            trace = z[mode+"_trace"] if z else None
            if trace:
                for i, u in enumerate(trace["units"], 1):
                    name = STATUS.get(u["first_status"], UNKNOWN)
                    end = STATUS[u["final_status"]]
                    if (u["first_status"] == "ok" and u["final_status"] == "ok"
                            and not u["check_incomplete"] and not u["retried"]):
                        continue
                    retry = u.get("retry_status")
                    middle = "→("+"/".join(STATUS[r] for r in retry)+")" if retry else ""
                    unit.append(str(i)+"·"+name+middle+"→"+end)
            details.append([alias, label(k), "、".join(dict.fromkeys(notes)),
                            "，".join(unit) or ("无另列片段" if trace else UNKNOWN)])
        grid.append(row)
    table(out, ["匿名号", "来源", "音长秒", *map(label, tags)], grid)
    out.append("片段轨迹按片段序号列出首轮、重试各部分（如有）与最终状态。"
               "已知的正常片段省略，未记录的首轮状态按未知处理。")
    table(out, ["匿名号", "版本", "触发原因", "片段轨迹"], details)


def ci(out, u):
    out.append("## 最终确认的批量配对区间")
    if not u:
        out.append("未提供区间摘要。")
        return
    q = u["scopes"]["lock"]
    out.append("冻结候选减对照的比率差，单位为百分点。"
               "分层配对重抽 "+count(u["resampling"]["replicates"])+" 次。"
               "主自动比较为全体对 V5.1 的删除率差、同稿聚类列。说话人未知时各自作独立行。"
               "其余列为敏感性或探索性结果。未知不表示零。")
    def interval(a):
        if a is None:
            return UNKNOWN
        check(len(a) == 2)
        return " 至 ".join(fmt(x*100) for x in a)
    rows = []
    for tag in ("v51", "r02", "base"):
        p = q["paired"]["new_minus_"+tag]
        for f, title in (("del", "删字"), ("ins", "插入"), ("cer", "总字差"), ("drop6", "长删"),
                         ("sentence", "整句"), ("neg", "否定"), ("correction", "改口"),
                         ("approx", "约数"), ("number", "数字"), ("fact", "数值与单位")):
            a = p[f]
            w = a["ci95"]
            rows.append([label(tag), title, count(a["denominator"]),
                         pair(a, "lower_rows higher_rows"), fmt(100*a["delta"]) if a["delta"] is not None else UNKNOWN,
                         interval(w.get("text")), interval(w.get("speaker_plus_unknown_rows", w.get("speaker")))])
    table(out, ["对照", "指标", "分母", "减少/增加条", "差值", "同稿 95%", "说话人 95%"], rows)


def render(s, c, u, hashes, scope):
    tags = s["inputs"]["tags"]
    out = ["# R03　"+("选型验证" if scope == "dev2" else "冻结留出确认")+"自动对照表", "",
           "以参考稿作字面核查。口语改述、残稿和字幕错位均可能改变计数。"
           "没有据此裁定实际说出的意思、否定范围或数字归属。历史版本是否见过样本未知。"
           "同流程对照使用与候选一致的推理保护。", "",
           "长删为连续删除至少六字的录音数 / 参考至少六字的录音数。"
           "整句与分句为至少分成两段时，规范长度不少于四字且删去至少八成字的段数 / 符合长度条件的段数。"
           "复读、空答、失败、超时和标疑按录音计，状态超时已计入状态失败。"
           "五项关键事件分别按**漏项 / 稿中事件 / 多出**计，零分母只看计数。"
           "关键事件相互重叠，不相加。批量和单条会用到相同录音。"]
    for mode in MODES:
        out.extend(["", "## " + ("批量全体" if mode == "batch" else "抽样单请求"), ""])
        scores(out, s, c, mode, tags)
        differences(out, s[mode], tags)
        timing(out, s, mode, tags)
        case_table(out, s, c, mode, tags)
    if scope == "lock":
        ci(out, u)
    out.extend(["", "## SHA-256 核对", "",
                "本机核对摘要及相互引用。逐条预测仅在远端。确认集区间按 F1 实际训练同稿标志统一配对，分层表的原始 seen 则按训练全表同稿。r3_bridge.py 在远端逐行核对唯一改动是 seen，每版 8 条，其他字段全等。"])
    table(out, ["对象", "SHA-256"], [[k, fingerprint(v)] for k, v in sorted(hashes.items())])
    return "\n".join(out)


def generate(scope, pins):
    folder = HOME/"06_实验记录"/"R03"/("blind_"+scope)
    root = HOME/"07_评估报告"/"R03"
    check(folder.resolve() == folder and root.resolve() == root and root.is_dir(), "项目目录不符")
    names = ["slices", "receipts", "report", "complete"]
    if scope == "lock" and (folder/"uncertainty_summary.json").exists():
        names.extend(["uncertainty_summary","audited_binding","exposures"])
    raw = {}
    for k in names:
        p = folder/(k+".json")
        check(p.resolve() == p and p.is_file(), k+" 文件缺失或指向其他位置")
        raw[k] = p.read_bytes()
    doc = render(*verified(raw, scope, {"dev2": 1428, "lock": 4284}[scope], pins), scope)
    data = doc.encode("utf-8")
    target = root/(scope+"自动表.md")
    check(target.resolve() == target, "输出位置不符")
    if target.exists():
        check(target.read_bytes() == data, "已有异版表，拒绝覆盖")
    else:
        with target.open("xb") as fp:
            fp.write(data)
    print(target.name, len(data), sha(data))


def synthetic(scope):
    import io
    import r3_slices3 as sl
    import r3_uncertainty as uq
    import r3_complete2 as cp
    mem = {}
    class Blob(type(Path())):
        def open(self, mode, **kw):
            check(mode == "rb")
            return io.BytesIO(mem[str(self)])
    n = 42
    meta, parts, rows = uq.synthetic(n)
    tags = sorted(CLASSIC | ({"new"} if scope == "lock" else {"F2", "EC0", "E3"}))
    h = sha(b"synthetic")
    paths = {m: {} for m in MODES}
    c = dict(batch={}, single={}, scope=scope, script=sha((HERE/"r3_complete2.py").read_bytes()),
             freeze=h, judged=h, anomalies={m: {} for m in MODES})
    rec = {}
    for mode in MODES:
        for tag in tags:
            pred, flags = [], {}
            for i in range(1, 1+(n if mode == "batch" else 21)):
                ident = "validation-"+str(i)
                row = dict(rows[tag if tag in uq.TAGS else "new"][ident])
                row.update(mode=mode, in_source_train=False,
                           elapsed=(None if mode == "batch" else i/10),
                           group_size=1, group_first=ident, group_wall=6.5 if i == 13 else .38)
                p = dict(hyp=row["hyp"], status=row["status"], trace_complete=True)
                if i == 2:
                    p.update(first_stop="cap", retry_status=["ok", "ok"], recovered=True)
                if i == 3:
                    p.update(status="partial", check_incomplete=True, check_status=["ok", "timeout"])
                if i == 4:
                    p.update(first_stop="repeat", status="repeat", retry_status=["timeout", "ok"])
                if i == 5:
                    p.update(check_incomplete=True)
                if i == 6:
                    p.update(hyp="", empty=True)
                if i == 7:
                    p.pop("trace_complete")
                row.update(status=p["status"], hyp=p["hyp"], pieces=[p], secret="NEVER_PRINT")
                cp.update(flags, row, mode)
                pred.append(cp.packed(row))
                if mode == "batch" and tag in uq.TAGS:
                    rows[tag][ident] = row
            name = tag+"_"+mode
            mem[name] = b"\n".join(pred)
            paths[mode][tag] = Blob(name)
            rec[name] = dict(freeze=h, identity=sha(tag.encode()), n=len(pred), mode=mode, sha256=sha(mem[name]))
            c[mode][tag] = dict(counts=cp.summarize(flags))
            c["anomalies"][mode][tag] = {k: sorted(v & cp.DETAIL) for k, v in flags.items() if v & cp.DETAIL}
    s = sl.report(paths["batch"], paths["single"])
    raw = dict(slices=cp.packed(s), receipts=cp.packed(rec))
    p = dict(scope=scope, freeze=h, outputs=sha(raw["receipts"]), slices=sha(raw["slices"]))
    if scope == "lock":
        summary, _ = uq.analyze(meta, parts, rows, reps=24)
        summary["binding"] = dict(scope=scope, freeze_sha256=h, models={k: sha(k.encode()) for k in uq.TAGS},
                                  script_sha256=sha((HERE/"r3_uncertainty.py").read_bytes()),
                                  predictions_sha256={k: rec[k+"_batch"]["sha256"] for k in uq.TAGS})
        summary["tables_sha256"] = h
        raw["uncertainty_summary"] = cp.packed(summary)
        p.update(uncertainty=sha(raw["uncertainty_summary"]), tables=h)
    raw["report"] = cp.packed(p)
    c.update(report=sha(raw["report"]), outputs=p["outputs"])
    raw["complete"] = cp.packed(c)
    pins = {"report": sha(raw["report"]), "complete": sha(raw["complete"]), "freeze": h}
    doc = render(*verified(raw, scope, n, pins), scope)
    check(all(v not in doc for v in ("NEVER_PRINT", "validation-", "今天开会", "听不清", "gen_A")))
    check(all(v in doc for v in ("部分", "复核超时", "重试超时", "状态外未完整", "重试恢复", "未知",
                                  "最慢十二", "P99", "6.500", "1.000", "2.100", sl.m.alias("validation-6"))))
    check(("| "+sl.m.alias("validation-6")+" | 未知 | 未知 | 未知 |") in doc)
    check("同一录音的变化方向" in doc)
    if scope == "lock":
        check("同稿 95%" in doc)
        check("未提供区间" in render(*verified({k: v for k, v in raw.items() if k != "uncertainty_summary"},
                                              scope, n, pins), scope))
    for key in raw:
        try:
            verified({**raw, key: raw[key]+b" "}, scope, n, pins)
        except ValueError:
            continue
        raise ValueError("hash mismatch accepted")
    bad = json.loads(raw["complete"])
    bad["batch"]["base"]["counts"]["incomplete"] += 1
    try:
        verified({**raw, "complete": cp.packed(bad)}, scope, n, {})
    except ValueError:
        pass
    else:
        raise ValueError("inconsistent completion counts accepted")
    print("[PASS] synthetic", scope, len(tags), "versions", n, "batch", 21, "single", len(doc), "chars")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scope", nargs="?", choices=["dev2", "lock"])
    ap.add_argument("--self-test", action="store_true")
    for name in ("freeze", "report", "complete"):
        ap.add_argument("--"+name+"-sha256", dest=name)
    o = ap.parse_args()
    if o.self_test and o.scope is None:
        synthetic("dev2")
        synthetic("lock")
    elif o.scope and not o.self_test:
        generate(o.scope, {k: getattr(o, k) for k in ("report", "complete", "freeze")})
    else:
        ap.error("choose --self-test alone or one scope")


if __name__ == "__main__":
    main()
