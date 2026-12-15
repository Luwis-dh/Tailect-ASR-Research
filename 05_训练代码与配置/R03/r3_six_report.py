"""Offline audit of the two pinned, anonymized R03 timing logs. No inference."""
import hashlib
import json
import math
from pathlib import Path
import random
import re

if not __debug__:
    raise RuntimeError("Run without -O")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "06_实验记录" / "R03"
TARGET = ROOT / "07_评估报告" / "R03" / "六版同卡异常等待.md"
N = 487
KEYS = "errors delete insert drop6 neg_miss number_miss correction_miss failed echo blank".split()
FIELDS = set("alias slot source duration seconds mib status first_stop recovered check_incomplete retry_status counts".split())
PINS = {
    "Six1.json": "fcbd4b31fff7a9fa8db250c9e55a3dc807f6ab4bd42490cd8a8d3e034a90c382",
    "Six1_numeric.jsonl": "f659119897c0d65b49be5bafe2104297b85276e989e39b8b9f25e8e1a95e6a1f",
    "Single1.json": "03f0fe5ae5791592fe9e8d775349404bf1ed406db9489bdafc6d24d485b77f4b",
    "Single1_numeric.jsonl": "6b972b34396ffb6620a99f08a921cedb9c2e32299fa725147c31ec4a60e065e8",
}
LABEL = {"v51": "V5.1 原流程", "vcontrol": "V5.1 同权重保护", "base": "千问基座",
         "E3": "E3", "EC0": "EC0", "F1": "F1"}
METRICS = {"median": .5, "p95": .95, "p99": .99, "maximum": 1}


def verified(name):
    raw = (DATA / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PINS[name], name
    return raw


def unique(pairs):
    d = dict(pairs)
    assert len(pairs) == len(d), "Duplicate JSON key"
    return d


def identity(r):
    return r["alias"], r["source"], r["duration"]


def summarize(pop):
    slow = sorted(pop, key=lambda x: -x["seconds"])
    times = [x["seconds"] for x in pop]
    return {
        "n": len(pop),
        **{k: sorted(times)[math.ceil(len(pop) * q) - 1] for k, q in METRICS.items()},
        "sum_seconds": math.fsum(times),
        "over5": sum(t >= 5 for t in times),
        "max_resident_peak": max(r["mib"] for r in pop),
        "first_stop": sum(bool(r["first_stop"]) for r in pop),
        "retried": sum(bool(r["retry_status"]) for r in pop),
        "recovered": sum(r["recovered"] for r in pop),
        "check_incomplete": sum(r["check_incomplete"] for r in pop),
        "selected": [r for i, r in enumerate(slow)
                     if i < 10 or r["seconds"] >= 5 or r["status"] != "ok"
                     or r["first_stop"] or r["check_incomplete"]],
        "counts": {k: sum(r["counts"][k] for r in pop) for k in KEYS},
    }


def audit(stem, order, reference):
    info = json.loads(verified(stem + ".json"), object_pairs_hook=unique)
    name = stem + "_numeric.jsonl"
    raw = verified(name)
    assert info["data"] == hashlib.sha256(raw).hexdigest()
    assert info["interruptions"] == [] and list(info["systems"]) == order
    rows = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
    assert len(rows) == N
    seen = set()
    for i, row in enumerate(rows):
        j = i % len(order)
        assert list(row) == order[j:] + order[:j], (stem, i + 1)
        assert len({identity(r) for r in row.values()}) == 1, (stem, i + 1)
        alias = row["F1"]["alias"]
        assert re.fullmatch("[0-9a-f]{16}", alias) and alias not in seen
        seen.add(alias)
        for h, r in enumerate(row.values()):
            assert set(r) == FIELDS and type(r["slot"]) is int and r["slot"] == h
            assert all(math.isfinite(r[k]) and r[k] > 0 for k in ("duration", "seconds", "mib"))
            assert r["status"] in ("ok", "cap")
            assert set(r["counts"]) == set(KEYS)
            assert all(type(v) is int and v >= 0 for v in r["counts"].values())
            assert r["counts"]["failed"] == int(r["status"] != "ok")
            assert (r["first_stop"], r["retry_status"], r["recovered"]) in (
                (None, None, False), ("repeat", ["ok", "ok"], True))
            assert r["check_incomplete"] is False
    stats = {k: summarize([row[k] for row in rows]) for k in order}
    assert stats == info["systems"], stem
    assert info["paired"] == {k: {m: a[m] / stats[reference][m] for m in METRICS}
                              for k, a in stats.items()}
    return rows, stats, info


def event(r):
    return bool(r["seconds"] >= 2 or r["first_stop"] or r["retry_status"] or r["recovered"]
                or r["status"] != "ok" or r["counts"]["failed"] or r["check_incomplete"])


def flags(r):
    tags = []
    if r["seconds"] >= 5:
        tags.append("≥5 秒")
    elif r["seconds"] >= 2:
        tags.append("≥2 秒")
    if r["first_stop"]:
        tags.append("首停 repeat，重试 ok / ok，已恢复")
    if r["status"] != "ok":
        tags.append(r["status"] + "，未完成")
    if r["check_incomplete"]:
        tags.append("复核未完")
    return "，".join(tags)


def paired(diffs):
    return " / ".join(str(x) for x in (sum(d < 0 for d in diffs), sum(d == 0 for d in diffs),
                                       sum(d > 0 for d in diffs)))


def counts(r, names):
    return " / ".join(str(r["counts"][k]) for k in names.split())


def main():
    order = ["E3", "EC0", "F1", "v51", "base", "vcontrol"]
    random.Random(713079).shuffle(order)
    rows, stats, info = audit("Six1", order, "v51")
    prior, old, _ = audit("Single1", ["E3", "F2", "F1", "EC0", "E5"], "E3")
    assert all(identity(x["F1"]) == identity(y["F1"]) for x, y in zip(rows, prior))
    shared = ("E3", "EC0", "F1")
    for k in shared:
        assert [n for n, (x, y) in enumerate(zip(rows, prior), 1)
                if x[k]["counts"] != y[k]["counts"]] == [487]
    incidents = [n for n, row in enumerate(rows, 1) if any(map(event, row.values()))]
    assert incidents == [68, 358, 464, 486]
    assert rows[357]["v51"]["alias"] == "cced1c45579ec2fc"
    assert rows[463]["F1"]["alias"] == "d280f5e46c00ae02"
    all_runs = [r for row in rows for r in row.values()]
    ranks = {k: sorted(range(1, N + 1), key=lambda n: rows[n - 1][k]["seconds"]) for k in LABEL}
    lines = []
    add = lines.append

    def table(header, items):
        add("|" + header + "|")
        add("|" + "---|" * (header.count("|") + 1))
        for item in items:
            assert len(item) == header.count("|") + 1
            add("|" + "|".join(map(str, item)) + "|")
        add("")

    add("# 六版同卡异常等待\n")
    add("487 条开发录音各跑六版，共 2922 次单条调用。**唯一一次超过 5 秒的是 V5.1 原流程，第 358 行等了 11.967 秒，触顶未完成。** "
        "同权重加保护后，该条用 0.788 秒恢复。F1 用 0.3475 秒正常返回，但仍有 10 个编辑错误。"
        "这条开发样例不能认定为用户当时的请求。\n")
    add("## 同场等待时间\n")
    add("每版 487 次。按单条耗时从短到长排序，中位、P95、P99 分别取第 244、463、483 条。"
        "P99 是第五慢，无法单独反映一次极慢失败。保留全部失败和自动重试，按未舍入值判断阈值。括号内为数字文件行号。\n")
    table("版本|总秒|中位秒|P95 秒|P99 秒|最长秒|≥2 秒|≥5 秒|首停 / 重试 / 恢复|未完成 / 复核未完", (
        [LABEL[k], f"{a['sum_seconds']:.3f}",
         *[f"{a[m]:.4f}（{ranks[k][math.ceil(q * N) - 1]}）" for m, q in METRICS.items()],
         sum(row[k]["seconds"] >= 2 for row in rows), a["over5"],
         f"{a['first_stop']} / {a['retried']} / {a['recovered']}",
         f"{a['counts']['failed']} / {a['check_incomplete']}"] for k in LABEL for a in [stats[k]]))
    add(f"共 {sum(r['seconds'] >= 2 for r in all_runs)} 次 ≥2 秒，其中 {sum(r['seconds'] >= 5 for r in all_runs)} 次 ≥5 秒。"
        f"六版逐条计时相加 {math.fsum(r['seconds'] for r in all_runs):.3f} 秒，记录的会话用时 {info['session_s']:.3f} 秒。"
        "同卡六版同时驻留，逐条串行轮换，整体峰值分配 23592 MiB。该值不能用来估算单版部署显存。\n")
    add("## 全部等待异常及各版最慢样例\n")
    add("下表列出 ≥2 秒、首停、重试、恢复、未完成、复核未完的并集，并补上基座最慢的第 487 行。"
        "数值均为秒。≥5 秒同时计入 ≥2 秒。没有首停标记也可能最终触顶。\n")
    detail = []
    for n in sorted(set(incidents) | {idx[-1] for idx in ranks.values()}):
        row = rows[n - 1]
        a = row["F1"]
        notes = [f"{LABEL[k]} {flags(row[k])}" for k in LABEL if event(row[k])]
        slow = [LABEL[k] for k in LABEL if ranks[k][-1] == n]
        if slow:
            notes.append("、".join(slow) + " 最慢")
        detail.append([n, a["alias"], f"{a['duration']:.3f}",
                       *[f"{row[k]['seconds']:.4f}" for k in LABEL], "。".join(notes)])
    table("行|匿名编号|录音|原流程|保护|基座|E3|EC0|F1|记录", detail)
    add("### 两次重试的具体结果\n")
    table("行|版本|槽位|等待秒|最终状态|首停|重试|恢复|编辑 / 删 / 插|长删 / 疑似重复 / 否定漏记|失败", (
        [n, LABEL[k], r["slot"], f"{r['seconds']:.6f}", r["status"], r["first_stop"] or "无",
         " / ".join(r["retry_status"] or ["无"]), "是" if r["recovered"] else "否",
         counts(r, "errors delete insert"), counts(r, "drop6 echo neg_miss"), r["counts"]["failed"]]
        for n in (358, 464) for k in LABEL for r in [rows[n - 1][k]]))
    add("**第 358 行 cced1c45579ec2fc，录音 4.800 秒。** 原流程的 cap 属于最终失败，未记首停，"
        "不能由此断言具体词元数、复读过程或外层超时。保护版首停 repeat，两段重试均 ok，"
        "比原流程少等 11.178 秒，少 5 个编辑，长删与否定漏记均由 1 降至 0。"
        "基座及 F1 都比保护版快，分别多 3 个、2 个编辑。原流程和保护版的触发记录不能互相替代。\n")
    add("**第 464 行 d280f5e46c00ae02，录音 10.752 秒。** 保护版比原流程多等 0.438 秒，"
        "编辑从 23 降至 17，删除从 14 降至 8，长删标记消失，疑似重复仍在。"
        "基座有 30 个编辑。F1 最快，仍删 15，长删标记为 1。EC0 同时命中长删和疑似重复。"
        "恢复只描述执行状态，不能视作文本正确。\n")
    add("## 同场收益与代价\n")
    table("版本|编辑 / 删 / 插|长删|否定漏记|数字漏记|改口漏记|疑似重复|空白|失败", (
        [LABEL[k], counts(a, "errors delete insert"), *[a["counts"][f] for f in
         ("drop6", "neg_miss", "number_miss", "correction_miss", "echo", "blank", "failed")]]
        for k in LABEL for a in [stats[k]]))
    add("以下按同一行配对，差值为前者减后者，倍数为两个版本同一统计量之比。编辑相等不保证输出相同。\n")
    pairs = []
    for k, b in [("vcontrol", "v51"), ("F1", "v51"), ("F1", "vcontrol"), ("F1", "base"),
                 ("E3", "v51"), ("EC0", "v51"), ("base", "v51")]:
        x, y = stats[k], stats[b]
        pairs.append([f"{LABEL[k]} 对 {LABEL[b]}",
                      paired([r[k]["seconds"] - r[b]["seconds"] for r in rows]),
                      f"{x['sum_seconds'] - y['sum_seconds']:+.3f}",
                      f"{x['p99'] / y['p99']:.3f}", f"{x['maximum'] / y['maximum']:.3f}",
                      paired([r[k]["counts"]["errors"] - r[b]["counts"]["errors"] for r in rows]),
                      " / ".join(f"{x['counts'][f] - y['counts'][f]:+d}" for f in ("errors", "delete", "insert"))])
    table("配对|更快 / 同速 / 更慢|总秒差|P99 倍数|最长倍数|编辑少 / 相同 / 多|编辑 / 删 / 插差", pairs)
    add("同权重保护比原流程少等 52.377 秒，编辑少 32，数字漏记却多 1。第 472 行保护版从 2 错增至 8 错，"
        "耗时从 0.676 增至 1.043 秒。仅换流程就会改变等待和对稿结果，不能把 F1 相对原流程的全部收益归给训练。\n")
    add("F1 相对原流程中位耗时缩短，最长等待降至 2.230 秒，但 P99 增加约 19.7%。第 68、486 行 F1 均超过 2 秒，"
        "原流程都不到 1.4 秒。F1 相对同权重保护少 58 个编辑，删除却多 10，长删与改口漏记各多 1。"
        "第 38 行保护版 0 错，F1 有 11 错。第 411 行保护版 4 错，F1 有 14 错并命中改口漏记。"
        "第 81 行基座仅用 0.1025 秒即返回 ok，却为空白且有长删。\n")
    add("## 与前轮五版记录核对\n")
    add("Single1 与 Six1 的 487 行匿名编号、来源和录音时长逐行相同。两轮共有的三个版本，"
        "各自十项对稿计数只有第 487 行发生变化，录音长 26.820 秒。下表为该行和整轮对比。"
        "前轮五版整体峰值分配 19704 MiB。两轮不能合并为 974 条独立录音，也无法仅据此确定差异原因。\n")
    table("版本|整轮编辑 前→本|第 487 行等待秒 前→本|编辑 / 删 / 插 / 长删 前→本|整轮 P99 秒 前→本|整轮最长秒 前→本", (
        [k, f"{old[k]['counts']['errors']} → {stats[k]['counts']['errors']}",
         f"{prior[-1][k]['seconds']:.4f} → {rows[-1][k]['seconds']:.4f}",
         " → ".join(counts(a[-1][k], "errors delete insert drop6") for a in (prior, rows)),
         *[f"{old[k][m]:.4f} → {stats[k][m]:.4f}" for m in ("p99", "maximum")]] for k in shared))
    add("前轮第 464 行 EC0 也同时命中长删和疑似重复，F1 同样删 15。前轮 E5 在该行首停 repeat 后两段恢复，"
        "不能当作本轮保护版的第二次观测。\n")
    add("## 核验方法与逐行来源\n")
    add("数字文件从第 1 行计，行号与录音一一对应，槽位从 0 计。Six1 依据种子 713079 复算首行顺序为 "
        + "、".join(order) + "，之后每行左移一位。Single1 首行依次为 E3、F2、F1、EC0、E5，同样逐行轮换。"
        "每行所有版本的匿名编号、来源和时长一致，版名、顺序和槽位均核对通过，两轮各有 487 个唯一编号。"
        "核验原始文件字节的 SHA-256 与汇总 data 字段，逐项重算 systems、selected 和 paired，结果一致。"
        "未取得单独的登记清单，不能由数字行反向验证模型文件或权重身份。版本关系沿用实验标记。\n")
    add("下列行号对应各版本最慢十次，按耗时降序，方括号标出 P99。汇总 selected 另收录未进入前十的第 358 行保护版重试。\n")
    table("版本|从最慢到第十慢的 Six1 行号", (
        [LABEL[k], "、".join(f"[{n}]" if i == 4 else str(n) for i, n in enumerate(reversed(ranks[k][-10:])))]
        for k in LABEL))
    add("逐条来源为对应行的版本字段。v51 为原流程，vcontrol 为同权重保护，base 为千问基座。"
        "duration 为录音秒长，seconds 为调用耗时，slot 为轮换位置，mib 为当时进程分配峰值。"
        "status 与 counts.failed 记录最终状态和失败，first_stop、retry_status、recovered、check_incomplete "
        "分别表示首停、重试结果、恢复和复核未完。首停与重试按请求计，无法拆出各段净耗时。"
        "未完成包括非 ok 或失败标记，另列复核未完。两轮汇总 interruptions 均为空。\n")
    add("编辑、删除、插入依次取 counts.errors、delete、insert。其余计数取 drop6、neg_miss、number_miss、"
        "correction_miss、echo、blank。各标记可能重叠，不能相加当作总错。没有参考字数分母，不能从这些计数得到字错率。"
        "echo 是额外重复的文本规则提示，未作听觉裁决。这里仅比较同一批开发样例的单轮观测，不能估算线上故障率、并发或冷启动时延。\n")
    add("[计时实现](../../05_训练代码与配置/R03/r3_six.py) 第 16–31、65–92 行显示，加载与预热分开，"
        "调用计入本地读音频、推理及内部复听，返回前同步，外层设 20 秒闹钟，打分、落盘不在单次计时内。"
        "第 32–44 行定义分位与选例。[前轮说明](异常等待.md) · [本报告生成脚本](../../05_训练代码与配置/R03/r3_six_report.py)\n")
    table("原始记录|SHA-256", ([f"[{name}](../../06_实验记录/R03/{name})", sha] for name, sha in PINS.items()))
    TARGET.write_bytes(("\n".join(lines).rstrip() + "\n").encode("utf-8"))
    print(f"Verified Six1 and Single1, {len(all_runs)} calls in Six1, event lines {incidents}. Wrote {TARGET.name}")


if __name__ == "__main__":
    main()
