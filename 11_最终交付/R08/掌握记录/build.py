"""生成独立的天台话词条快照。只取列在此处的旧表字段和手动指定的逐词合计。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DELIVERY = HERE.parent.parent
METHODS = ("V51", "R06", "R07", "R08", "sound")
HISTORICAL = ("V51", "R06", "R07", "only64")
KINDS = {"vocabulary": "词题", "word": "单字题", "sentence": "整句题"}
R04 = "R04/词证/语保逐条证据.csv"
R04_INDEX = "R04/词证/词汇索引.csv"
R06 = "R06/实测/coverage.csv"
R07 = "R07/实测/出厂64词.csv"
R07_COLD = "R07/实测/冷启动与旧题14词.csv"
CONTACT = "R08/meaning/词项接触与证据.csv"
R06_AREAS = {"lock": "旧挑战", "transfer": "换录音", "general": "通用"}
R07_AREAS = {"新句": "新句", "干扰定向": "定向干扰", "旧句": "旧句", "旧两词专项": "两词专项"}
MEAN_COUNTS = {
    "all": "全部判据", "pos": "预听正向", "near": "预听近音正向", "unmatched": "其中训练未匹配声标",
    "unknown": "其中声标不明", "foil": "预听反例", "nearFoil": "预听近音反例", "shared": "预听跨义",
    "pending": "全部待核",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def compact(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha_value(value):
    return digest(compact(value).encode("utf-8"))


def selected(path, columns, n, manifest):
    """提取指定旧表的非预测字段。指纹只覆盖列清单及其投影。"""
    with (DELIVERY / path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        names = next(reader)
        require(len(set(names)) == len(names) and set(columns) <= set(names), f"{path} 的字段发生变化")
        positions = [names.index(c) for c in columns]
        out = []
        for i, raw in enumerate(reader, start=2):
            require(len(raw) == len(names), f"{path} 第 {i} 行列数有误")
            out.append({k: raw[j] for k, j in zip(columns, positions)})
    require(len(out) == n, f"{path} 条数发生变化，按原版内容复核后再继续")
    manifest[path] = dict(rows=n, fields=columns, projection_sha256=sha_value(out))
    return out


def integer(n, where):
    require(type(n) is int and n >= 0, f"{where} 应为非负整数")
    return n


def number(s):
    return int(s) if s != "" else None


def split(text, sep="、"):
    return [i.strip() for i in text.split(sep) if i.strip()]


def fractions(row, names):
    """历史计分采用各自原口径，同组各方法分母须一致。"""
    out = {}
    for method, key in names.items():
        raw = row[key]
        if not raw:
            continue
        require(re.fullmatch(r"\d+/\d+", raw), f"历史分数格式有误 {key}")
        hit, n = map(int, raw.split("/"))
        require(hit <= n and n == out.get("n", n), f"历史分数分母不一致 {key}")
        out.update({"n": n, method: hit})
    return out


def historical():
    sources = {}
    terms = {}
    locators = defaultdict(list)
    copies = set()

    def entry(word):
        require(bool(word), "旧表出现空题面")
        return terms.setdefault(word, {"word": word})

    def match(word, ident, kind):
        require(any(i["kind"] == kind and (i.get("id") == ident or
                    ("-" not in ident and i.get("id", "").endswith("-" + ident)))
                    for i in terms[word].get("survey", [])), f"登记题面或类别不吻合 {word}")

    cols = "类别 音频索引 原题面 规范稿 调查题号候选 题面语境候选 增益副本对应 风险 F1本阶段调度次数 F1训练同稿数 F1训练长稿包含数".split()
    survey = selected(R04, cols, 2170, sources)
    ids = {}
    for raw in survey:
        word = raw["规范稿"]
        kind = KINDS[raw["类别"]]
        record = {"kind": kind, "title": raw["原题面"]}
        ident = raw["音频索引"]
        if "旧测仅库存" in raw["风险"]:
            record.update(inventory=True)
        else:
            require(re.fullmatch(r"(?:train|validation)-\d+", ident) and ident not in ids, "题面来源编号异常")
            record.update(id=ident, candidate=raw["调查题号候选"], cue=raw["题面语境候选"], risk=raw["风险"],
                          scheduled=number(raw["F1本阶段调度次数"]), exact=number(raw["F1训练同稿数"]),
                          contains=number(raw["F1训练长稿包含数"]))
            if raw["增益副本对应"]:
                record["copy"] = raw["增益副本对应"]
                copies.add(tuple(sorted((ident, record["copy"]))))
            ids[ident] = (word, kind, record)
        entry(word).setdefault("survey", []).append(record)
        locators[kind].append(word)
    for a, b in copies:
        require(a in ids and b in ids and ids[a][:2] == ids[b][:2] and
                ids[a][2]["copy"] == b and ids[b][2]["copy"] == a, "增益副本对应关系异常")
    require(len(copies) == 11 and len(ids) == 2055, "旧调查库存或副本数量变化")
    index = selected(R04_INDEX, ["规范稿"], 1135, sources)
    require({r["规范稿"] for r in index} == set(locators["词题"]), "词汇索引遗漏题面")
    counts = {k: len(set(v)) for k, v in locators.items()}
    require(counts == {"词题": 1135, "单字题": 976, "整句题": 48}, "题面合并计数异常")

    cols = "普通话题面 语保登记编号 本轮单例 重点词 追踪121 同义验收候选 文字子串接触 其他同义接触线索".split()
    cols += [area + "_" + m for area in R06_AREAS for m in ("V51", "R06")]
    for r in selected(R06, cols, 144, sources):
        word = r["普通话题面"]
        term = entry(word)
        require("r06" not in term, "R06 题面重复")
        if r["语保登记编号"]:
            match(word, r["语保登记编号"], "词题")
        term["r06"] = {
            "labels": [k for k in ("本轮单例", "重点词", "追踪121") if r[k] == "1"],
            "aliases": split(r["同义验收候选"], "|"), "enroll": r["语保登记编号"],
            "contact": number(r["文字子串接触"]), "hints": number(r["其他同义接触线索"]),
        }
        for area, label in R06_AREAS.items():
            score = fractions(r, {m: area + "_" + m for m in ("V51", "R06")})
            if score:
                term.setdefault("history", []).append(dict(stage="R06", panel=label, unit="旧表口径", **score))

    cols = "登记写法 原声编号 同义候选 新句_额外词 干扰_额外词 旧句_额外词".split()
    cols += [area + "_" + m for area in R07_AREAS for m in ("V51", "R06", "R07")
             if not (m == "R06" and area == "旧两词专项")]
    for r in selected(R07, cols, 64, sources):
        word = r["登记写法"]
        term = entry(word)
        require("r07" not in term, "出厂词重复")
        match(word, r["原声编号"], "词题")
        term["r07"] = dict(group="出厂", enroll=r["原声编号"], aliases=split(r["同义候选"], "|"))
        for area, label in R07_AREAS.items():
            score = fractions(r, {m: area + "_" + m for m in ("V51", "R06", "R07") if area + "_" + m in r})
            unit = {"干扰定向": "误写指定词", "旧两词专项": "两词旧题"}.get(area, "扩展匹配")
            extra_key = ("干扰" if area == "干扰定向" else area) + "_额外词"
            if extra_key in r:
                score["extra"] = {"R07": number(r[extra_key])}
            if score:
                term.setdefault("history", []).append(dict(stage="R07", panel=label, unit=unit, **score))
    cols = "登记写法 分组 V51_字面 V51_其他句多写 only64_字面 only64_其他句多写 R07_字面 R07_其他句多写".split()
    for r in selected(R07_COLD, cols, 14, sources):
        word = r["登记写法"]
        term = entry(word)
        require("r07" not in term, "增补的 R07 词与出厂词重复")
        label = {"cold": "新增", "coldold": "旧题回顾"}[r["分组"]]
        term["r07"] = dict(group=label, aliases=[])
        methods = ("V51", "R07", "only64")
        score = fractions(r, {m: m + "_字面" for m in methods})
        score["extra"] = {m: number(r[m + "_其他句多写"]) for m in methods}
        term.setdefault("history", []).append(dict(stage="R07", panel=label, unit="字面", **score))

    cols = "词项 示范类型 原音编号 同PCM训练编号 同全文训练编号 说明 预听近音正向编号 本机试听编号".split() + list(MEAN_COUNTS.values())
    for r in selected(CONTACT, cols, 87, sources):
        word = r["词项"]
        term = entry(word)
        require("meaning" not in term, "音义旧审重复")
        if r["原音编号"]:
            match(word, r["原音编号"], "词题")
        if r["示范类型"] == "出厂":
            require(term.get("r07", {}).get("group") == "出厂", "出厂词表有变化")
        m = {k: int(r[v]) for k, v in MEAN_COUNTS.items()}
        m.update(role=r["示范类型"], enroll=r["原音编号"], pcm=split(r["同PCM训练编号"]),
                 text=split(r["同全文训练编号"]), note=r["说明"], nearCodes=split(r["预听近音正向编号"]),
                 listen=split(r["本机试听编号"]))
        require(m["near"] == len(m["nearCodes"]) <= m["pos"] <= m["all"] and m["nearFoil"] <= m["foil"],
                "预听判据数量不一致")
        term["meaning"] = m
    require(len(terms) == 1955, "历史题面并集变化")
    return terms, sources


def unique_keys(pairs):
    obj = {}
    for name, value in pairs:
        require(name not in obj, "JSON 有重复字段")
        obj[name] = value
    return obj


def line(value, where, maxlen, optional=False):
    if optional and value is None:
        return ""
    require(isinstance(value, str) and len(value) <= maxlen and (optional or value.strip()) and
            value.strip() == value and not re.search(r"[\x00-\x1f\x7f]", value), f"{where} 须为单行文字，最多 {maxlen} 字")
    return value


def summary_row(row, where):
    keys = {"word", "panel", "bank", "support", "n", "total", "strata", "evidence", "note", *METHODS}
    require(type(row) is dict and not set(row) - keys, where + " 含未约定字段，只接收逐词合计")
    for key, limit in (("word", 80), ("panel", 80), ("support", 80)):
        line(row.get(key), where + " " + key, limit)
    row.setdefault("bank", "new")
    require(row["bank"] in ("new", "factory"), where + " bank 仅接受 new 或 factory")
    require(not re.search(r"phone|电话|通话", row["panel"], re.I), where + " 不接收电话分组")
    for key in ("note", "evidence"):
        line(row.get(key), where + " " + key, 1000, True)
    n, total = integer(row.get("n"), where + " n"), row.get("total")
    if total is not None:
        require(n <= integer(total, where + " total"), where + " 正例超过录音总数")
    for m in METHODS:
        cell = row.get(m)
        if cell is None:
            continue
        require(type(cell) is dict and set(cell) <= {"hit", "fp"}, where + " 方法只收 hit 和 fp")
        if cell.get("hit") is not None:
            require(integer(cell["hit"], where + " " + m + " hit") <= n, where + " 命中超过正例")
        if cell.get("fp") is not None:
            fp = integer(cell["fp"], where + " " + m + " fp")
            require(total is None or fp <= total - n, where + " 误报超过负例")
    strata = row.get("strata")
    if strata is None:
        return row
    require(type(strata) is dict, where + " strata 应为对象")
    for tag, sub in strata.items():
        line(tag, where + " 分层名称", 100)
        require(tag != "全部", where + " 分层名称不能与总计重复")
        require(not re.search(r"phone|电话|通话", tag, re.I), where + " 不接收电话分组")
        if sub is None:
            continue
        require(type(sub) is dict and set(sub) <= {"n", *METHODS}, where + " 分层只收正例数和各方法命中数")
        size = integer(sub.get("n"), where + " 分层 n")
        require(size <= n, where + " 分层正例超过总正例")
        for m in METHODS:
            if sub.get(m) is None:
                continue
            hits = integer(sub[m], where + " 分层 " + m)
            full = (row.get(m) or {}).get("hit")
            require(hits <= size and (full is None or 0 <= full - hits <= n - size),
                    where + " 分层命中与总数不相容")
    return row


def read_extra(path):
    require(path.suffix.lower() == ".json", "增量文件请使用 JSON")
    raw = path.read_bytes()
    obj = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys)
    require(type(obj) is dict and set(obj) == {"schema", "rows"} and obj["schema"] == "r08.words.1",
            "不支持的正式增量格式，请勿在此处传入个人核查记录")
    require(isinstance(obj["rows"], list) and obj["rows"], "正式增量中没有记录")
    return [summary_row(row, f"增量第 {i + 1} 项") for i, row in enumerate(obj["rows"])], digest(raw)


def assemble(extra):
    terms, sources = historical()
    inputs, seen = [], set()
    for path in extra:
        rows, sha = read_extra(path)
        inputs.append({"rows": len(rows), "sha256": sha})
        for row in rows:
            key = (row["panel"], row["bank"], row["word"])
            require(key not in seen, f"增量出现重复的分组、词库与词形组合，共读到 {len(seen)} 个不同组合")
            seen.add(key)
            terms.setdefault(row["word"], {"word": row["word"]}).setdefault("tests", []).append(row)
    for term in terms.values():
        if "tests" in term:
            term["tests"].sort(key=lambda r: (r["panel"], r["bank"]))
    unique = sorted(terms.values(), key=lambda x: x["word"])
    obs = [o for t in unique for o in t.get("survey", [])]
    overview = {
        "headingCount": len(unique),
        "surveyRows": len(obs),
        "inventoryRows": sum(bool(o.get("inventory")) for o in obs),
        "copyPairs": sum(bool(o.get("copy")) for o in obs) // 2,
        "vocabulary": sum(any(o["kind"] == "词题" for o in t.get("survey", [])) for t in unique),
        "characters": sum(any(o["kind"] == "单字题" for o in t.get("survey", [])) for t in unique),
        "sentences": sum(any(o["kind"] == "整句题" for o in t.get("survey", [])) for t in unique),
        "reviewedWords": sum("meaning" in t for t in unique),
        "listenableWords": sum(bool(t.get("meaning", {}).get("listen")) for t in unique),
        "evaluatedWords": sum("tests" in t for t in unique),
        "newWords": sum(any(r["bank"] == "new" for r in t.get("tests", [])) for t in unique),
        "panelRows": len(seen),
    }
    data = {"schema": "r08.ledger.1", "counts": overview, "terms": unique}
    return data, {"history": sources, "increments": inputs}


def csv_file(headers, rows):
    def safe(x):
        if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + x
        return x
    s = io.StringIO(newline="")
    w = csv.writer(s, lineterminator="\r\n")
    w.writerow(headers)
    for cells in rows:
        require(len(cells) == len(headers), "输出列数不符")
        w.writerow([safe(x) for x in cells])
    return s.getvalue().encode("utf-8-sig")


def table_files(data):
    catalog, survey, old, fresh = [], [], [], []
    for term in data["terms"]:
        word = term["word"]
        l04 = term.get("survey", [])
        r6, r7, meaning = (term.get(key, {}) for key in ("r06", "r07", "meaning"))
        aliases = list(dict.fromkeys(r6.get("aliases", []) + r7.get("aliases", [])))
        panels = term.get("tests", [])
        catalog.append([
            word, "、".join(dict.fromkeys(o["kind"] for o in l04)), len(l04),
            sum(bool(o.get("inventory")) for o in l04), sum(bool(o.get("copy")) for o in l04) // 2,
            "、".join(o["id"] for o in l04 if "id" in o),
            "、".join(r6.get("labels", [])), r6.get("enroll"), r6.get("contact"), r6.get("hints"),
            r7.get("group"), r7.get("enroll"), "、".join(aliases),
            meaning.get("role"), meaning.get("enroll"), "、".join(meaning.get("pcm", [])),
            "、".join(meaning.get("text", [])), *[meaning.get(k) for k in MEAN_COUNTS],
            "、".join(meaning.get("nearCodes", [])), "、".join(meaning.get("listen", [])),
            meaning.get("note"), len(panels), "、".join(p["panel"] + " / " + p["bank"] for p in panels),
        ])
        for o in l04:
            survey.append([word, o["kind"], o["title"], int(o.get("inventory", False)), o.get("id"),
                           o.get("copy"), o.get("candidate"), o.get("cue"), o.get("risk"),
                           o.get("scheduled"), o.get("exact"), o.get("contains")])
        for s in term.get("history", []):
            old.append([word, s["stage"], s["panel"], s["unit"], s.get("n"), *[s.get(m) for m in HISTORICAL],
                        *[s.get("extra", {}).get(m) for m in HISTORICAL]])
        for r in panels:
            start = [word, r["panel"], r["bank"], r["support"]]
            end = [r.get("evidence"), r.get("note")]
            values = [(r.get(m) or {}).get(k) for m in METHODS for k in ("hit", "fp")]
            fresh.append([*start, "全部", r["n"], r.get("total"), *values, *end])
            for tag, sub in sorted((r.get("strata") or {}).items()):
                if sub is not None:
                    values = [x for m in METHODS for x in (sub.get(m), None)]
                    fresh.append([*start, tag, sub["n"], None, *values, *end])

    return {
        "词条.csv": csv_file([
            "词形或句题", "调查类别", "调查登记数", "仅库存数", "已知增益副本对数", "非库存登记编号",
            "R06类别", "R06语保登记", "R06文字子串接触", "R06其他同义接触线索", "R07分组", "R07出厂原声编号",
            "同义候选待核", "旧审示范类型", "旧审示范编号", "旧审示范同音频训练编号", "旧审示范同全文训练编号",
            *MEAN_COUNTS.values(), "预听近音正向编号", "本机试听编号", "旧审范围", "增量分组数", "增量分组",
        ], catalog),
        "调查题面.csv": csv_file([
            "规范题面", "类别", "原题面", "旧测仅库存", "登记编号", "增益副本对应", "跨点题号候选", "跨点语境候选",
            "风险", "F1本阶段调度次数", "F1训练同稿数", "F1训练长稿包含数",
        ], survey),
        "历史评测.csv": csv_file([
            "词形", "轮次", "面板", "分子含义", "分母", *HISTORICAL, *[m + "_额外词" for m in HISTORICAL],
        ], old),
        "评测.csv": csv_file([
            "word", "panel", "bank", "support", "stratum", "n", "total",
            *[m + "_" + k for m in METHODS for k in ("hit", "fp")], "evidence", "note",
        ], fresh),
    }


def render(data):
    template = (HERE / "page.html").read_text(encoding="utf-8")
    require(template.count("__LEDGER_JSON__") == 1, "模板缺少唯一的数据位置")
    safe = compact(data).replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    return template.replace("__LEDGER_JSON__", safe).encode("utf-8")


def generate(extra, out):
    """文件先在内存生成，目标目录用独占方式创建。绝不对已存在目录写入。"""
    require(not out.exists() and not out.is_symlink(), "输出目录已存在。为保护旧版，请指定一个新目录")
    data, manifest = assemble(extra)
    files = table_files(data)
    files["掌握记录.json"] = (compact(data) + "\n").encode("utf-8")
    files["index.html"] = render(data)
    manifest.update({
        "schema": "r08.ledger.manifest.1",
        "counts": data["counts"],
        "code": {name: digest((HERE / name).read_bytes()) for name in ("build.py", "page.html")},
        "files": {k: digest(v) for k, v in files.items()},
    })
    files["校验.json"] = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    out.mkdir(exist_ok=False)
    for filename, payload in files.items():
        with (out / filename).open("xb") as f:
            f.write(payload)
    return data["counts"]


def verify(out):
    manifest = json.loads((out / "校验.json").read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    require(manifest["schema"] == "r08.ledger.manifest.1", "无法识别该校验文件")
    expected = {"index.html", "掌握记录.json", "词条.csv", "调查题面.csv", "历史评测.csv", "评测.csv"}
    require(set(manifest["files"]) == expected, "快照的文件列表不完整")
    for name, sha in manifest["files"].items():
        require(digest((out / name).read_bytes()) == sha, "快照内容变更 " + name)
    return manifest["counts"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extra", type=Path, action="append", default=[], help="明确给出的逐词总表 JSON，可重复")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="创建全新目录，保留所有已有目录")
    mode.add_argument("--verify", type=Path, help="仅读取指定快照，核查六份文件的指纹")
    args = p.parse_args()
    try:
        if args.verify is not None:
            require(not args.extra, "--verify 不读取增量")
            counts = verify(args.verify)
        else:
            counts = generate(args.extra, args.out)
            require(verify(args.out) == counts, "生成前后计数不一致")
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        p.exit(2, f"未完成。{exc}\n")
    print(f"核对通过。共 {counts['headingCount']} 个检索题面，含 {counts['panelRows']} 项逐词增量。")


if __name__ == "__main__":
    main()
