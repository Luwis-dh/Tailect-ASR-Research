"""Frozen, post-prediction word totals. Run only at the authorised project root.
No audio loading, inference, fitting, threshold choice, individual examples or query exports.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "panel"
PARTS = ("core", "cut", "playback")
TEXT = ("V51", "R06", "R07", "R08")
METHODS = (*TEXT, "sound")
# Predeclared denominators from panel/protocol8.md and panel/00_评测入口.md.
SIZE = {"core": (707, 53, 182), "cut": (569, 96, 140), "playback": (53, 53, 53)}
EXPECTED = {
    "core": {"relation/same_id": 24, "changed_seen_voice": 59, "different_held": 84,
             "relation/unverified": 15, "all_banks_unseen": 44, "different_held_no_fixed_contact": 13},
    "cut": {"relation/same_id": 0, "changed_seen_voice": 0, "different_held": 118,
            "relation/unverified": 22, "all_banks_unseen": 52, "different_held_no_fixed_contact": 31},
    "playback": {"relation/playback": 53, "different_held": 0},
}
LAYERS = {
    "relation/same_id": "same_id", "relation/linked": "同组不同编号",
    "relation/different": "different", "relation/unverified": "unverified",
    "changed_seen_voice": "换组但训练已见", "different_held": "different_held",
    "bank_unseen": "bank_unseen", "all_banks_unseen": "all_banks_unseen",
    "no_history": "no_history", "no_fixed_contact": "no_fixed_contact",
    "different_held_no_fixed_contact": "different_held_no_fixed_contact",
}
SUPPORT = {"lexical": "完整词语示范", "phrase": "原样短句或短语",
           "daily": "句中自动剪取，含预设日常字", "other": "句中自动剪取，其他片段"}
# Additional precaution for cut terms that could also be full personal names.
COMMON_SURNAMES = frozenset(
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章"
    "云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常"
    "乐于时傅皮卞齐康伍余元顾孟平黄和穆萧尹姚邵汪祁毛禹狄米贝明臧计伏成戴宋茅庞熊纪"
    "舒项祝董梁杜阮蓝闵席季强贾路娄江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡霍万卢莫柯"
    "管贲裘缪干应丁宣贲邓单洪包左石崔吉龚程陆翁叶宫刘曾程温俞郑肖詹裴徐裘邢戴陈洪"
    "庹辛秦文易黎白孟陶熊沈廖谭邓范汪赖邓郑"
)
BEFORE_NAME = re.compile(r"(?:我叫|他叫|她叫|名叫|姓名(?:叫|是)?|名字(?:叫|是)|小名(?:叫|是)?|姓氏|叫做)$")
AFTER_NAME = re.compile(r"^(?:先生|女士|同志|老师|同学|医生|警官|教授|主任|师傅|经理|博士|处长|局长|院长)")
HEX = re.compile("[a-f0-9]{64}")


def require(ok):
    if not ok:
        raise ValueError("check failed")


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def canonical(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=1) + "\n").encode("utf8")


def unique(items):
    result = {}
    for k, v in items:
        require(k not in result)
        result[k] = v
    return result


def bad_number(_):
    raise ValueError("nonfinite")


def decode(data):
    return json.loads(data, object_pairs_hook=unique, parse_constant=bad_number)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, digest=None):
    require(path.is_file() and path.resolve() == path.absolute())
    raw = path.read_bytes()
    if digest is not None:
        require(HEX.fullmatch(digest) and sha(raw) == digest)
    return raw


def seal_subset(path, signature, names):
    # Hash the small signed manifest itself, then open only explicitly permitted entries.
    wanted = {"R08/panel/" + name for name in names}
    seen = set()
    for line in checked(path, signature).decode("utf8").splitlines():
        checksum, key = line.split("  ", 1)
        if key in wanted:
            require(key not in seen)
            checked(ROOT.parent / key, checksum)
            seen.add(key)
    require(wanted == seen)


def sealed_inputs(seals):
    primary = {"plan8.py", "lex8.py", "lex8.bin", "score8.py", "rules8.py", "group8.py", "pool8.py",
               "aliases8.py", "playback.inputs.jsonl"}
    for p in ("core", "cut"):
        primary.update(p + ext for ext in (".json", ".inputs.jsonl", ".gold.jsonl", ".evidence.jsonl",
                                          ".contacts.private.json", ".aliases.private.json"))
    seal_subset(PANEL / "seal8.sha256", seals["panel/seal8.sha256"], primary)
    seal_subset(PANEL / "seal_hear8.sha256", seals["panel/seal_hear8.sha256"],
                {"hearmetrics8.py", "strata8.py", "widemetrics8.py"})
    for p in ("core", "cut"):
        meta = decode(checked(PANEL / (p + ".json")))
        require(meta["part"] == p and set(meta["files"]) == {p + ".inputs.jsonl", p + ".gold.jsonl"})


def policy():
    # Read only the two prespecified non-identifying short demonstration lists. Never run the planner.
    tree = ast.parse((PANEL / "plan8.py").read_text(encoding="utf8"))
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        label = node.targets[0].id
        if label in ("LEXICAL", "PHRASES"):
            text = ast.literal_eval(node.value.args[0].func.value)
            out["lexical" if label == "LEXICAL" else "phrase"] = set(text.split())
    require(set(out) == {"lexical", "phrase"} and not out["lexical"] & out["phrase"])
    return out


def conceal(w, kind, contexts, whitelist, lex):
    if not re.fullmatch(r"[\u4e00-\u9fff]{2,5}", w):
        return True
    if kind in whitelist:
        if w not in whitelist[kind]:
            return True
    elif not lex(w) or (len(w) <= 3 and w[0] in COMMON_SURNAMES):
        return True
    for text in contexts:
        for m in re.finditer(re.escape(w), text):
            if BEFORE_NAME.search(text[:m.start()]) or AFTER_NAME.search(text[m.end():]):
                return True
    return False


def plan_info(plan):
    require(re.fullmatch("[A-Za-z0-9_-]+", plan["label"]))
    for part in PARTS:
        require(set(TEXT) <= set(plan["panels"][part]) and part in plan["sound_panels"])
    for key in TEXT:
        require(key in plan["models"] and not plan["models"][key].get("role"))
    primary = plan["primary"]
    spec = plan["sound"][primary]
    family, cut = spec["family"], spec["cut"]
    require(re.fullmatch("[A-Za-z0-9_]+", primary) and re.fullmatch("[A-Za-z0-9_-]+", family))
    require(not spec.get("swap") and type(cut) in (int, float) and math.isfinite(cut))
    require("lexexport/words8.py" in plan["inputs"])
    return primary, family, cut


def journal(folder, panel, key, spec, sig, qsha, bsha, ids):
    # Match run8.one's identity and summary. Partial journals and stale output pairs are never consumed.
    ident = decode(checked(folder / (key + ".identity")))
    require(ident == dict(run=sig, model=key, panel=panel, spec=spec, query=qsha, bank=bsha, limit=0))
    info = decode(checked(folder / (key + ".summary.json")))
    require(info["signature"] == sha((panel + "|" + compact(ident)).encode("utf8")))
    require(info["panel"] == panel and info["method"] == key and info["n"] == len(ids))
    raw = checked(folder / (key + ".jsonl"), info["outputs"])
    require(raw.endswith(b"\n"))
    data = []
    for line in raw.splitlines():
        row = decode(line)
        require(type(row["text"]) is str and type(row["complete"]) is bool)
        data.append({k: row[k] for k in ("id", "text", "complete")})
    require([r["id"] for r in data] == ids)
    require(sum(not r["complete"] for r in data) == info["incomplete"])
    return data, info["outputs"]


def reference(sc, part):
    seeds, gold = sc.mappings(part)
    require(part in PARTS and len(sc.SOLO) == 64 and not set(seeds) & sc.SOLO)
    universe = set(seeds) | sc.SOLO
    events = sc.contexts(part, seeds, gold)
    frame, subsets = sc.corpus(part, gold, set(seeds))
    require((len(gold), len(seeds), len(events["all"])) == SIZE[part])
    for tag, n in EXPECTED[part].items():
        require(len(events.get(tag, ())) == n)
    require(subsets["all"] == list(range(len(gold))))
    words = sorted(universe)
    index = {w: j for j, w in enumerate(words)}
    def mask(k):
        return np.array([[w in f[k] for w in words] for f in frame], dtype=bool)
    m = NS(n=len(gold), m=len(words), qid=[str(r["id"]) for r in gold], words=words, by=index,
           sec=np.array([f["sec"] for f in frame], dtype=float), gid=np.array([f["group"] for f in frame]),
           y=mask("raw"), target=mask("target"), allowed=mask("allowed"),
           new=np.array([w in seeds for w in words]), active=np.ones(len(gold), bool), private=False)
    require(len(set(m.qid)) == m.n and (m.sec > 0).all() and np.isfinite(m.sec).all())
    require(not (m.y & ~m.allowed).any() and not (m.target & m.allowed).any())
    groups = {}
    for tag, xs in events.items():
        if tag not in LAYERS and tag not in ("all", "relation/playback"):
            continue
        sel = np.zeros_like(m.y)
        for i, word, group in xs:
            j = index[word]
            require(m.y[i, j] and m.new[j] and not sel[i, j] and group == m.gid[i])
            sel[i, j] = True
        groups[tag] = sel
    require(np.array_equal(groups["all"], m.y & m.new))
    relations = [v for k, v in groups.items() if k.startswith("relation/")]
    require(np.array_equal(np.sum(relations, axis=0), groups["all"]))
    return NS(seeds=seeds, gold=gold, frame=frame, m=m, groups=groups)


def decisions(sc, hm, ref, folder, part, plan, sig, sources):
    m = ref.m
    ids = [q["id"] for q in ref.gold]
    qsha = sha(checked(PANEL / (part + ".inputs.jsonl")))
    bsha = sha(checked(ROOT / "banks" / (sc.bankname(part) + ".json")))
    calls = {}
    for key in TEXT:
        data, digest = journal(folder / part, part, key, plan["models"][key], sig, qsha, bsha, ids)
        sources[key] = digest
        # Only the literal layer is used. Optional UI states cannot change inclusion.
        output = sc.pred8(ref.gold, data, ref.frame, set(m.words))
        yhat = np.array([[w in r["mentions"]["literal"] for w in m.words] for r in output], bool)
        counts, by = sc.stats(ref.frame, output, output, range(m.n), set(ref.seeds), "literal", True)
        for w in ref.seeds:
            j = m.by[w]
            require(by[w]["n"] == int(m.y[:, j].sum()))
            require(by[w]["hit"] == int((yhat[:, j] & m.y[:, j]).sum()))
            require(by[w]["fp"] == int((yhat[:, j] & ~m.y[:, j]).sum()))
        calls[key] = yhat
        require(counts["n"] == SIZE[part][2] and counts["hit"] == int((yhat & m.y & m.new).sum()))
    primary, family, threshold = plan_info(plan)
    where = folder / "hear" / family / part
    done = decode(checked(where / "completed.json"))
    require((done["signature"], done["panel"], done["group"], done["n"]) == (sig, part, family, m.n))
    name = primary + ".npz"
    digest = done["hashes"][name]
    sources["sound"] = digest
    import io
    d = hm.matrix(io.BytesIO(checked(where / name, digest)), m, threshold)
    require(d.marks is not None and d.marks.dtype == np.bool_ and d.marks.shape == m.y.shape)
    calls["sound"] = d.marks
    chosen = np.broadcast_to(m.new, m.y.shape)
    baseline = hm.evaluate(m, d, hm.cell(m, chosen))["accept"]
    require(baseline["n"] == SIZE[part][2])
    require(baseline["hit"] == int((d.marks & m.y & chosen).sum()))
    require(baseline["fp"] == int((d.marks & ~m.y & chosen).sum()))
    return calls


def evidence(part, groups, j):
    if part == "playback":
        return "与登记时同一条录音。只检验复放记忆，不作为新声新稿。"
    out = "查询按本轮材料清单排除同稿及规定近稿。换组留人看与该示范不同且未入受控训练的查询组。"
    if "no_fixed_contact" in groups and groups["no_fixed_contact"][:, j].any():
        out += "此词在旧名单及固定别称扩查中未找到接触。"
    elif "no_history" in groups and groups["no_history"][:, j].any():
        out += "旧名单查无字面，扩大核查后仍有接触线索。"
    else:
        out += "已存在历史材料或先前题组的接触线索。"
    return out


def rows_for(part, ref, calls, whitelist, lex):
    m, groups = ref.m, ref.groups
    labels = {"relation/playback": "playback"} if part == "playback" else LAYERS
    results = []
    for w, seed in ref.seeds.items():
        kind = seed["kind"]
        require(kind in (("daily", "other") if part == "cut" else ("lexical", "phrase")))
        j = m.by[w]
        pos = m.y[:, j]
        n = int(pos.sum())
        require(n > 0)
        flags = conceal(w, kind, (ref.gold[i]["ref"] for i in np.flatnonzero(pos)), whitelist, lex)
        note = ("短句只检验连续字串。" if kind == "phrase" else
                "剪切位置及完整词界未人工确认。" if part == "cut" else "")
        note += "旧训练计划可含这些录音。分组不能证明真人身份，字面命中与听音检出均不证明理解。"
        result = dict(panel=part, bank="new", support=SUPPORT[kind], n=n, total=m.n,
                      evidence=evidence(part, groups, j), note=note, strata={})
        for key, pred in calls.items():
            result[key] = dict(hit=int((pos & pred[:, j]).sum()), fp=int((~pos & pred[:, j]).sum()))
        for tag, title in labels.items():
            if tag not in groups:
                continue
            subset = groups[tag][:, j]
            if not subset.any() and tag not in ("different_held", "all_banks_unseen", "relation/same_id"):
                continue
            result["strata"][title] = dict(n=int(subset.sum()),
                                          **{key: int((subset & calls[key][:, j]).sum()) for key in METHODS})
        results.append((w, flags, result))
    return results


def summary(rows):
    result = dict(terms=len(rows), n=sum(r["n"] for r in rows))
    for key in METHODS:
        result[key] = {k: sum(r[key][k] for r in rows) for k in ("hit", "fp")}
    result["strata"] = {}
    for k in sorted({l for r in rows for l in r["strata"]}):
        result["strata"][k] = {m: sum(r["strata"].get(k, {}).get(m, 0) for r in rows)
                               for m in ("n", *METHODS)}
    return result


def stats_check(rows, ref, calls):
    m = ref.m
    totals = summary(rows)
    new = m.new
    require(totals["n"] == int(m.y[:, new].sum()) and totals["terms"] == int(new.sum()))
    for k in METHODS:
        require(totals[k]["hit"] == int((calls[k] & m.y)[:, new].sum()))
        require(totals[k]["fp"] == int((calls[k] & ~m.y)[:, new].sum()))
    labels = {"relation/playback": "playback"} if "relation/playback" in ref.groups else LAYERS
    for tag, label in labels.items():
        mask = ref.groups.get(tag)
        if mask is not None:
            z = totals["strata"][label]
            require(z["n"] == int(mask.sum()))
            for k in METHODS:
                require(z[k] == int((mask & calls[k]).sum()))
    return totals


def publish(folder, plan, sig, sc, hm, lex):
    whitelist = policy()
    collected, panels, signatures = {}, {}, {}
    for part in PARTS:
        ref = reference(sc, part)
        signatures[part] = {}
        calls = decisions(sc, hm, ref, folder, part, plan, sig, signatures[part])
        records = rows_for(part, ref, calls, whitelist, lex)
        panels[part] = dict(total=ref.m.n, all=stats_check([r for _, _, r in records], ref, calls))
        collected[part] = records
    words = {k: {w for w, _, _ in items} for k, items in collected.items()}
    require(words["core"] == words["playback"] and words["core"].isdisjoint(words["cut"]))
    masked = {w for items in collected.values() for w, risk, _ in items if risk}
    # Anonymous display numbers are local to this snapshot, not audio, speaker or row IDs.
    # Order masked items by their public counters only. Never export a word digest or a reversal key.
    forms = {}
    hidden = {}
    for part in PARTS:
        for w, _, r in collected[part]:
            if w in masked:
                hidden.setdefault(w, []).append(compact(r))
    for i, w in enumerate(sorted(hidden, key=hidden.get), 1):
        forms[w] = f"词形已隐（{i}）"
    output = []
    for part in PARTS:
        visible, protected = [], []
        for w, _, row in collected[part]:
            if w in masked:
                row["note"] = "词形按隐私规则遮蔽。序号不代表个人。" + row["note"]
                protected.append(row)
            else:
                visible.append(row)
            row["word"] = forms.get(w, w)
            output.append(row)
        panels[part].update(visible=summary(visible), masked=summary(protected))
    output.sort(key=lambda r: (PARTS.index(r["panel"]), r["word"]))
    require(len({(r["panel"], r["word"]) for r in output}) == len(output) == 202)
    doc = dict(schema="r08.words.1", rows=output)
    audit = dict(schema="r08.lexaudit.1", frozen_sha256=sig, wordbook_sha256=sha(canonical(doc)),
                 unique_terms=len(words["core"] | words["cut"]), masked_terms=len(masked),
                 panels=panels, predictions_sha256=signatures)
    return doc, audit


def write_outputs(out, doc, audit):
    intended = [(out, canonical(doc)), (out.with_suffix(".audit.json"), canonical(audit))]
    out.parent.mkdir(exist_ok=True, mode=0o700)
    require(out.parent.resolve() == out.parent.absolute())
    for path, data in intended:
        if path.exists():
            require(checked(path) == data)
    for path, data in intended:
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".wordbook-", delete=False) as fp:
                tmp = Path(fp.name)
                fp.write(data)
                fp.flush()
                os.fsync(fp.fileno())
            try:
                os.link(tmp, path)
            finally:
                tmp.unlink()
        require(checked(path) == data)


def run(sig, out):
    require(__debug__ and HEX.fullmatch(sig) and Path.cwd().resolve() == ROOT.parent)
    sys.path.insert(0, str(ROOT / "core"))
    from freeze8 import verify, SEALS
    plan = verify(sig)
    plan_info(plan)
    folder = ROOT / "formal" / plan["label"]
    require(folder.is_dir() and folder.resolve() == folder)
    require(out.absolute() == folder / "tables" / "wordbook.json")
    sealed_inputs(SEALS)
    sys.path.insert(0, str(PANEL))
    import score8 as sc
    import hearmetrics8 as hm
    import lex8
    require(all(Path(mod.__file__).resolve().parent == PANEL for mod in (sc, hm, lex8)))
    doc, audit = publish(folder, plan, sig, sc, hm, lex8.lookup())
    write_outputs(out, doc, audit)
    print("[WORDBOOK8]", len(doc["rows"]), audit["unique_terms"], audit["masked_terms"], audit["wordbook_sha256"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.sha, args.out)
    except Exception as error:
        # No private paths, names, transcripts or exception arguments are printed.
        print("[ERROR]", type(error).__name__,
              [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(error.__traceback__)])
        raise SystemExit(1)
