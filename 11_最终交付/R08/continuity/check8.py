"""Supplemental frozen risk audit on exactly four complete, paired prediction journals.

This is an error-screening tool, not a semantic score. It never decodes audio or
modifies the primary scorer. No call text, identifiers, subgroups, timestamps or
filenames are written. Importing this module never opens a data file.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz.distance import Levenshtein as L

ROOT = Path(__file__).resolve().parents[1]
PARTS = {"core": 707, "cut": 569, "general": 516, "phone": 196}
MODELS = ("V51", "R06", "R07", "R08")
SEAL = "55c25bbf584e8268876d0b409f34c012946f88a68e90399342330a7e86e3da02"
HEX = re.compile("[a-f0-9]{64}")
DIG = "零〇一二两三四五六七八九十百千万亿0123456789"
NEG = "不没无未非否勿别莫"
MARKS = {"digits": DIG, "neg": NEG}
# Word lists are review cues only. Homophones, synonyms and shifts of agency require listening.
WATCH = {
    "unit": r"(?<=[" + DIG + r"半])(?:个星期|分钟|小时|公斤|公里|公分|星期|块钱|元钱|"
            r"厘米|千克|毫升|千米|年度|个月|斤|克|米|升|吨|元|块|角|毛|分|秒|天|月|年|号|日|时|点|次|岁|趟|万|件|人|位|个)",
    "qualifier": r"大概|左右|差不多|至少|最多|最少|不到|超过|不超过|只有|改为|改成|半|几|幺|甭|禁止|还没|已经|别再",
    "calendar": r"昨天|今天|明天|后天|前天|上午|下午|晚上|早上|明早|昨晚|今晚|明晚|去年|今年|明年|前年|上周|下周",
    "person": r"父母|老婆婆|外祖父|外祖母|祖父|祖母|爷爷|奶奶|姥姥|外婆|外公|爸爸|妈妈|父亲|母亲|儿子|女儿|"
              r"妻子|老婆|丈夫|老公|儿媳妇|媳妇|婆婆|公公|哥哥|姐姐|弟弟|妹妹|我|你|她|他|您|咱|给|被|把",
    "exchange": r"找零钱|找钱|找零|零钱|挣钱|赚钱|省钱|借给|借来|归还|支付|付款|收钱|退款|现金|借|买|卖|付|欠",
    "movement": r"上班|下班|进去|进来|出去|出来|回来|回去|上去|下来|左边|右边|往左|往右|送给|拿走|收到|寄出|到达",
    "historical": r"水果|暑假|柚子|油|零钱|挣钱|认识|认得",
}
BODY = ("gap", "addition", "rewrite", "burst", "echo")
GUARDS = (*MARKS, "digits_near", "neg_near", *WATCH)
LANES = (*BODY, *GUARDS)
EVENTS = ("unchanged", "arrived", "modified", "cleared", "altered_before")
# Canonical labels below are versioned together with the signed program.
FLAGS = ("digits_sequence", "neg_sequence", "digits_same_moved", "neg_same_moved",
         "digits_format_only", "blank", "incomplete", "warned", "halved",
         "gap_head", "gap_tail", "gap_inner", "gap_12", "addition_12",
         "any_body", "any_guard", "any_marker", "any_signal")
BINS = ("any", "body", "markers", "guards")


def require(condition):
    if not condition:
        raise ValueError("integrity")


def norm(text):
    # Same as R06/panel/score.py. Gold is consumed verbatim as in panel/score8.py.
    return "".join(c.lower() for c in re.sub(r"\[[^\]]*\]|<[^>]*>", "", text) if c.isalnum())


def seq(text, alphabet):
    return "".join(c for c in text if c in alphabet)


SIMPLE = str.maketrans("零〇一二两三四五六七八九", "001223456789")
# Conservative diagnostic for bare digit aliases. Never accept an edit on this basis.
DNUM = re.compile("[" + DIG + "]+")


def digits_only(a, b):
    x = DNUM.findall(a)
    y = DNUM.findall(b)
    return x != y and [v.translate(SIMPLE) for v in x] == [v.translate(SIMPLE) for v in y]


@dataclass(frozen=True, order=True)
class Span:
    lane: str
    a: int  # reference start and end
    b: int
    c: int  # prediction start and end
    d: int
    count: int  # same-operation count or affected alignment columns


def intervals(values):
    start = None
    for j, bit in enumerate(values):
        if bit and start is None:
            start = j
        if not bit and start is not None:
            yield start, j
            start = None
    if start is not None:
        yield start, len(values)


def union(spans):
    lo = hi = None
    for a, b in sorted(set(spans)):
        if lo is None or a >= hi:
            if lo is not None:
                yield lo, hi
            lo, hi = a, b
        else:
            hi = max(hi, b)
    if lo is not None:
        yield lo, hi


def dense(ops, tag, hard, soft):
    # A long run, or soft matching edits in at most soft+2 columns.
    spans = [(a, b) for a, b in intervals([op == tag for op in ops]) if b - a >= hard]
    where = [i for i, op in enumerate(ops) if op == tag]
    for j in range(soft - 1, len(where)):
        a, b = where[j - soft + 1], where[j] + 1
        if b - a <= soft + 2:
            spans.append((a, b))
    yield from union(spans)


def echo(ref, hyp):
    # Maximal adjacent tandem repetitions, 1..12 character period.
    spans = []
    for step in range(1, min(12, len(hyp) // 3) + 1):
        matched = [x == y for x, y in zip(hyp, hyp[step:])]
        for a, b in intervals(matched):
            entire = ((b - a + step) // step) * step
            if entire >= max(9, 3 * step) and hyp[a:a + entire] not in ref:
                spans.append((a, a + entire))
    yield from union(spans)


def columns(ref, hyp, flip):
    x, y = (ref[::-1], hyp[::-1]) if flip else (ref, hyp)
    ops = []
    for op, a, b, c, d in L.opcodes(x, y):
        require(op in ("equal", "delete", "insert", "replace"))
        ops.extend([op] * max(b - a, d - c))
    if flip:
        ops.reverse()
    rs, hs = [0], [0]
    for op in ops:
        rs.append(rs[-1] + (op != "insert"))
        hs.append(hs[-1] + (op != "delete"))
    require((rs[-1], hs[-1]) == (len(ref), len(hyp)))
    require(sum(v != "equal" for v in ops) == L.distance(ref, hyp))
    return ops, rs, hs


def membership(text):
    by_lane = {k: {i for i, c in enumerate(text) if c in chars} for k, chars in MARKS.items()}
    for k, rx in WATCH.items():
        by_lane[k] = {i for m in re.finditer(rx, text) for i in range(*m.span())}
    return by_lane


def find(ref, hyp, flip=False):
    ops, rs, hs = columns(ref, hyp, flip)
    spans = []
    for key, tag, hard, soft in (("gap", "delete", 6, 8), ("addition", "insert", 6, 8),
                                ("rewrite", "replace", 8, 10)):
        for a, b in dense(ops, tag, hard, soft):
            spans.append(Span(key, rs[a], rs[b], hs[a], hs[b], ops[a:b].count(tag)))
    # Mixed substitutions and omissions can evade single-operation runs.
    edits = ["edit" if v != "equal" else v for v in ops]
    for a, b in dense(edits, "edit", 10, 10):
        spans.append(Span("burst", rs[a], rs[b], hs[a], hs[b], edits[a:b].count("edit")))
    # Convert a repetition into a span from the first to last produced symbol.
    emitted = [j for j, op in enumerate(ops) if op != "delete"]
    for c, d in echo(ref, hyp):
        spans.append(Span("echo", rs[emitted[c]], rs[emitted[d - 1] + 1], c, d, d - c))
    mr, mh = membership(ref), membership(hyp)
    for k in mr:
        x, y = mr[k], mh[k]
        touched = []
        nearby = []
        for j, op in enumerate(ops):
            a, b, c, d = rs[j], rs[j + 1], hs[j], hs[j + 1]
            direct = op != "equal" and ((b > a and a in x) or (d > c and c in y))
            touched.append(direct)
            if k in MARKS:
                nearby.append(op != "equal" and not direct and
                              (a - 1 in x or b in x or c - 1 in y or d in y))
        for code, flags in ((k, touched), (k + "_near", nearby)):
            for a, b in intervals(flags):
                spans.append(Span(code, rs[a], rs[b], hs[a], hs[b], b - a))
    return sorted(spans)


def same_place(x, y):
    # Positive-width intervals must share a reference character. Insertions use a gap index.
    if x.a == x.b or y.a == y.b:
        return x.a == x.b == y.a == y.b
    return max(x.a, y.a) < min(x.b, y.b)


def fingerprint(z, hyp):
    # Unlike an output index, this stays fixed when the prefix has additional errors.
    return z.lane, z.a, z.b, hyp[z.c:z.d]


@dataclass
class View:
    text: str
    distance: int
    primary: list[Span]
    backward: list[Span]
    flags: dict[str, bool]


def view(ref, record):
    require(type(record["text"]) is str and type(record["complete"]) is bool)
    raw = record["text"]
    hyp = norm(raw)
    spans = find(ref, hyp)
    alt = find(ref, hyp, True)
    present = {z.lane for z in spans}
    missing = [z for z in spans if z.lane == "gap"]
    flags = {}
    for k, chars in MARKS.items():
        mismatch = seq(ref, chars) != seq(hyp, chars)
        flags[k + "_sequence"] = mismatch
        flags[k + "_same_moved"] = not mismatch and k in present
    flags.update(
        digits_format_only=flags["digits_sequence"] and digits_only(ref, hyp),
        blank=not hyp, incomplete=not record["complete"],
        warned=bool(re.search(r"\[(?:听不清|不确定)\]", raw)),
        halved=len(ref) >= 8 and len(hyp) * 2 <= len(ref),
        gap_head=any(z.a == 0 for z in missing), gap_tail=any(z.b == len(ref) for z in missing),
        gap_inner=any(z.a > 0 and z.b < len(ref) for z in missing),
        gap_12=any(z.count >= 12 for z in missing),
        addition_12=any(z.lane == "addition" and z.count >= 12 for z in spans),
        any_body=bool(set(BODY) & present), any_guard=bool(set(GUARDS) & present),
        any_marker=bool(MARKS.keys() & present),
        any_signal=bool(spans or not hyp or not record["complete"]),
    )
    require(set(flags) == set(FLAGS))
    return View(hyp, L.distance(ref, hyp), spans, alt, flags)


def side(xs, ys, tx, ty, new, changed):
    # Preserve multiplicity even for the same token inserted twice at one gap.
    known = Counter(fingerprint(s, ty) for s in ys)
    labels = []
    for u in xs:
        key = fingerprint(u, tx)
        if known[key]:
            known[key] -= 1
            labels.append("unchanged")
        elif any(t.lane == u.lane and same_place(t, u) for t in ys):
            labels.append(changed)
        else:
            labels.append(new)
    return labels


def compare(before, after):
    # No words leave this function, only source-relative event labels.
    prev = side(before.primary, after.primary, before.text, after.text, "cleared", "altered_before")
    curr = side(after.primary, before.primary, after.text, before.text, "arrived", "modified")
    return prev, curr


def ranges_for(record, text, span):
    """Exact segment bounds only. No assumed constant speaking rate."""
    seconds = float(record["perf"]["duration"])
    require(math.isfinite(seconds) and seconds > 0)
    fallback = dict(clip=[0., seconds], exact_segment=False)
    parts = record.get("segments", [])
    if not parts:
        return fallback
    pieces = [norm(p.get("hyp") or "") for p in parts]
    if "".join(pieces) != text:
        return fallback
    start, selected = 0, []
    for seg, piece in zip(parts, pieces):
        end = start + len(piece)
        if (span.c < end and start < span.d) or (span.c == span.d and start <= span.c <= end):
            a, b = seg.get("start"), seg.get("end")
            if (not isinstance(a, (int, float)) or not isinstance(b, (int, float))
                    or not (0. <= a < b <= seconds + .08)):
                return fallback
            selected.append((float(a), min(seconds, float(b))))
        start = end
    if not selected or selected[-1][1] <= selected[0][0]:
        return fallback
    return dict(clip=[selected[0][0], selected[-1][1]], exact_segment=True)


def private_events(record, v):
    reverse = set(v.backward)
    def at(span):
        return dict(kind=span.lane, ref=[span.a, span.b], hyp=[span.c, span.d], size=span.count,
                    **ranges_for(record, v.text, span))
    normal = [dict(at(s), same_reversed=s in reverse) for s in v.primary]
    extra = [at(s) for s in sorted(reverse.difference(v.primary))]
    return dict(events=normal, reverse_only=extra, flags=[k for k in FLAGS if v.flags[k]],
                errors=v.distance, letters=len(v.text))


def each_group(lanes):
    return dict(any=bool(lanes), body=bool(set(lanes).intersection(BODY)),
                markers=bool(set(lanes).intersection(MARKS)), guards=bool(set(lanes).intersection(GUARDS)))


def flags_count():
    return {k: 0 for k in FLAGS}


def initial(n):
    models = {
        k: dict(letters=0, errors=0, flags=flags_count(), lanes={
            u: dict(rows=0, events=0, size=0, reversed_rows=0, same_span=0, either_rows=0)
            for u in LANES
        }) for k in MODELS
    }
    pairs = {
        k: dict(text_changed=0, cer_better_rows=0, cer_worse_rows=0, exact_lost=0, exact_gained=0,
                newly_blank_or_incomplete=0, digit_marker_changed=0, neg_marker_changed=0,
                both_bad_digits_changed=0, both_bad_neg_changed=0,
                signals={b: dict(new_rows=0, cleared_rows=0, novel_location_rows=0,
                                 altered_location_rows=0, new_or_altered_rows=0,
                                 with_less_error_rows=0, with_equal_error_rows=0,
                                 different_only_in_reverse_rows=0) for b in BINS},
                flags={u: dict(on=0, off=0, both=0) for u in FLAGS},
                lanes={u: dict(on=0, off=0, both=0, **{v: 0 for v in EVENTS}) for u in LANES})
        for k in MODELS[:-1]
    }
    return dict(schema="continuity8", n=n, ref_chars=0, models=models, versus=pairs)


def accumulate(table, x):
    table["letters"] += len(x.text)
    table["errors"] += x.distance
    for u in FLAGS:
        table["flags"][u] += int(x.flags[u])
    r = set(x.backward)
    for u in LANES:
        now = [s for s in x.primary if s.lane == u]
        other = any(s.lane == u for s in r)
        row = table["lanes"][u]
        row["rows"] += int(bool(now))
        row["events"] += len(now)
        row["size"] += sum(s.count for s in now)
        row["same_span"] += sum(s in r for s in now)
        row["reversed_rows"] += int(other)
        row["either_rows"] += int(bool(now) or other)


def boolean_count(row, a, b):
    if a or b:
        row["both" if a and b else "on" if b else "off"] += 1


def delta(t, a, b, prev, curr):
    t["text_changed"] += int(a.text != b.text)
    t["cer_better_rows"] += int(a.distance > b.distance)
    t["cer_worse_rows"] += int(a.distance < b.distance)
    t["exact_lost"] += int(not a.distance and bool(b.distance))
    t["exact_gained"] += int(bool(a.distance) and not b.distance)
    previously_ok = bool(a.text) and not a.flags["incomplete"]
    t["newly_blank_or_incomplete"] += int(previously_ok and (not b.text or b.flags["incomplete"]))
    for name, alphabet in MARKS.items():
        changed = seq(a.text, alphabet) != seq(b.text, alphabet)
        t[("digit" if name == "digits" else name) + "_marker_changed"] += int(changed)
        key = name + "_sequence"
        t["both_bad_" + name + "_changed"] += int(changed and a.flags[key] and b.flags[key])
    for u in FLAGS:
        boolean_count(t["flags"][u], a.flags[u], b.flags[u])
    before = {s.lane for s in a.primary}
    after = {s.lane for s in b.primary}
    for u in LANES:
        boolean_count(t["lanes"][u], u in before, u in after)
    for z, label in zip(a.primary, prev, strict=True):
        if label != "unchanged":
            t["lanes"][z.lane][label] += 1
    for z, label in zip(b.primary, curr, strict=True):
        t["lanes"][z.lane][label] += 1
    add = {s.lane for s, st in zip(b.primary, curr) if st == "arrived"}
    modified = {s.lane for s, st in zip(b.primary, curr) if st == "modified"}
    rev = side(b.backward, a.backward, b.text, a.text, "arrived", "modified")
    reverse_diffs = {z.lane for z, status in zip(b.backward, rev, strict=True) if status != "unchanged"}
    was, now, novel, changed, alt = map(each_group, (before, after, add, modified, reverse_diffs))
    for code, stat in t["signals"].items():
        any_change = novel[code] or changed[code]
        stat["new_rows"] += int(not was[code] and now[code])
        stat["cleared_rows"] += int(was[code] and not now[code])
        stat["novel_location_rows"] += int(novel[code])
        stat["altered_location_rows"] += int(changed[code])
        stat["new_or_altered_rows"] += int(any_change)
        stat["with_less_error_rows"] += int(any_change and b.distance < a.distance)
        stat["with_equal_error_rows"] += int(any_change and b.distance == a.distance)
        stat["different_only_in_reverse_rows"] += int(not any_change and alt[code])


def paired_intervals(groups, samples):
    """Block resampling of the *same* records, always paired, never for calls."""
    if any(g is None for g in groups):
        return None
    import numpy as np
    names, inverse = np.unique(groups, return_inverse=True)
    if len(names) < 2:
        return None
    keys = ["any_body", "any_guard", "any_marker", "digits_sequence", "neg_sequence", "incomplete", *BODY]
    # Each sample is (record, system, indicator). Express differences as R08 - baseline.
    a = np.asarray(samples, dtype="int64")
    require(a.shape == (len(groups), len(MODELS), len(keys)))
    diff = (a[:, -1:, :] - a[:, :-1, :]).reshape(len(groups), -1)
    counts = np.bincount(inverse)
    sums = np.zeros((len(names), diff.shape[1]), dtype="int64")
    np.add.at(sums, inverse, diff)
    rng = np.random.default_rng(603019)
    draws = []
    for _ in range(50):
        take = rng.integers(0, len(names), (100, len(names)))
        draws.append(sums[take].sum(axis=1) / counts[take].sum(axis=1, keepdims=True))
    lo, hi = np.quantile(np.vstack(draws), [.025, .975], axis=0)
    point = diff.mean(axis=0)
    pairs = {}
    for i, old in enumerate(MODELS[:-1]):
        pairs[old] = {key: [round(float(z[i * len(keys) + j]), 7) for z in (point, lo, hi)]
                      for j, key in enumerate(keys)}
    return dict(groups=len(names), draws=5000, versus=pairs)


def review(gold, runs, part):
    require(part in PARTS and len(gold) >= 5 and set(runs) == set(MODELS))
    ids = [q["id"] for q in gold]
    require(len(set(ids)) == len(ids))
    for series in runs.values():
        require([z["id"] for z in series] == ids)
    out = initial(len(gold))
    out.update(part=part, private=part != "phone")
    private = dict(part=part, rows=[]) if part != "phone" else None
    samples = []
    for row, truth in enumerate(gold):
        ref = truth["ref"]
        require(type(ref) is str)
        out["ref_chars"] += len(ref)
        views = {k: view(ref, runs[k][row]) for k in MODELS}
        changed = {}
        for k, v in views.items():
            accumulate(out["models"][k], v)
            if k != "R08":
                y = views["R08"]
                prev, curr = compare(v, y)
                delta(out["versus"][k], v, y, prev, curr)
                changed[k] = dict(before=prev, after=curr, different=v.text != y.text,
                                  sequence_changed=[tag for tag, chars in MARKS.items()
                                                    if seq(v.text, chars) != seq(y.text, chars)])
        if private is not None:
            samples.append([[v.flags[tag] for tag in ("any_body", "any_guard", "any_marker",
                                                      "digits_sequence", "neg_sequence", "incomplete")]
                            + [any(s.lane == lane for s in v.primary) for lane in BODY]
                            for v in views.values()])
            cur = runs["R08"][row]
            writes = []
            written_count = 0
            for h in cur.get("hits", []):
                if h.get("state") == "写入":
                    written_count += 1
                    a, b = h.get("start"), h.get("end")
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and 0 <= a < b <= cur["perf"]["duration"] + .08:
                        writes.append([a, b])
            private["rows"].append(dict(row=row + 1, id=truth["id"], chars=len(ref), changes=changed,
                r08_writes=written_count if "hits" in cur else None, r08_write_windows=writes,
                models={k: private_events(runs[k][row], v) for k, v in views.items()}))
    if private is not None:
        out["paired"] = paired_intervals([z.get("group") for z in gold], samples)
    consistent(out)
    return out, private


def consistent(out):
    n = out["n"]
    for k in MODELS:
        m = out["models"][k]
        require(all(0 <= x <= n for x in m["flags"].values()))
        for lane, v in m["lanes"].items():
            require(v["same_span"] <= v["events"] and v["rows"] <= v["events"])
            require(max(v["rows"], v["reversed_rows"]) <= v["either_rows"] <= n)
        if k == "R08":
            continue
        pair = out["versus"][k]
        for section in ("lanes", "flags"):
            for u, counts in pair[section].items():
                a, b = (out["models"][s][section][u] for s in (k, "R08"))
                if section == "lanes":
                    require(a["events"] == counts["unchanged"] + counts["cleared"] + counts["altered_before"])
                    require(b["events"] == counts["unchanged"] + counts["arrived"] + counts["modified"])
                    a, b = a["rows"], b["rows"]
                require(a == counts["both"] + counts["off"] and b == counts["both"] + counts["on"])


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def validate_fields(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs))
    return out


def invalid(_):
    raise ValueError("number")


def decode(raw):
    return json.loads(raw, object_pairs_hook=validate_fields, parse_constant=invalid)


def read(path, fingerprint=None):
    require(path.is_file() and not path.is_symlink())
    raw = path.read_bytes()
    if fingerprint:
        require(sha(raw) == fingerprint)
    return raw


def jsonlines(data):
    require(data.endswith(b"\n"))
    return [decode(line) for line in data.splitlines()]


def sealed(part, seal_path):
    require(part in PARTS)
    names = {"R08/panel/" + part + ext for ext in (".gold.jsonl", ".inputs.jsonl")}
    seen = {}
    for entry in read(seal_path, SEAL).decode("ascii").splitlines():
        digest, key = entry.split("  ", 1)
        if key in names:
            require(key not in seen and HEX.fullmatch(digest))
            seen[key] = read(ROOT.parent / key, digest)
    require(seen.keys() == names)
    base = "R08/panel/" + part
    gold = jsonlines(seen[base + ".gold.jsonl"])
    query = seen[base + ".inputs.jsonl"]
    ids = [z["id"] for z in jsonlines(query)]
    require(len(gold) == PARTS[part] and [z["id"] for z in gold] == ids)
    return gold, sha(query)


def loaded(sig, part):
    require(__debug__ and part in PARTS and HEX.fullmatch(sig))
    require(Path.cwd().resolve() == ROOT.parent)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT / "core"))
    import freeze8
    import scorejob8
    import run8
    for mod in (freeze8, scorejob8, run8):
        require(Path(mod.__file__).resolve() == ROOT / "core" / (mod.__name__ + ".py"))
    plan = freeze8.verify(sig)
    require("continuity/check8.py" in plan["inputs"] and set(MODELS) <= set(plan["panels"][part]))
    require(freeze8.SEALS["panel/seal8.sha256"] == SEAL)
    gold, qsha = sealed(part, ROOT / "panel/seal8.sha256")
    bank = ROOT / "banks" / ("cut.json" if part == "cut" else "core.json")
    bsha = sha(read(bank))
    runs = {}
    for k in MODELS:
        require(not plan["models"][k].get("role"))
        p = scorejob8.checks(plan, sig, part, k)
        require(p == ROOT / "formal" / plan["label"] / part / (k + ".jsonl"))
        identity = decode(read(p.with_suffix(".identity")))
        summary = decode(read(p.with_suffix(".summary.json")))
        require(identity["query"] == qsha and identity["bank"] == bsha and identity["limit"] == 0)
        require(summary["signature"] == run8.immutable_hash(part, identity))
        require((summary["method"], summary["panel"], summary["n"]) == (k, part, len(gold)))
        runs[k] = jsonlines(read(p, summary["outputs"]))
    return review(gold, runs, part)


def encode(obj, compact=False):
    options = dict(separators=(",", ":")) if compact else dict(indent=1)
    return (json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False, **options) + "\n").encode("ascii")


def publish(target, data):
    # Same-filesystem hard link gives atomic no-clobber semantics on the instance.
    if target.exists():
        require(read(target) == data)
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.link(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)


def save(out, result, detail):
    require(out.is_absolute() and out.suffix == ".json" and not out.name.endswith(".private.json"))
    require(result["private"] == (detail is not None) == (result["part"] != "phone"))
    content = [(out, encode(result))]
    private = out.with_suffix(".private.json")
    if detail is not None:
        content.insert(0, (private, encode(detail, compact=True)))
    else:
        require(not private.exists() and not private.is_symlink())
    for p, raw in content:
        if p.exists():
            require(read(p) == raw)
    for p, raw in content:
        publish(p, raw)


def main():
    os.umask(0o077)
    require(len(sys.argv) == 5 and sys.argv[3] == "--out")
    _, signature, part, _, output = sys.argv
    out = Path(output)
    require(part in PARTS and HEX.fullmatch(signature) and out.is_absolute())
    reported, detail = loaded(signature, part)
    save(out, reported, detail)
    print("[CONTINUITY8] OK")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Never print argument values, file paths, source text or per-record progress.
        print("[ERROR] CONTINUITY8", type(exc).__name__)
        sys.exit(1)

