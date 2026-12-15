"""N05 ideal-cut precheck, CPU, no inference, no audio, read-only.

From the remote project root: python -B -X utf8 r3_idealcut.py
Synthetic checks only: python -B -X utf8 r3_idealcut.py --self-test
No input/output path arguments. stdout contains one aggregate JSON object.
"""
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SUMMARY = "216678ca1ec1c00d40bb838e400a6a17ad762f9be34b3a77349ed211dab764d0"
DRIVER = "69489d6b87eeaca1515d783957cfe90f9fd0c1c08a216ae9db5e7bdde4100a04"
METRICS = "2c10c0fc6669aeb26a4d2e1280464436da67dd586f0023fe4d798a303d7b558c"
PLAN = "5119f02169f11deb04fa5ecafc1d867ee0e60675134c5eb8651138c45c48a942"
PRED = {
    "R03_F1_4000": "2f0fa3fd62a752c8789baf21984d1212427dd720ca84c2e71fd556557be41d83",
    "R03_E3_1280": "697daba0d8f9d299400ca7fc5d879f4c6c917378ec63b95cb93a0ded7b9a130f",
}
SOURCES = {"magic": 19, "douyin": 8, "luyin": 3, "scene": 4, "ttrjs": 5,
           "yubao_sentence": 1}
REGIMES = ("single_insert", "localized")
FAMILIES = ("order", "repeat", "silence")
COMPOUND = re.compile(r"不是|不能|不行|不对|不许|不用|不会|不要|不必|没有|没法|不可|不再|不去|别再|不得")
PUNCT_NUMBER = re.compile(r"[0-9]+(?:[.,:/][0-9]+)+%?")


def check(condition):
    if not condition:
        raise ValueError("validation")


def verify_bytes(data, sha, plan=False):
    # Only digest(plan) omits the LF which r3_number4.save appends on disk.
    if plan:
        check(data.endswith(b"\n"))
        data = data[:-1]
    check(hashlib.sha256(data).hexdigest() == sha)
    return data


def read_bytes(path, sha, plan=False):
    check(not path.is_symlink() and path.is_file() and path.stat().st_size < 8_000_000)
    return verify_bytes(path.read_bytes(), sha, plan)


def load_module(path, sha):
    read_bytes(path, sha)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def load_code():
    global n5, met
    path = HERE / "R02_metrics.py"
    if not path.is_file() and HERE.name == "R03":
        path = HERE.parents[1] / "03_子Agent研究成果" / "R02_metrics.py"
    met = load_module(path, METRICS)
    n5 = load_module(HERE / "r3_number4.py", DRIVER)
    check(n5.met is met)


def representation(raw):
    """Offsets in normalized text. Also retain raw punctuation for unit parsing."""
    s = met.clear(raw)
    plain = met.norm(s)
    offsets = [i for i, ch in enumerate(s) if ch.isalnum()] + [len(s)]
    indices = [0]
    for ch in s:
        indices.append(indices[-1] + int(ch.isalnum()))
    marks = set()
    for k, rx in enumerate((met.NEG, met.CORR, met.APPROX, COMPOUND)):
        for m in rx.finditer(plain):
            marks.add((m.start(), m.end(), k))
    for k, rx in enumerate((met.NUM, n5.CLOCK, n5.HALF, PUNCT_NUMBER), 4):
        for m in rx.finditer(s):
            marks.add((indices[m.start()], indices[m.end()], k))
    return s, plain, offsets, marks


def match_facts(old, new, i, j):
    """Require an unchanged projection of every old marker and both numeric sides."""
    a, _, oa, ma = old
    b, _, ob, mb = new
    if any(l < i < r for l, r, _ in ma):
        return None
    if any(l < i < r or l < j < r for l, r, _ in mb):
        return None
    delta = j - i
    kept = {(l, r, k) if r <= i else (l - delta, r - delta, k)
            for l, r, k in mb if r <= i or l >= j}
    if kept != ma:
        return None
    left, right = n5.tokens(a[:oa[i]]), n5.tokens(a[oa[i]:])
    if left != n5.tokens(b[:ob[i]]) or right != n5.tokens(b[ob[j]:]):
        return None
    inserted = n5.tokens(b[ob[i]:ob[j]])
    if n5.tokens(a) != left + right or n5.tokens(b) != left + inserted + right:
        return None
    return inserted


def decide(whole, parts):
    """No reference, case ID, source or quality labels available to this selector."""
    rows = [whole, *parts]
    if any(x["status"] != "ok" or not met.norm(x["hyp"]) or "[听不清]" in x["hyp"]
           for x in rows):
        return "unusable", "unusable"
    old = representation(whole["hyp"])
    text = "\n".join(p["hyp"] for p in parts)
    new = representation(text)
    a, b = old[1], new[1]
    d = len(b) - len(a)
    if d <= 0:
        return "no_growth", "no_growth"
    slots = [i for i in range(len(a) + 1) if b[:i] + b[i+d:] == a]
    if not slots:
        return "other_edits", "other_edits"
    if n5.tokens(text) != [v for p in parts for v in n5.tokens(p["hyp"])]:
        return "joined_numeric_change", "joined_numeric_change"
    valid = [(i, events) for i in slots
             if (events := match_facts(old, new, i, i + d)) is not None]
    if not valid:
        return "fact_conflict", "fact_conflict"
    # First-stage ceiling allows any safe single insertion. A stricter subset also
    # requires unique location and containment in a single isolated source span.
    if any(x.get("first_stops") for x in rows):
        return "use", "first_stop"
    if len(slots) != 1:
        return "use", "ambiguous"
    i, events = valid[0]
    if d < 4 and not any(unit for _, unit in events):
        return "use", "short"
    offset = 0
    for part in parts:
        end = offset + len(met.norm(part["hyp"]))
        if offset <= i and i + d <= end:
            return "use", "use"
        offset = end
    return "use", "crosses_cut"


def propose(preds, prefixes):
    selected = {k: dict(preds) for k in REGIMES}
    counts = {k: {f: Counter() for f in FAMILIES} for k in REGIMES}
    for prefix in prefixes:
        for family in FAMILIES:
            for mode in n5.FAMILIES[family]:
                key = prefix + "_" + mode
                parts = [preds[prefix + "_" + ch.lower()] for ch in n5.SEQUENCES[mode]
                         if ch.isupper()]
                for k, why in zip(REGIMES, decide(preds[key], parts), strict=True):
                    counts[k][family][why] += 1
                    if why == "use":
                        selected[k][key] = dict(hyp="\n".join(p["hyp"] for p in parts), status="ok")
    return selected, counts


def changes(old, new):
    check(len(old) == len(new))
    return dict(before=sum(old), after=sum(new), improved=sum(x < y for x, y in zip(old, new)),
                harmed=sum(x > y for x, y in zip(old, new)), net=sum(new) - sum(old))


def compare(before, after, reasons):
    a, b = [n5.aggregate(rows)["conditions"] for rows in (before, after)]
    report = {}
    for f in FAMILIES:
        def match(suffix):
            key = f + "_both_ok_" + suffix
            return changes(*[[v["pair"][key] for v in rows] for rows in (before, after)])
        counters = ("missing_raw", "extra_raw", "net_omitted", "net_added", "unit_changed",
                    "unit_dropped", "unit_added_on_matched_value", "neg_missing", "neg_extra",
                    "approx_missing", "approx_extra", "corr_missing", "corr_extra", "non_ok")
        report[f] = dict(decisions=dict(reasons[f]), values=match("exact"),
                         units=match("units_exact"), requests=a[f]["n"],
                         counts_before_after={k: [a[f][k], b[f][k]] for k in counters})
    phantom = sum(y["requests"][m]["silent_middle_phantom"] > x["requests"][m]["silent_middle_phantom"]
                  for x, y in zip(before, after) for m in n5.FAMILIES["silence"])
    report["new_phantom_requests"] = phantom
    report["net_target"] = (report["repeat"]["units"]["net"] >= 3
                            and report["order"]["units"]["net"] >= 2)
    report["numeric_guard"] = (not phantom and all(b[f]["extra_raw"] <= a[f]["extra_raw"]
                               and b[f]["non_ok"] <= a[f]["non_ok"] for f in FAMILIES))
    return report


def analyse(plan, preds, expected):
    pairs = plan["pairs"]
    # Selection is complete before reference scoring. The plans specify real
    # segment boundaries and silence, neither available for real deployment.
    selected, counts = propose(preds, [pair["case"] for pair in pairs])
    def score(outputs):
        return [n5.assess(pair, plan["clips"], outputs) for pair in pairs]
    baseline = score(preds)
    check(n5.aggregate(baseline) == expected)
    result = {k: compare(baseline, score(selected[k]), counts[k]) for k in REGIMES}
    result["pairs"] = len(pairs)
    result["solo_both_units"] = expected["pairs"]["solo_both_ok_units_exact"]
    return result


def verify(plan, report):
    binding = report["binding"]
    check(binding["scope"] == "dev1" and binding["protocol"] == "R03_N1_v1"
          and binding["dev1_sha256"] == n5.DEV1 and binding["metrics"] == METRICS
          and binding["driver"] == DRIVER and binding["plan"] == PLAN == n5.digest(plan))
    check(Counter(x["group"] for x in plan["clips"].values()) == SOURCES)
    pairs = plan["pairs"]
    check(len(pairs) == 20 and {p[k] for p in pairs for k in ("A", "B")} == set(plan["clips"]))
    jobs = {p["case"] + "_" + mode: seq for p in pairs for mode, seq in n5.SEQUENCES.items()}
    check(len(jobs) == 160 and jobs == {k: v["seq"] for k, v in plan["jobs"].items()})
    check(all(report["prediction_hashes"][k] == sha for k, sha in PRED.items()))


def run():
    global phase
    root = Path.cwd() / "runs" / "R03_N5"
    check(not root.parent.is_symlink() and not root.is_symlink() and root.resolve() == root)
    phase = "summary_hash"
    report = json.loads(read_bytes(root / "summary.json", SUMMARY))
    phase = "plan_hash"
    plan = json.loads(read_bytes(root / "design_private.json", PLAN, plan=True))
    phase = "scope"
    verify(plan, report)
    results = {}
    for tag, sha in PRED.items():
        phase = "prediction_hash"
        preds = json.loads(read_bytes(root / (tag + "_private.json"), sha))
        check(preds.keys() == plan["jobs"].keys())
        phase = "paired_analysis"
        results[tag] = analyse(plan, preds, report["models"][tag]["all"])
    return dict(protocol="R03_idealcut_v1", scope="N05_dev1_noncall", oracle_boundaries=True,
                new_decodes=0, primary="R03_F1_4000", models=results,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def selftest():
    def row(s):
        return dict(hyp=s, status="ok")
    def test(base, *parts):
        return decide(row(base), [row(p) for p in parts])
    check(test("明天到家", "明天", "三点到家") == ("use", "use"))
    check(test("[不确定]明天到家", "明天", "请带雨伞到家") == ("use", "use"))
    check(test("三点出发", "十三点", "出发")[0] == "fact_conflict")
    check(test("三元", "三十元")[0] == "fact_conflict")
    check(test("时间03:30", "时间03:35:30")[0] == "fact_conflict")
    check(test("差不多", "差得不多")[0] == "fact_conflict")
    check(test("不能走", "不一定能走")[0] == "fact_conflict")
    check(test("改成", "改好了成")[0] == "fact_conflict")
    check(test("三点", "三点", "三点") == ("use", "ambiguous"))
    check(test("苹果", "苹果", "好")[1] == "short")
    check(test("出门", "出家中", "以后门")[1] == "crosses_cut")
    check(test("出门", "出早门晚")[0] == "other_edits")
    check(test("出门", "出门")[0] == "no_growth")
    check(decide(row("出门"), [dict(hyp="出门三点", status="cap")])[0] == "unusable")
    check(decide(dict(row("出门"), first_stops=["repeat"]), [row("出门三点")])[1] == "first_stop")
    a, b = "甲带三斤菜。", "乙带五元钱。"
    clips = {"X": dict(ref=a), "Y": dict(ref=b)}
    pair = dict(case="sim", A="X", B="Y")
    serialized = (n5.canonical(pair) + "\n").encode()
    check(json.loads(verify_bytes(serialized, n5.digest(pair), plan=True)) == pair)
    try:
        verify_bytes(serialized, n5.digest(pair))
    except ValueError:
        pass
    else:
        raise ValueError("unexpected hash acceptance")
    data = {"sim_" + m: row("".join({"A": a, "B": b}[s] for s in seq if s.isupper()))
            for m, seq in n5.SEQUENCES.items()}
    data["sim_ab"] = row(a)
    data["sim_aba"] = row(a + a)
    baseline = n5.aggregate([n5.assess(pair, clips, data)])
    result = analyse(dict(pairs=[pair], clips=clips), data, baseline)
    for k in REGIMES:
        check(result[k]["order"]["units"]["improved"] == 1)
        check(result[k]["repeat"]["units"]["improved"] == 1)
        check(result[k]["silence"]["units"]["net"] == 0)
        check(result[k]["new_phantom_requests"] == 0 and not result[k]["net_target"])
    check(all(t not in json.dumps(result, ensure_ascii=False) for t in (a, b, "sim_ab")))
    check(changes([1, 0], [0, 1])["harmed"] == 1)
    return dict(self_test="pass", synthetic_only=True)


if __name__ == "__main__":
    phase = "arguments"
    try:
        check(sys.argv[1:] in ([], ["--self-test"]))
        phase = "pinned_code"
        load_code()
        phase = "synthetic" if len(sys.argv) == 2 else "pinned_N05_cache_or_aggregate"
        payload = selftest() if len(sys.argv) == 2 else run()
        print(json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")))
    except (Exception, KeyboardInterrupt):
        # Do not expose paths, identifiers, exception messages or transcript content.
        print(json.dumps(dict(error="precheck_failed", phase=phase)))
        sys.exit(1)
