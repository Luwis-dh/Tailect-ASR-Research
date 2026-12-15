"""U01. CPU-only warning audit on four fixed, previously opened dev1 predictions.

Run from the project root with --sha F1=<hex> EC0=<hex> E3=<hex> vcontrol=<hex>.
The only output is a fresh runs/R03_U01/summary.json with aggregate counts.
--self-test uses synthetic data, a byte tokenizer and no project data files.

Unmarked risk is measured on all 487 rows, independent of eligibility to add
a warning. The two alternatives are independent, add at most one marker to
the unchanged display and never use a reference to choose a position.
Manuscript disagreements are proxies, not acoustic ground truth.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata

import r3_hint as loc

m = loc.m
FILES = {
    "F1": "R03_c_dev1_R03_F1_4000/pred.jsonl",
    "EC0": "R03_EC0_dev_512/new.jsonl",
    "E3": "R03_E3_dev_1280/new.jsonl",
    "vcontrol": "R03_same_dev1_vcontrol_best/pred.jsonl",
}
DEV1 = "16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8"
METRICS = "2c10c0fc6669aeb26a4d2e1280464436da67dd586f0023fe4d798a303d7b558c"
HINT = "b3d0331a698ff270f1f059cc329801de05cdaf6ff0f8ae23b4206971c3ec3b31"
VOCAB = "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
STATUSES = {"ok", "empty", "silent", "partial", "timeout", "error", "cap", "repeat"}
# Identical to engine.render. A token containing any of these belongs to the
# critical pool. The two pools are disjoint even when one token has many chars.
CRITICAL = "不没无别未非否错改约点时年月日号斤元零一二三四五六七八九十百千万两0123456789"
LIMITS = {"critical": .50, "ordinary": .25}
LABEL = "[不确定]"
RADIUS = 2
MIN_LOCAL_MISSES = 5
KINDS = ("number", "fact", "neg", "approx", "correction")
MISSES = tuple(k + "_miss" for k in KINDS) + ("drop6",)
EXTRAS = tuple(k + "_extra" for k in KINDS)
FIELDS = MISSES + EXTRAS
GROUPS = {"target": FIELDS, "omission": MISSES, "extra": EXTRAS, "edit": ("edit",)}
GROUPS.update({k: (k,) for k in FIELDS})


def check(value, why):
    if not value:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ratio(n, d):
    return round(n / d, 6) if d else None


def fixed_bytes(path, wanted):
    check(path.resolve() == path.absolute() and path.is_file(), "unapproved path")
    raw = path.read_bytes()
    check(sha(raw) == wanted, "input fingerprint mismatch")
    return raw


def parse_hashes(args):
    digests = {}
    for item in args:
        k, sep, digest = item.partition("=")
        check(sep and k in FILES and k not in digests and re.fullmatch("[a-f0-9]{64}", digest),
              "use one label=sha256 per named system")
        digests[k] = digest
    check(digests.keys() == FILES.keys(), "all four approved digests required")
    return digests


def parse_table(raw, roster):
    rows = {}
    signature = {}
    for line in raw.splitlines():
        try:
            r = json.loads(line)
            k = r["id"]
            check(k in roster and k not in rows, "bad identity")
            check(r["mode"] == "batch" and r["status"] in STATUSES, "bad output mode")
            check(r["group"] in loc.SOURCES and type(r["sec"]) in (int, float)
                  and 0 < r["sec"] <= 30.001, "unexpected metadata")
            check(all(type(r[f]) is str for f in ("a", "ref", "hyp")) and r["a"], "invalid strings")
            signature[k] = (r["a"], r["group"], r["sec"], r["ref"])
            rows[k] = {f: r.get(f) for f in ("ref", "hyp", "status", "pieces", "group")}
        except (ValueError, TypeError, KeyError, OverflowError, UnicodeError):
            raise ValueError("invalid or duplicate dev1 prediction") from None
    check(rows.keys() == roster, "incomplete dev1 table")
    return rows, signature


def read_four(digests):
    raw = fixed_bytes(Path("runs/R03_partition/dev1.ids"), DEV1)
    ids = list(map(int, raw.split()))
    check(len(ids) == 487 and ids == sorted(set(ids)), "dev1 roster")
    roster = {"validation-" + str(i) for i in ids}
    tables = {}
    prior = None
    for tag, relative in FILES.items():
        packed = fixed_bytes(Path("runs") / relative, digests[tag])
        tables[tag], sig = parse_table(packed, roster)
        check(prior is None or prior == sig, "audio or reference mismatch across systems")
        prior = sig
    return tables


def tokenizer():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="", USE_TORCH="0")
    import tokenizers
    import transformers
    from transformers import Qwen2TokenizerFast
    base = Path("/root/autodl-tmp/Qwen3-ASR-1.7B")
    fixed_bytes(base / "vocab.json", VOCAB)
    names = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
             "added_tokens.json", "special_tokens_map.json")
    hashes = {n: sha((base / n).read_bytes()) for n in names if (base / n).is_file()}
    tok = Qwen2TokenizerFast.from_pretrained(str(base), local_files_only=True, fix_mistral_regex=True)
    check(tok.is_fast and hashes["vocab.json"] == VOCAB, "training tokenizer unavailable")
    return tok, dict(files=hashes, tokenizer=type(tok).__name__, transformers=transformers.__version__,
                     tokenizers=tokenizers.__version__, fix_mistral_regex=True)


def marks(hyp):
    text = unicodedata.normalize("NFKC", hyp)
    return [len(m.norm(text[:z.start()])) for z in m.MARK.finditer(text)]


def advise(hyp, status, pieces, tok):
    """No reference, model tag, duration, source or row identity is available."""
    def skip(route):
        return route, dict.fromkeys(LIMITS)

    if marks(hyp):
        return skip("already_marked")
    if status != "ok" or not m.norm(hyp):
        return skip("empty_or_failed")
    if not isinstance(pieces, list) or len(pieces) != 1 or type(pieces[0]) is not dict:
        return skip("not_one_piece")
    p = pieces[0]
    if p.get("status") != "ok" or p.get("empty"):
        return skip("piece_failed")
    if (p.get("used_parts") or p.get("whole_hyp") is not None or p.get("recovered")
            or p.get("restored_from_empty") or p.get("first_stop") or p.get("retry_status")):
        return skip("replaced_or_retried")
    if p.get("raw") != hyp or p.get("hyp") != hyp:
        return skip("display_mismatch")
    ids, probs = p.get("token_ids"), p.get("prob")
    if not (type(ids) is list and ids and type(probs) is list and len(ids) == len(probs)
            and p.get("tokens", len(ids)) == len(ids)):
        return skip("missing_diagnostics")
    if not all(type(i) is int and 0 <= i < len(tok) for i in ids):
        return skip("invalid_token")
    if not all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in probs):
        return skip("invalid_probability")
    decode = lambda seq: tok.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if decode(ids) != hyp:
        return skip("tokenizer_mismatch")
    best = dict.fromkeys(LIMITS)
    for i, prob in enumerate(probs):
        if prob >= LIMITS["critical"]:
            continue
        part = tok.decode([ids[i]], skip_special_tokens=True)
        if not any(c.isalnum() for c in part) and "\ufffd" not in part:
            continue
        key = "critical" if any(c in CRITICAL for c in part) else "ordinary"
        if prob < LIMITS[key] and (best[key] is None or prob < best[key][0]):
            best[key] = (prob, i, "\ufffd" in part)
    for name, pick in best.items():
        if pick is None:
            continue
        _, i, fragment = pick
        prev = decode(ids[:i]).rstrip("\ufffd")
        pos = len(prev)
        if not hyp.startswith(prev) or pos >= len(hyp.rstrip()):
            return skip("unresolved_token_boundary")
        # Display insertion only. The two alternatives never feed into one another.
        candidate = hyp[:pos] + LABEL + hyp[pos:]
        index = len(m.norm(prev))
        check(candidate[:pos] + candidate[pos + len(LABEL):] == hyp and
              m.norm(candidate) == m.norm(hyp) and marks(candidate) == [index],
              "additive marker invariant")
        best[name] = dict(index=index, fragment=fragment)
    return "eligible", best


def observe(r, tok):
    hyp = r["hyp"]
    # Freeze both actions first. Only then bring in the reference.
    route, added = advise(hyp, r["status"], r["pieces"], tok)
    old = marks(hyp)
    check(not old or not any(added.values()), "changed a previously warned output")
    ev = loc.deviations(r["ref"], hyp, r["status"])
    # R02 counts a long deletion as a binary row flag. Record every maximal
    # run's projected start for the diagnostics and verify the binary flag.
    a, b = m.norm(r["ref"]), m.norm(hyp)
    ops, _, bd = m.align(a, b)
    runs = [bd[q.start()] for q in re.finditer("D{6,}", ops)]
    check(bool(runs) == bool(ev["drop6"]), "long deletion disagreement")
    ev["drop6"] = runs
    sites = {k: [pos for field in fields for pos in ev[field]] for k, fields in GROUPS.items()}
    check(all(0 <= i <= len(b) for indices in sites.values() for i in indices), "invalid projection")
    return dict(old=old, inside=[i for i in old if 0 < i < len(b)], length=len(b),
                route=route, added=added, sites=sites, exact=a == b,
                verbatim=r["ref"] == hyp, source=r["group"], failed=r["status"] != "ok")


def near(i, sites):
    return any(abs(i - j) <= RADIUS for j in sites)


def old_local(r, field, inside=False):
    # Standalone [inaudible] contains no locatable content.
    return bool(r["length"]) and any(near(i, r["sites"][field]) for i in r["inside" if inside else "old"])


def hit(r, method, field):
    add = r["added"][method]
    return add is not None and near(add["index"], r["sites"][field])


def coverage(rows, field):
    affected = [r for r in rows if r["sites"][field]]
    plain = [r for r in affected if not r["old"]]
    old_near = sum(old_local(r, field) for r in affected)
    rec = dict(rows=len(affected), old_no_mark=len(plain), old_near2=old_near,
               old_internal_near2=sum(old_local(r, field, True) for r in affected),
               old_marked_but_not_near2=len(affected) - len(plain) - old_near,
               old_no_local=len(affected) - old_near,
               unmarked_eligible=sum(r["route"] == "eligible" for r in plain))
    # Number and number+unit overlap. Never add the counts of different
    # categories together to estimate independent affected events.
    if field in FIELDS:
        rec.update(events=sum(len(r["sites"][field]) for r in affected),
                   old_no_mark_events=sum(len(r["sites"][field]) for r in plain),
                   old_near2_events=sum(near(i, r["old"]) for r in affected if r["length"]
                                        for i in r["sites"][field]))
    for method in LIMITS:
        chosen = [r for r in plain if r["added"][method] is not None]
        local = sum(hit(r, method, field) for r in chosen)
        post = dict(added=len(chosen), gained_near2=local, post_near2=old_near + local,
                    still_no_mark=len(plain) - len(chosen), still_no_local=len(affected) - old_near - local,
                    gain_among_unmarked=ratio(local, len(plain)))
        if field in FIELDS:
            post["gained_near2_events"] = sum(abs(r["added"][method]["index"] - i) <= RADIUS
                                              for r in chosen for i in r["sites"][field])
        rec[method] = post
    return rec


def method_stats(rows, method):
    chosen = [r for r in rows if r["added"][method] is not None]
    total = len(chosen)
    local = sum(hit(r, method, "target") for r in chosen)
    omission = sum(hit(r, method, "omission") for r in chosen)
    zero = sum(r["exact"] for r in chosen)
    unrelated = sum(not r["sites"]["target"] for r in chosen)
    remote = total - local - unrelated
    check(remote >= 0, "invalid attribution")
    gate = dict(enough_newly_localized_omission_rows=omission >= MIN_LOCAL_MISSES,
                at_least_half_near_target=total > 0 and 2 * local >= total,
                more_target_hits_than_zero_edit_alerts=local > zero)
    return dict(added=total, added_rate=ratio(total, len(rows)),
                post_marked_rows=sum(bool(r["old"]) for r in rows) + total,
                post_mark_count=sum(len(r["old"]) for r in rows) + total,
                zero_edit_alerts=zero, verbatim_exact_alerts=sum(r["verbatim"] for r in chosen),
                target_near2=local, target_near2_per_alert=ratio(local, total),
                omission_near2=omission, extra_near2=sum(hit(r, method, "extra") for r in chosen),
                any_edit_near2=sum(hit(r, method, "edit") for r in chosen),
                no_target_in_row=unrelated, target_only_far=remote, not_near_target=total - local,
                prefix_alerts=sum(r["added"][method]["index"] == 0 for r in chosen),
                split_byte_alerts=sum(r["added"][method]["fragment"] for r in chosen),
                gate=gate, continue_for_listening_only=all(gate.values()))


def paired(flags):
    counts = Counter(flags)
    return dict(both=counts[True, True], left_only=counts[True, False],
                right_only=counts[False, True], neither=counts[False, False])


def summarize(rows):
    rows = list(rows)
    both = [r for r in rows if all(r["added"].values())]
    old_unmarked = [r for r in rows if not r["old"]]
    comparison = dict(left="critical", right="ordinary", both_added=len(both),
                      different_position=sum(r["added"]["critical"]["index"] != r["added"]["ordinary"]["index"]
                                             for r in both))
    for field in ("target", "omission"):
        comparison[field] = paired((hit(r, "critical", field), hit(r, "ordinary", field))
                                   for r in old_unmarked if r["sites"][field])
    sources = {}
    for key in sorted({r["source"] for r in rows}):
        group = [r for r in rows if r["source"] == key]
        sources[key] = dict(n=len(group), target=coverage(group, "target"), omission=coverage(group, "omission"))
    return dict(n=len(rows), failed=sum(r["failed"] for r in rows),
                old_marked_rows=len(rows) - len(old_unmarked), old_mark_count=sum(len(r["old"]) for r in rows),
                old_unmarked_zero_edit=sum(r["exact"] for r in old_unmarked),
                eligible_zero_edit=sum(r["route"] == "eligible" and r["exact"] for r in rows),
                routes=dict(Counter(r["route"] for r in rows)),
                coverage={field: coverage(rows, field) for field in GROUPS},
                methods={name: method_stats(rows, name) for name in LIMITS},
                comparison=comparison, by_source=sources)


def contrast(left, right):
    # Same recording denominator throughout. The two systems' disagreements
    # need not occur at the same position, even for a shared event category.
    check(left.keys() == right.keys(), "unpaired rows")
    out = {}
    for field in GROUPS:
        if field == "edit":
            continue
        def flag(r, kind):
            if not r["sites"][field]:
                return False
            if kind == "unmarked":
                return not r["old"]
            if old_local(r, field):
                return False
            return kind == "unlocalized" or not hit(r, kind, field)
        out[field] = {kind: paired((flag(left[k], kind), flag(right[k], kind)) for k in left)
                      for kind in ("unmarked", "unlocalized", *LIMITS)}
    return out


def assess(tables, tok):
    observed = {tag: {k: observe(r, tok) for k, r in table.items()} for tag, table in tables.items()}
    results = {tag: summarize(table.values()) for tag, table in observed.items()}
    pairs = {tag: contrast(table, observed["vcontrol"]) for tag, table in observed.items() if tag != "vcontrol"}
    verdict = {}
    for method in LIMITS:
        stop = [k for k, v in results.items() if not v["methods"][method]["continue_for_listening_only"]]
        verdict[method] = dict(failed_systems=stop, action="withdraw_general_recommendation" if stop
                               else "listen_independently_before_any_use")
    return dict(models=results, paired_vs_vcontrol=pairs, verdict=verdict)


def run(args):
    digests = parse_hashes(args.sha)
    check(sha(Path(m.__file__).read_bytes()) == METRICS and sha(Path(loc.__file__).read_bytes()) == HINT,
          "unexpected metrics or localization code")
    folder = args.out
    check(folder.parent == Path("runs") and re.fullmatch("R03_U01(?:_[A-Za-z0-9]+)?", folder.name)
          and folder.resolve() == folder.absolute() and not folder.exists(), "fresh U01 directory required")
    data = read_four(digests)
    tok, identity = tokenizer()
    report = assess(data, tok)
    report.update(protocol="R03_U01_v1", scope="dev1", n=487,
        identity=dict(driver=sha(Path(__file__).read_bytes()), roster=DEV1, predictions=digests,
                      metrics=METRICS, localization=HINT, tokenizer=identity),
        policy=dict(engine_weak=.12, engine_critical=.28, critical_chars=CRITICAL, cutoffs=LIMITS,
                    selection="lowest probability per pool strictly below cutoff, earliest tie",
                    ordinary="noncritical content token or byte fragment by engine.render",
                    alternatives="independent additions, at most one each on originally unmarked eligible rows",
                    radius=RADIUS, coordinate="normalized output, projected gap for omissions, event onset for extras",
                    baseline="all rows, both original warning types, no local credit for empty output",
                    target="union of numeric, value+unit, negation, approximation, correction and long deletion",
                    omission="union of missed reference events and maximal deletion runs >=6",
                    unit="recording unless events explicitly named, overlapping categories are not additive",
                    paired="left is named candidate, right vcontrol, method keys count residual unlocalized risk",
                    minimum_new_local_omissions=MIN_LOCAL_MISSES,
                    continuation="every model must pass all three checks, for independent listening only",
                    limitation="Repeated dev1 analysis. Manuscript proxies and proximity are not audio truth, "
                               "calibration, restored words or proof of a usable warning."))
    for tag, r in report["models"].items():
        check(r["routes"].get("eligible", 0) > 0, "no verifiable eligible rows for " + tag)
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    folder.mkdir(mode=0o700)
    with (folder / "summary.json").open("xb") as f:
        f.write(payload)
    for tag, r in report["models"].items():
        print("[U01]", tag, "original_target", r["coverage"]["target"]["rows"],
              "unmarked", r["coverage"]["target"]["old_no_mark"],
              "original_near2", r["coverage"]["target"]["old_near2"])
        for method, a in r["methods"].items():
            print(method, "added", a["added"], "zero_edit", a["zero_edit_alerts"],
                  "target_near2", a["target_near2"], "omission_near2", a["omission_near2"])
    print("[U01 SUMMARY]", sha(payload), report["verdict"])


def selftest():
    class Fake:
        chars = ["三", "四", "点", "到", "了", "。", "不", "别", "上", "下", "甲", "乙", "丙", "丁", "戊", "己", "庚"]
        def __len__(self):
            return len(self.chars)
        def decode(self, ids, **kwargs):
            return "".join(self.chars[i] for i in ids)
    tok = Fake()
    def make(text, ref=None, ps=None):
        ids = [tok.chars.index(c) for c in text]
        p = dict(raw=text, hyp=text, token_ids=ids, prob=ps or [.9] * len(ids), status="ok", tokens=len(ids))
        return dict(ref=text if ref is None else ref, hyp=text, status="ok", group="magic", pieces=[p])
    a = make("四点到了。", "三点到了。", [.4, .4, .20, .92, .01])
    b = make("到了", "不到了", [.19, .8])
    c = make("四点到了", ps=[.5, .50, .25, .9])
    d = make("四点到", "三点到", [.41, .88, .9])
    d["hyp"] = "[不确定]" + d["hyp"]
    e = make("四点了", "三点了", [.31, .80, .24])
    e["pieces"][0]["used_parts"] = True
    f = make("四点", ps=[.3, .9])
    g = make("到了", "甲乙丙丁戊己庚到了", [.2, .7])
    rows = [a, b, c, d, e, f, g]
    before = json.dumps(rows)
    vals = [observe(r, tok) for r in rows]
    check(json.dumps(rows) == before, "input mutated")
    check(vals[0]["added"]["critical"]["index"] == 0 and
          vals[0]["added"]["ordinary"]["index"] == 2, "separate pools or tie order")
    check(not any(vals[2]["added"].values()), "strict cutoffs")
    check(vals[3]["route"] == "already_marked" and vals[4]["route"] == "replaced_or_retried", "guards")
    check(observe({**a, "ref": "乙", "group": "scene"}, tok)["added"] == vals[0]["added"], "label dependence")
    r = summarize(vals)
    check(r["methods"]["critical"]["added"] == 2 and r["methods"]["critical"]["zero_edit_alerts"] == 1,
          "correct answer cost")
    check(r["coverage"]["fact_miss"]["old_no_mark"] == 2 and r["coverage"]["fact_miss"]["old_near2"] == 1,
          "value and unit localization")
    check(r["coverage"]["neg_miss"]["ordinary"]["gained_near2"] == 1
          and r["coverage"]["drop6"]["ordinary"]["gained_near2"] == 1, "missed targets")
    bad = make("四点到")
    bad["pieces"][0]["raw"] = "四点到 "
    check(observe(bad, tok)["route"] == "display_mismatch", "require exact display")
    bad["pieces"].append(dict())
    check(observe(bad, tok)["route"] == "not_one_piece", "one piece only")
    q = {str(i): x for i, x in enumerate(rows)}
    out = assess({t: q for t in FILES}, tok)
    check(all(v["failed_systems"] for v in out["verdict"].values()), "gate")
    check("四点" not in json.dumps(out, ensure_ascii=False), "redaction")
    sample = dict(a="synthetic", sec=2, id="validation-1", mode="batch", **a)
    raw = json.dumps(sample).encode() + b"\n"
    parse_table(raw, {"validation-1"})
    for data, roster in ((raw + raw, {"validation-1"}), (raw, {"validation-2"}), (raw, {"validation-1","validation-2"})):
        try:
            parse_table(data, roster)
        except ValueError:
            continue
        raise AssertionError("malformed roster accepted")
    print("[U01 PASS] synthetic roster guards, strict bounds, pairing, localization, preservation and redaction")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sha", nargs="+", default=[], metavar="MODEL=SHA256")
    ap.add_argument("--out", type=Path, default=Path("runs/R03_U01"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return selftest()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
