"""Train-only CPU screen for short-to-long acoustic alignment.

python -B -u r3_align_count.py --selfcheck   # in-memory, synthetic rows only
python -B -u r3_align_count.py               # pinned inputs, aggregate JSON only

build_plan() returns (summary, plan_or_None). A plan exists only after all gates.
Each bag is (query train line, ((positive train line, negative train line), ...)).
Rebuild in memory and verify plan_sha256 before any subsequent acoustic experiment.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import unicodedata

import r3_order_count as o

JOB = Path("/root/autodl-tmp/tt_asr_R01")
AUD = JOB / "runs/R02_audit"
OUT = JOB / "runs/R03_AlignCount"
QUERY = "yubao_sentence"
MINIMUM = dict(held=64, held_no_prior=24, fit=256)
SEED = "R03-AlignCount-v1"
O01_SHA = "80aada8999697886c52d12d5b45d29aa8643c154c653257cb2e80d3317c127df"
INPUTS = {
    AUD/"train.ids": "0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188",
    AUD/"train_private.json": "92356e0be1507cf2cdee99f74437f6b73b57f52af6046189bdc63d58ee4c2ca8",
    JOB/"runs/R02_C1/lineage.json": "3762b8a1434219bce41529f4790c38c18dc1dc7913f1322233918290ae21bdfa",
    o.TRAIN: "f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


@dataclass(frozen=True, slots=True)
class Row:
    line: int
    source: str
    key: str
    widths: bytes
    voice: int
    seconds: float
    wave_sha: str
    prior: bool


def approved_rows():
    """Reproduce O01 metadata and J2 + C1 exposure. No waveform or model access."""
    check(Path.cwd().resolve() == JOB and Path(o.__file__).resolve() == JOB/"r3_order_count.py",
          "wrong_root")
    check(sha(Path(o.__file__)) == O01_SHA, "O01_driver_changed")
    for path, signature in INPUTS.items():
        check(path.resolve(strict=True) == path and sha(path) == signature, "training_input_signature")
    ids = list(map(int, (AUD/"train.ids").read_text(encoding="utf8").split()))
    take = set(ids)
    check(len(ids) == 125609 and ids == sorted(take) and digest(ids) == o.ALLOW_SHA, "allowlist")
    meta, times, people = {}, {}, {}
    for i, item in enumerate(o.train_metadata(AUD/"train_private.json"), 1):
        if i not in take:
            continue
        t = float(item[2])
        check(item[0] == i and t > 0 and math.isfinite(t) and len(item[3]) == 64, "train_meta")
        who = o.speaker(item[5], people) if item[1] in o.QUERY_SOURCES else 0
        meta[i] = (item[1], who, item[3])
        times[i] = t
    check(i == 129270 and times.keys() == take, "train_meta_population")
    history = json.loads((JOB/"runs/R02_C1/lineage.json").read_text(encoding="utf8"))
    check(all(type(k) is int and k in take for entry in history for k in entry[:2]), "parent_ids")
    prior = o.prior_membership(take, times, history)
    rows = {}
    with o.TRAIN.open("rb") as f:
        for i, raw in enumerate(f, 1):
            if i not in take:
                continue
            item = json.loads(raw)
            src, who, wave = meta[i]
            text = item["text"]
            check(item.get("split", "train") == "train" and text.startswith(o.TAG)
                  and text.count("<asr_text>") == 1 and "<|" not in text, "train_label")
            if src in o.QUERY_SOURCES:
                parts = Path(item["audio"]).relative_to(o.TRAIN.parent/"audio").parts[:-1]
                check(src in parts and ".." not in parts, "train_source")
            key, widths = o.script(text[len(o.TAG):])
            rows[i] = Row(i, src, key, widths, who, times[i], wave, i in prior)
    check(i == 129270 and rows.keys() == take, "train_population")
    return rows


def support(rows, terms):
    """O01 C exactly, restricted to the requested keys. No single-reader shortcut."""
    docs, readings, by_voice = {}, defaultdict(list), defaultdict(list)
    for i, r in rows.items():
        if r.source != "magic" or not r.voice or not r.key:
            continue
        by_voice[r.voice].append((r.seconds, i))
        if len(r.key) >= 8:
            if r.key not in docs:
                docs[r.key] = o.Doc(r.key, r.widths)
            docs[r.key].add(r.widths, r.voice, r.seconds)
            readings[r.key].append(i)
    for bank in by_voice.values():
        bank.sort()
    eligible, hits = defaultdict(o.Support), defaultdict(list)
    for key, doc in docs.items():
        for n in range(1, 6):
            for pos, term in doc.parts(n):
                if term in terms:
                    ctx = key[pos-2:pos] + key[pos+n:pos+n+2]
                    eligible[term].add(doc.mask, ctx)
                    if n > 1:
                        hits[term].extend((i, ctx) for i in readings[key])
    three = {t for t, stat in eligible.items() if stat.docs >= 3}
    speakers = {t for t in three if eligible[t].voices.bit_count() >= 3}
    c = {t for t, stat in eligible.items() if stat.critical() is not None}
    check(c == {t for t in speakers if len(eligible[t].contexts) >= 2}, "C_definition")
    info = dict(long_scripts=len(docs), known_magic_rows=sum(map(len, by_voice.values())),
                known_magic_speakers=len(by_voice))
    return c, hits, by_voice, info, dict(internal_unique=set(eligible), three_scripts=three,
                                        three_readers=speakers, two_contexts=c)


def donor(p, term, rows, bank, allowed):
    """Best feasible same-speaker donor. The 15% tolerance is relative to p."""
    entries = bank[p.voice]
    lo = bisect_left(entries, (p.seconds * .85 - 1e-9,))
    hi = bisect_right(entries, (p.seconds * 1.15 + 1e-9, math.inf))
    best = None
    for k in range(lo, hi):
        sec, i = entries[k]
        if i not in allowed:
            continue
        q = rows[i]
        diff = abs(len(q.key) - len(p.key))
        if (20 * diff > 3 * len(p.key) or abs(sec - p.seconds) > .15 * p.seconds + 1e-9
                or term in q.key or p.wave_sha == q.wave_sha):
            continue
        score = (abs(sec - p.seconds), diff, i)
        if best is None or score < best:
            best = score
    return None if best is None else best[-1]


def triple(edges):
    """Exact size-three bipartite matching. Each context fixes one normalized script
    for a given positive line, and distinct contexts imply distinct scripts."""
    match = {}

    def augment(ctx, used):
        for voice in sorted(edges[ctx]):
            if voice in used:
                continue
            used.add(voice)
            if voice not in match or augment(match[voice], used):
                match[voice] = ctx
                return True
        return False

    for ctx in sorted(edges):
        if augment(ctx, set()) and len(match) == 3:
            return tuple(edges[c][v] for v, c in sorted(match.items()))
    return None


def pairable(terms, queries, rows, hits, bank, allowed):
    stages = {s: set() for s in ("query", "three_contexts", "three_joint", "with_donors")}
    bags = {}
    for t in sorted(terms):
        query = [i for i in queries[t] if i in allowed]
        if not query:
            continue
        stages["query"].add(t)
        plain, paired = defaultdict(dict), defaultdict(dict)
        for i, ctx in sorted(hits[t]):
            if i in allowed:
                plain[ctx][rows[i].voice] = (i, None)
        if len(plain) < 3:
            continue
        stages["three_contexts"].add(t)
        if not triple(plain):
            continue
        stages["three_joint"].add(t)
        for i, ctx in sorted(hits[t]):
            p = rows[i]
            if i in allowed and p.voice not in paired[ctx]:
                j = donor(p, t, rows, bank, allowed)
                if j is not None:
                    paired[ctx][p.voice] = (i, j)
        pairs = triple(paired)
        if pairs:
            stages["with_donors"].add(t)
            bags[t] = (min(query, key=lambda i: digest([SEED, "query", i])), pairs)
    return bags, stages


def lines(bags):
    for query, pairs in bags:
        yield query
        for p, n in pairs:
            yield p
            yield n


def screen(rows, minimum=None):
    minimum = MINIMUM if minimum is None else minimum
    queries = defaultdict(list)
    for i, r in rows.items():
        if r.source == QUERY and 1 <= len(r.key) <= 5:
            queries[r.key].append(i)
    fresh = {t for t, ids in queries.items() if not any(rows[i].prior for i in ids)}

    def counts(keys, surviving=None):
        keys = set(keys)
        return dict(types=len(keys), no_prior=len(keys & fresh),
                    short_rows=sum(1 for t in keys for i in queries[t]
                                   if surviving is None or i in surviving),
                    by_width={str(n): sum(len(t) == n for t in keys) for n in range(1, 6)})

    c, hits, bank, pop, c_stages = support(rows, queries)
    multi = {t for t in c if len(t) > 1}
    available, stages = pairable(multi, queries, rows, hits, bank, rows.keys())
    ordered = sorted(available, key=lambda t: (digest([SEED, "term", t]), t))
    reserved = [t for t in ordered if t in fresh][:minimum["held_no_prior"]]
    selected = set(reserved)
    held = (reserved + [t for t in ordered if t not in selected])[:minimum["held"]]
    diagnostic = [available[t] for t in held]
    use = Counter(lines(diagnostic))
    texts = {rows[i].key for i in use}
    waves = {rows[i].wave_sha for i in use}
    excluded_wave = {i for i, r in rows.items() if r.wave_sha in waves}
    excluded_script = {i for i, r in rows.items() if r.key in texts}
    excluded_term = {i for i, r in rows.items() if any(t in r.key for t in held)}
    allowed = rows.keys() - (excluded_wave | excluded_script | excluded_term)
    # Re-match on the surviving rows, including alternative donors. Never reuse
    # a pre-isolation edge when another held term invalidates either endpoint.
    fit, after = pairable(set(available) - set(held), queries, rows, hits, bank, allowed)
    fitting = [fit[t] for t in ordered if t in fit]
    check(set(lines(fitting)) <= allowed and use.keys().isdisjoint(allowed), "row_leakage")
    check(len(held) == len(set(held)) and set(held).isdisjoint(fit), "term_leakage")
    measured = dict(held=len(held), held_no_prior=len(set(held) & fresh), fit=len(fitting))
    stop = [k for k, v in minimum.items() if measured[k] < v]
    plan = dict(held=diagnostic, held_no_prior=[t in fresh for t in held],
                fit=fitting, eligible_update_ids=sorted(allowed))
    summary = dict(
        population=dict(**pop, permitted=len(rows), prior=sum(r.prior for r in rows.values())),
        query=counts(queries), o01_c=counts(c), o01_c_multichar=counts(multi),
        o01_funnel={k: counts(v) for k, v in c_stages.items()},
        before_reservation={k: counts(v) for k, v in stages.items()},
        held=counts(held), remaining_before_isolation=counts(set(available) - set(held)),
        after_isolation={k: counts(v, allowed) for k, v in after.items()},
        exposure=dict(diagnostic_slots=sum(use.values()), distinct_diagnostic_rows=len(use),
                      max_diagnostic_uses=max(use.values(), default=0),
                      distinct_diagnostic_scripts=len(texts), distinct_diagnostic_waves=len(waves),
                      wave_exclusions=len(excluded_wave), script_exclusions=len(excluded_script),
                      term_exclusions=len(excluded_term), union_exclusions=len(rows)-len(allowed),
                      eligible_update_rows=len(allowed), distinct_fit_rows=len(set(lines(fitting)))),
        minimum=minimum, measured=measured, stop_reasons=stop, count_gate_pass=not stop,
        plan_sha256=digest(plan), may_run_frozen_probe=not stop, acoustic_probe_run=False)
    return summary, None if stop else plan


def build_plan():
    rows = approved_rows()
    summary, plan = screen(rows)
    pop = summary["population"]
    check((pop["known_magic_rows"], pop["known_magic_speakers"], pop["long_scripts"], pop["prior"])
          == (85905, 322, 59869, 116656), "O01_population")
    for group, expected in [("query", (1873, 1698, 72)), ("o01_c", (1490, 1320, 54))]:
        v = summary[group]
        check((v["short_rows"], v["types"], v["no_prior"]) == expected, "O01_reproduction")
    summary.update(
        schema=SEED, code_sha256=sha(Path(__file__)), o01_sha256=O01_SHA,
        inputs={p.name: h for p, h in INPUTS.items()}, allowlist_sha256=o.ALLOW_SHA,
        python=sys.version.split()[0], unicode=unicodedata.unidata_version,
        rule="O01 C then 2-5 Han, three joint distinct contexts/readers. One same-reader "
             "target-free control per support, duration and normalized length both within "
             "15% of positive. Hash-order holdout with first 24 no-prior slots. All sources "
             "exclude held scripts, wave hashes and any normalized occurrence of held terms.",
        caveats="No-prior concerns complete yubao short readings only. Unknown short speakers. "
                "Counts test feasibility only. Within-split reuse possible. No audio or model.")
    return summary, plan


def selfcheck():
    # One repeated query with partial parent exposure, one completely unexposed
    # query, an independent fit query, and a cross-source leakage decoy.
    rows = {}

    def add(label, who=0, seconds=4., src="magic", prior=False, wave=None):
        i = len(rows)+1
        key, widths = o.script(label)
        rows[i] = Row(i, src, key, widths, who, seconds, wave or str(i), prior)
        return i

    for k, term in enumerate(["山川", "海洋", "草木"]):
        add(term, src=QUERY, prior=k != 0)
        for j, c in enumerate(("甲乙丙", "子丑寅", "日月星")[k]):
            voice = k*3+j+1
            add(c*3+term+"丁戊己", voice)
            add(c*3+"庚辛壬癸子", voice, [3.4, 4., 4.6][j])
    add("海洋", src=QUERY)
    leaks = {add("甲山，川乙", src="other"), add("其他来源", src="other", wave="1"),
             add("甲甲甲庚辛壬癸子", src="other")}
    minimum = dict(held=1, held_no_prior=1, fit=2)
    stats, plan = screen(rows, minimum)
    check(plan is not None and stats["measured"] == minimum and stats["query"]["no_prior"] == 1,
          "synthetic_pass")
    check(plan["held"][0][0] == 1 and leaks.isdisjoint(plan["eligible_update_ids"]), "isolation")
    check(screen(dict(reversed(list(rows.items()))), minimum) == (stats, plan), "order_dependence")
    check(screen(rows)[1] is None and screen(rows)[0]["stop_reasons"] == list(MINIMUM), "gate")
    check(not any(r.key in json.dumps(stats, ensure_ascii=False) for r in rows.values()), "privacy")
    # The third context needs speaker 1. Greedy selection without re-routing fails.
    edges = {"a": {1: (1, 2), 2: (3, 4)}, "b": {3: (5, 6)}, "c": {1: (7, 8)}}
    check(set(triple(edges)) == {(3, 4), (5, 6), (7, 8)}, "augmenting_path")
    del edges["a"][2]
    check(triple(edges) is None, "speaker_reuse")
    p = add("甲乙目标丙丁戊己", 12)
    bad = [add("甲乙目标丙丁戊己", 12), add("甲乙丙丁戊己", 12),
           add("甲乙丙丁戊己庚辛", 12, 4.601)]
    check(donor(rows[p], "目标", rows, {12: sorted((rows[i].seconds, i) for i in bad)},
                rows.keys()) is None, "negative_controls")
    for voice in (13, 14, 15):
        c = chr(0x4e00 + voice)
        add(c*3+"日，月"+"丙丁戊", voice)
        add(c*3+"星辰星辰"+"戊己", voice)
    check(not support(rows, {"日月", "星辰"})[0], "boundaries")
    print("[PASS] O01 support, exact matching, controls, history, isolation, gate and replay")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        return selfcheck()
    os.umask(0o077)
    start = time.monotonic()
    summary, _ = build_plan()
    summary.update(seconds=round(time.monotonic()-start, 3), peak_MiB=o.ram_mib())
    check(OUT.resolve() == OUT, "output_root")
    OUT.mkdir(exist_ok=True)
    dest = OUT/"summary.json"
    check(not dest.is_symlink(), "output_symlink")
    temp = OUT/f"summary.{os.getpid()}.tmp"
    with temp.open("x", encoding="utf8") as f:
        json.dump(summary, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, dest)
    print("[AlignCount]", json.dumps(summary, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
