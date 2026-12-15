"""Offline, training-only audit of the one-donor R03 signal. No row-level exports.

From the experiment root:
    python -B r3_check_signal.py --partial
    python -B r3_check_signal.py
    python -B r3_check_signal.py --self-test        # synthetic, no input/output files
"""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path as P
import random
import re
import time
import unicodedata
import numpy as np

SIG = P("runs/R03_signal")
DEST = P("runs/R03_audit")
TRAIN = P("../tiantai_ready_1214/train.jsonl")
AUD = P("runs/R02_audit")
J = P("runs/R02_J2")
C = P("runs/R02_C1")
N = 125609
T = 129270
TRAIN_SHA = "f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b"
ADAPTER = "381d237960c159adf89d14a66a012520c09c6bd03122b70bceb0cf6efac062ec"
EXPECTED = {
    AUD/"train.ids": "0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188",
    J/"config.json": "35b41b78f257ca3bc15555568a8bd8d9268f98da26621fbd0db79beabf1998aa",
    C/"config.json": "11a0acaff9e4a8a05808ff5df4c27be6008e1bc8f6693fa61010f9a45f005c13",
    C/"lineage.json": "3762b8a1434219bce41529f4790c38c18dc1dc7913f1322233918290ae21bdfa",
    P("adapt.py"): "582eb99ce38ac53941bc7b3ed71a0274381f94f18f32bb3408498dc83af59e9a",
    P("r3_signal.py"): "9509e2b42be171b94524b4e111745d9133d74fa4f00b29313656c1fc975126e8",
    P("R02_metrics.py"): "2c10c0fc6669aeb26a4d2e1280464436da67dd586f0023fe4d798a303d7b558c",
}
MARKERS = ("neg", "correction", "approx", "number", "number_unit")


class AuditError(Exception):
    pass


def need(condition, code):
    if not condition:
        raise AuditError(code)


def sha(path):
    h = hashlib.sha256()
    with P(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def text_hash(obj):
    return hashlib.sha256(str(obj).encode()).hexdigest()


def recognized_speaker(s):
    s = str(s or "").strip().casefold()
    return "" if "unknown" in s or s in ("unk", "none", "未知", "null", "-") else s


def schedule(ids, meta, seed=3501):
    """Reconstruct the exact ordered plan and distinguish the two fallbacks."""
    buckets = defaultdict(list)
    for i in ids:
        buckets[int(meta[i-1][2]*1.5)].append(i)
    rng = random.Random(seed)
    batches = []
    for bucket, values in sorted(buckets.items()):
        rng.shuffle(values)
        size = 48 if bucket < 9 else 24 if bucket < 19 else 10
        batches.extend(values[j:j+size] for j in range(0, len(values), size))
    rng.shuffle(batches)
    pairs, fallback = [], {}
    for b in batches:
        for j, i in enumerate(b):
            key = meta[i-1][4]
            pool = buckets[int(meta[i-1][2]*1.5)]
            for label, options in (("batch", b[j+1:]+b[:j]), ("duration", pool), ("global", ids)):
                donor = next((v for v in options if meta[v-1][4] != key), None)
                if donor is not None:
                    break
            need(donor is not None and donor != i, "missing_donor")
            pairs.append((i, donor))
            fallback[i] = label
    return pairs, fallback


def j_order(ids, meta, seed, size):
    """First shuffled epoch of adapt.sample_at. The verified J2 ends within it."""
    order, groups, tail, blocks = list(ids), defaultdict(list), [], []
    random.Random(seed).shuffle(order)
    for i in order:
        groups[int(meta[i-1][2]*1.6)].append(i)
    for b in groups.values():
        cut = len(b)//size*size
        blocks.extend(b[j:j+size] for j in range(0, cut, size))
        tail.extend(b[cut:])
    blocks.extend(tail[j:j+size] for j in range(0, len(tail), size))
    random.Random(seed+89).shuffle(blocks)
    return [i for b in blocks for i in b]


def exposures(ids, meta):
    j, c, lineage = read(J/"config.json"), read(C/"config.json"), read(C/"lineage.json")
    ident = text_hash(json.dumps(ids))
    for run in (j, c):
        need(run["data"]["hashes"]["train"] == TRAIN_SHA and
             run["data"]["hashes"]["train_selected"] == ident and
             run["script_sha256"] == EXPECTED[P("adapt.py")], "wrong_ancestry")
        need(not run["args"]["text_cap"] and not run["args"]["sources"], "changed_row_order")
    args = j["args"]
    size = args["batch"]*args["accum"]
    parent_steps = c["data"]["parent"]["step"]
    need(parent_steps == args["steps"] == 3600 and size == 32, "wrong_parent_step")
    seq = j_order(ids, meta, args["seed"], size)[:parent_steps*size]
    need(len(seq) == len(set(seq)) == 115200, "j2_order")
    j_seen = set(seq)
    need(c["data"]["order"] == EXPECTED[C/"lineage.json"] and
         c["data"]["metrics_code"] == EXPECTED[P("R02_metrics.py")], "c1_lineage")
    ca = c["args"]
    need(ca["steps"]*ca["batch"]*ca["accum"] == len(lineage) == 15360, "c1_length")
    freq, paired, pool = Counter(), set(), set(ids)
    for item in lineage:
        need(len(item) in (1, 3) and all(type(i) is int and i in pool for i in item[:2]), "c1_members")
        freq.update(item[:2])
        if len(item) == 3:
            paired.update(item[:2])
    need(sum(freq.values()) == 18664 and len(freq) == 17761, "c1_replay")
    return j_seen, freq, paired, text_hash(seq)


def markers(ids, meta):
    # Use the original punctuation for exactly the C1 lexical screening rules.
    spec = importlib.util.spec_from_file_location("audited_r02_metrics", P("R02_metrics.py"))
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    pool = set(ids)
    out = np.zeros((T+1, len(MARKERS)), dtype=bool)
    h = hashlib.sha256()
    with TRAIN.open("rb") as rows:
        for i, raw in enumerate(rows, 1):
            h.update(raw)
            if i not in pool:
                continue
            t = json.loads(raw)["text"]
            prefix = "language Tiantai<asr_text>"
            need(t.startswith(prefix), "tag_format")
            t = t[len(prefix):]
            key = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", t.strip().lower()))
            need(meta[i-1][4] == key and key, "metadata_text_mismatch")
            nums, facts = mt.numbers(t)
            out[i] = [bool(x) for x in (mt.NEG.search(t), mt.CORR.search(t),
                                        mt.APPROX.search(t), nums, facts)]
    need(i == T and h.hexdigest() == TRAIN_SHA, "training_manifest_mismatch")
    return out


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def check_row(x, expected):
    """Check consistency despite cache precision (3 decimals token, 4/5 aggregate)."""
    need(type(x) is list and len(x) == 9, "shape")
    i, donor, body, gain, eos, high, size, values, shifts = x
    need(type(i) is int and type(donor) is int and (i, donor) == expected, "plan_order_or_duplicate")
    need(type(size) is int and 0 < size < 4096 and type(values) is list and type(shifts) is list
         and len(values) == len(shifts) == size, "token_count")
    need(all(map(finite, x[2:6])) and all(map(finite, values)) and all(map(finite, shifts)), "non_finite")
    need(min(values) >= 0 and min(body, eos, high) >= 0 and high <= 1, "invalid_loss")
    need(all(a+b >= -.0011 for a,b in zip(values, shifts)), "invalid_wrong_nll")
    for seq, avg in ((values, body), (shifts, gain)):
        need(abs(math.fsum(seq)/size-avg) <= .00052 + 2e-6*abs(avg), "impossible_average")
    lower = sum(a > 4 for a in values)/size
    upper = sum(a >= 4 for a in values)/size
    need(lower-.000051 <= high <= upper+.000051 and
         abs(high*size-round(high*size)) <= .000051*size, "impossible_high_loss_share")
    # Worst leave-one-token-out support for an adverse sign: remove most negative d.
    z = sorted(shifts)
    median = (z[(size-1)//2]+z[size//2])/2
    leave = (math.fsum(shifts)-z[0])/(size-1) if size > 1 else 0.
    return body, gain, eos, high, size, median, leave, lower != upper


def snapshot(stream, limit, partial, pairs):
    h = hashlib.sha256()
    out = np.empty((len(pairs), 8), dtype=np.float64)
    n = consumed = skipped = 0
    while consumed < limit:
        line = stream.readline(min(limit-consumed, 1 << 20))
        need(line and len(line) < 1 << 20, "changed_file_or_bad_line")
        if not line.endswith(b"\n"):
            need(partial and consumed+len(line) == limit, "truncated_final_record")
            skipped = len(line)
            break
        need(n < len(pairs), "extra_rows")
        try:
            out[n] = check_row(json.loads(line), pairs[n])
        except AuditError as exc:
            raise AuditError("record_%d_%s" % (n+1, exc)) from None
        h.update(line)
        consumed += len(line)
        n += 1
    need(partial or n == len(pairs), "incomplete_cache_use_partial")
    return out[:n], dict(rows=n, bytes=consumed, sha256=h.hexdigest(), trailing_partial_bytes=skipped)


def histogram(xs):
    return {str(k): int(v) for k, v in sorted(Counter(xs).items())}


def q3(x):
    return np.percentile(x, [10, 50, 90]).round(5).tolist() if x.size else None


def rounded(value):
    return round(float(value), 6)


def masks_for_thresholds(scores, groups):
    body, gain, _, _, size, median, leave, _ = scores.T
    # Exclude tiny rows from token-robust claims. Reserve uncalibrated small strata.
    cells = defaultdict(list)
    for ix, cell in enumerate(groups):
        cells[cell].append(ix)
    calibrated = np.zeros(len(scores), dtype=bool)
    upper_q = calibrated.copy()
    calibration = {}
    for name, indices in sorted(cells.items()):
        threshold = None
        if len(indices) >= 50:
            threshold = float(np.percentile(body[indices], 75))
            calibrated[indices] = True
            upper_q[indices] = body[indices] >= threshold
        calibration[name] = dict(n=len(indices), q75=threshold)
    robust = (size >= 4) & (median < -.001) & (leave < -.001)
    adverse = robust & (gain <= -.05)
    return {
        "counter_wins": gain < 0,
        "gain_near_zero": np.abs(gain) <= .05,
        "gain_le_negative_005": gain <= -.05,
        "body_at_least_4_tokens": size >= 4,
        "stable_adverse": adverse,
        "q75_available": calibrated,
        "q75_high_loss": upper_q,
        "eligible": calibrated & (size >= 4),
        "weak_proxy": adverse & upper_q,
        "sensitivity_margin_0": robust & upper_q & (gain < 0),
        "sensitivity_margin_020": robust & upper_q & (gain <= -.20),
        "high_loss_low_contrast": upper_q & (np.abs(gain) <= .05),
        "counter_wins_short": (size < 4) & (gain < 0),
        "high_loss_fraction_rounding_ambiguous": scores[:,7] == 1,
    }, calibration


def compare_rates(flag, a, b, strata):
    """Descriptive source x duration x body-length overlap. No IID significance."""
    groups = defaultdict(lambda: [0, 0, 0, 0])
    for cell, x, y, event in zip(strata, a, b, flag):
        g = groups[cell]
        g[0] += int(x)
        g[1] += int(y)
        g[2] += int(x and event)
        g[3] += int(y and event)
    left = right = support = k = n_a = n_b = 0
    for ax, bx, events_a, events_b in groups.values():
        if min(ax, bx) < 20:
            continue
        weight = min(ax, bx)
        support += weight
        left += weight * events_a / ax
        right += weight * events_b / bx
        k += 1
        n_a += ax
        n_b += bx
    return dict(cells=k, n_a=n_a, n_b=n_b, weight=support,
                a_rate=rounded(left/support) if support else None,
                b_rate=rounded(right/support) if support else None,
                a_minus_b=rounded((left-right)/support) if support else None)


def aggregate(scores, plan, fallback, meta, exposure, signals):
    n = len(scores)
    ids = [i for i, _ in plan[:n]]
    donors = [j for _, j in plan[:n]]
    base_totals = Counter(meta[i-1][1] for i,_ in plan)
    used = Counter(donors)
    summary = {
        "population_by_source": dict(base_totals),
        "prefix_by_source": dict(Counter(meta[i-1][1] for i in ids)),
        "population_donor_reuse": histogram(Counter(j for _,j in plan).values()),
        "population_fallback": dict(Counter(fallback.values())),
        "prefix_donor_reuse": histogram(used.values()),
        "prefix_fallback": dict(Counter(fallback[i] for i in ids)),
        "prefix_distinct_donors": len(used),
        "prefix_donors_not_yet_scored": len(set(used)-set(ids)),
    }
    if n == 0:
        return summary
    src = np.array([meta[i-1][1] for i in ids])
    donor_src = np.array([meta[j-1][1] for j in donors])
    sec = np.array([meta[i-1][2] for i in ids], dtype=float)
    donor_sec = np.array([meta[i-1][2] for i in donors], dtype=float)
    sp = [recognized_speaker(meta[i-1][5]) for i in ids]
    sp2 = [recognized_speaker(meta[i-1][5]) for i in donors]
    same_sp = np.array([bool(x and y and x==y) for x,y in zip(sp,sp2)])
    diff_sp = np.array([bool(x and y and x!=y) for x,y in zip(sp,sp2)])
    dur_delta = np.abs(sec-donor_sec)
    same_src = src==donor_src
    same_bin = (sec*1.5).astype(int) == (donor_sec*1.5).astype(int)
    summary["negative_control"] = dict(
        same_source=int(same_src.sum()), same_speaker_known=int(same_sp.sum()),
        different_speaker_known=int(diff_sp.sum()), speaker_unknown=int((~(same_sp | diff_sp)).sum()),
        outside_duration_bin=int((~same_bin).sum()), abs_duration_delta_seconds_p10_p50_p90=q3(dur_delta),
        max_abs_duration_delta=rounded(dur_delta.max()),
        duration_ratio_over_1_5=int((np.maximum(sec/donor_sec, donor_sec/sec) > 1.5).sum()),
        same_pcm=sum(meta[i-1][3] == meta[j-1][3] for i,j in plan[:n]),
        same_normalized_text=sum(meta[i-1][4] == meta[j-1][4] for i,j in plan[:n]),
        source_matrix={k:dict(Counter(map(str,donor_src[src==k]))) for k in sorted(base_totals)})
    j_seen, replay, pairs, _ = exposure
    j2 = np.array([i in j_seen for i in ids])
    c1 = np.array([replay[i] for i in ids])
    paired = np.array([i in pairs for i in ids])
    body, gain, eos, high, size = scores[:,:5].T
    width = np.array(["1", "2-3", "4-7", "8-15", "16+"])[np.searchsorted([1,3,7,15], size)]
    durations = np.array(["lt_1", "1_to_lt_3", "3_to_lt_8", "8_to_lt_15", "15_plus"])[np.searchsorted([1,3,8,15], sec, side="right")]
    cell = [str(x)+"|"+str(b) for x,b in zip(src,width)]
    flags, calibration = masks_for_thresholds(scores, cell)
    summary["q75_cells"] = calibration
    lang = signals[ids]
    text_freq = Counter(meta[i-1][4] for i,_ in plan)
    freq = np.array([text_freq[meta[i-1][4]] for i in ids])
    unique = freq == 1
    seen_text = {meta[i-1][4] for i in j_seen | set(replay)}
    seen_only_text = np.array([meta[i-1][4] in seen_text for i in ids]) & ~j2 & (c1 == 0)
    labels = {key:lang[:,idx] for idx,key in enumerate(MARKERS)}
    labels["any_signal"] = lang.any(axis=1)
    labels["no_signal"] = ~labels["any_signal"]
    histories = {"neither": ~j2 & (c1 == 0), "j2_only": j2 & (c1 == 0),
                 "c1_only": ~j2 & (c1 > 0), "both": j2 & (c1 > 0)}
    def record(mask, compact=False):
        ix = np.flatnonzero(mask)
        cnt = len(ix)
        result = dict(n=cnt, seconds=round(float(sec[ix].sum()),3), tokens=int(size[ix].sum()))
        if compact:
            for key in ("counter_wins","stable_adverse","eligible","weak_proxy"):
                result[key] = int(flags[key][ix].sum())
            result["gain_median"] = rounded(np.median(gain[ix])) if cnt>=10 else None
            return result
        result.update({k:int(v[ix].sum()) for k,v in flags.items()})
        hit = ix[flags["weak_proxy"][ix]]
        result.update(weak_seconds=round(float(sec[hit].sum()),3),
                      weak_tokens=int(size[hit].sum()), gain_sum=rounded(gain[ix].sum()),
                      gain_token_sum=rounded(gain[ix] @ size[ix]),
                      matched_nll_token_sum=rounded(body[ix] @ size[ix]))
        if cnt >= 10:
            result["quantiles_p10_p50_p90"] = {k:q3(v[ix]) for k,v in (
                ("body_nll", body), ("gain",gain), ("eos_nll",eos), ("fraction_nll_ge4",high))}
        return result
    def tab(table, compact=False):
        return {k:record(mask,compact) for k,mask in table.items()}
    summary["overall"] = record(np.ones(n, dtype=bool))
    by_source = {s:src==s for s in sorted(base_totals)}
    summary["source"] = tab(by_source)
    summary["history"] = tab(histories)
    summary["other_exposure"] = tab({
        "unseen_row_seen_normalized_text":seen_only_text,
        "unseen_row_unseen_normalized_text": histories["neither"] & ~seen_only_text,
        "c1_once":c1==1, "c1_multiple":c1>=2, "c1_paired":paired,
        "c1_never_paired_replayed":~paired & (c1>0),
        "one_reference_in_pool":unique, "two_to_five_in_pool":(freq>=2)&(freq<=5),
        "six_or_more_in_pool":freq>=6,
    })
    summary["language_signals"] = tab(labels)
    summary["token_length"] = tab({str(k):width==k for k in sorted(set(width))})
    summary["duration"] = tab({str(k):durations==k for k in sorted(set(durations))})
    summary["donor"] = tab({"same_source":same_src, "other_source":~same_src,
                           "same_known_speaker":same_sp, "other_known_speaker":diff_sp,
                           "speaker_unknown":~(same_sp|diff_sp), "duration_bin_fallback":~same_bin})
    summary["source_x_history"] = {s:tab({k:m & w for k,w in histories.items()},True)
                                    for s,m in by_source.items()}
    summary["source_x_signal"] = {s:tab({k:m & w for k,w in labels.items()},True)
                                   for s,m in by_source.items()}
    strata = list(zip(src,width,durations))
    summary["common_support"] = {}
    for name, ma, mb in (
        ("j2_only_vs_neither", histories["j2_only"], histories["neither"]),
        ("both_vs_j2_only", histories["both"], histories["j2_only"]),
        ("different_vs_same_source", ~same_src, same_src),
        ("marker_vs_none",labels["any_signal"],labels["no_signal"])):
        summary["common_support"][name] = {
            "counter_wins":compare_rates(flags["counter_wins"],ma,mb,strata),
            "weak_proxy_given_eligible":compare_rates(flags["weak_proxy"],ma&flags["eligible"],
                                                      mb&flags["eligible"],strata)}
    return summary


NOTES = {
    "target": "Training-only diagnostic. One distinct normalized transcript per donor comparison. No selection or label verdict.",
    "gain": "NLL(other audio | fixed target prefix) minus NLL(real audio | same prefix), in nats per target token, excluding EOS. Positive favors real audio. Counter wins means gain < 0.",
    "history": "Reconstructed first 3600 x 32 J2 rows and 480 x 32 C1 units. Counts include both source rows for a paired C1 unit. Neither is unexposed to these two runs at the row level only.",
    "eligible": "At least 4 body tokens and at least 50 scored rows in source x token-length cell. Short and rare strata remain in totals and separate diagnostics.",
    "stable_adverse": "At least 4 body tokens, mean gain <= -0.05, median token gain < -0.001, and largest leave-one-token-out mean < -0.001. Last two use rounded d.",
    "weak_proxy": "Stable adverse and matched NLL at or above the empirical 75th percentile within eligible source x length cell. Descriptive only. Use eligible denominator. Margin 0 and 0.20 vary mean-gain guard only.",
    "ambiguity": "Near-zero gain can reflect a highly predictable transcript. Counter evidence can reflect a poor donor or a rare authentic phrase. Prefix conditioning can hide absent content. No causal or absolute acoustic calibration.",
    "lexical": "C1 training transcript regex flags are overlapping proxies, not actual speech facts. Quantiles omitted when group n < 10. Counts are not speaker independent.",
    "common_support": "Compare within source x token-length x duration strata with >=20 rows in each arm. Weight per cell = smaller arm count. No inference of causality, IID effects or significance.",
    "coverage": "All rows in verified train.ids only. Rare/short exclusions upstream are outside this audit. The scored model may remember labels. Raw token arrays are rounded to 3 decimals. Donors may repeat and condition on source and speaker.",
    "partial": "Prefix at snapshot byte boundary, not an IID sample. Quantile thresholds and eligibility may change. A final full run is required.",
}


def run(partial=False):
    start = time.time()
    for path, value in EXPECTED.items():
        need(sha(path)==value, "changed_input_"+str(path))
    cfg = read(SIG/"config.json")
    need(cfg["seed"] == 3501 and cfg["model"] == ADAPTER and cfg["script"] == EXPECTED[P("r3_signal.py")]
         and cfg["utils"] == EXPECTED[P("adapt.py")] and cfg["ids"] == EXPECTED[AUD/"train.ids"], "score_config")
    ids = list(map(int, (AUD/"train.ids").read_bytes().split()))
    need(ids == sorted(set(ids)) and len(ids)==N and 1<=ids[0]<=ids[-1]<=T, "train_pool")
    meta = read(AUD/"train_private.json")
    need(len(meta)==T and all(meta[i-1][0]==i and finite(meta[i-1][2]) and
        0<meta[i-1][2]<=30 and meta[i-1][9] is True for i in ids), "metadata")
    expected_sources = read(J/"config.json")["data"]["counts"]["train"]
    need(Counter(meta[i-1][1] for i in ids)==expected_sources, "source_census")
    plan, fallback = schedule(ids, meta)
    need(text_hash(plan) == cfg["plan"] and len(plan) == N and
         {i for i,_ in plan} == set(ids), "donor_plan")
    exposure = exposures(ids, meta)
    with (SIG/"scores.jsonl").open("rb") as stream:
        limit = os.fstat(stream.fileno()).st_size
        scores, cache = snapshot(stream,limit,partial,plan)
        if not partial:
            need(os.fstat(stream.fileno()).st_size == limit, "cache_still_changing")
    signals = markers(ids,meta)
    result = aggregate(scores,plan,fallback,meta,exposure,signals)
    if not partial:
        final = read(SIG/"summary.json")
        need(final["state"]["step"] == final["state"]["total"] == N and
             set(final["groups"]) == set(expected_sources), "final_summary_incomplete")
        for src, row in final["groups"].items():
            local = result["source"][src]
            need(row["n"]==local["n"] and row["counter_wins"]==local["counter_wins"], "summary_count")
            q = np.array(list(local["quantiles_p10_p50_p90"].values())).T
            need(np.max(np.abs(q-np.array(row["p10_50_90"]))) <= .000061, "summary_quantiles")
        need(sha(SIG/"scores.jsonl")==cache["sha256"], "cache_changed_during_audit")
    need(read(SIG/"config.json")==cfg, "config_changed_during_audit")
    result.update(version=1, mode="partial" if partial else "final", population=N,
                  snapshot=cache, membership_sha256=exposure[3], plan_sha256=cfg["plan"],
                  adapter_sha256=ADAPTER, manifest_sha256=TRAIN_SHA,
                  verified_inputs={str(k):v for k,v in EXPECTED.items()},
                  metadata_sha256=sha(AUD/"train_private.json"), audit_sha256=sha(__file__),
                  config_sha256=sha(SIG/"config.json"), notes=NOTES, started=start, finished=time.time())
    if not partial:
        result["summary_sha256"] = sha(SIG/"summary.json")
    return result


def publish(result,partial):
    path = DEST/("signal_audit.partial.json" if partial else "signal_audit.json")
    need(not DEST.is_symlink(), "refuse_output_symlink")
    DEST.mkdir(exist_ok=True,mode=0o700)
    tmp = path.with_name(path.name+"."+str(os.getpid())+".tmp")
    with tmp.open("x", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, allow_nan=False, separators=(",",":"))
        fp.write("\n")
        fp.flush()
        os.fsync(fp.fileno())
    tmp.replace(path)
    print("[AUDIT]", result["mode"], result["snapshot"]["rows"], "of", N, str(path), sha(path))


def self_test():
    import io
    ids = list(range(1, 121))
    meta = [[i,"synthetic",3.,i,str(i),str(i%9)] for i in ids]
    plan, fallbacks = schedule(ids,meta)
    need(len(plan)==120 and all(x!=y for x,y in plan), "self_plan")
    need(set(j_order(ids,meta,1,32)) == set(ids), "self_order")
    raw = []
    for idx,(i,j) in enumerate(plan):
        v = [4.,4.,4.,4.] if idx<60 else [1.,1.,1.,1.]
        d = [-.2]*4 if idx<60 else [-1.,.2,.1,.1]
        x = [i,j,v[0],sum(d)/4,1.,int(idx<60),4,v,d]
        raw.append(json.dumps(x).encode()+b"\n")
    data = b"".join(raw)
    scores, stamp = snapshot(io.BytesIO(data),len(data),False,plan)
    need(stamp["rows"]==120, "self_snapshot")
    partial, tag = snapshot(io.BytesIO(data),len(data)-5,True,plan)
    need(len(partial)==119 and tag["trailing_partial_bytes"]>0, "self_partial")
    for bad in (data[:-1], raw[0]+data, data[1:]):
        try:
            snapshot(io.BytesIO(bad),len(bad),False,plan)
        except (AuditError, ValueError):
            continue
        raise AuditError("self_negative_control")
    signals = np.zeros((121, len(MARKERS)), dtype=bool)
    signals[1::2,0] = True
    report = aggregate(scores,plan,fallbacks,meta,(set(ids[:80]), Counter(ids[60:]), set(), ""),signals)
    need(report["overall"]["weak_proxy"] == 60 and report["overall"]["counter_wins"] == 120, "self_sign")
    need(report["history"]["both"]["n"] == 20, "self_history")
    json.dumps(report,allow_nan=False)
    print("[PASS] synthetic order, prefix, integrity, loss signs, one-token influence, strata and JSON")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--partial", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
        else:
            os.umask(0o077)
            publish(run(args.partial),args.partial)
    except AuditError as e:
        print("[AUDIT FAILED]", str(e), file=sys.stderr)
        raise SystemExit(2)
    except Exception as e:
        # Do not include input values, row text, paths or traceback locals in logs.
        tb = e.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        print("[AUDIT FAILED]", type(e).__name__, "line", tb.tb_lineno, file=sys.stderr)
        raise SystemExit(3)
