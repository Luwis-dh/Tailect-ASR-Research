"""A02. Descriptive cross-context matching on R02-exposed TRAIN words only.

python -B -u r3_align_describe.py --selfcheck   # CPU, in-memory synthetic
python -B -u r3_align_describe.py               # run/resume in the R03 job root

Use the existing single-GPU lock and O02 environment. Requires pinned O01,
O02, AlignCount modules and the original aggregate count receipt. The failed
AlignCount gates stand. No training, held audio, decoder, or validation calls.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import r3_align_count as ac
import r3_order_probe as op
from r3_order_count import check
import numpy as np
import torch
import torch.nn.functional as F

SCHEMA = "R03-A02-v1"
OUT = ac.JOB/"runs/R03_A02"
COUNT_SHA = "9309892b16d1f35edc27d796642803319960a1817a67fab14543c27ab283616a"
O02_SHA = "da69116d29c28ce50da714b93bb7757b6951855be88eb5386113226f8549a946"
PLAN_SHA = "b6d584103f44f9e91776f7c856245a61ed0dfa9c833d5f3abb9bf5fc2241f74d"
MAX_WORDS = 128
DRAWS, SEED = 10000, 3121502
CONDITIONS = ("ordered", "reversed", "mismatched")
TEMP = .05
PAUSE = False


def pause(*_):
    global PAUSE
    PAUSE = True


def select(rows):
    """Rebuild the original reservation exactly. Only non-held seen bags leave here."""
    queries = defaultdict(list)
    for i, r in rows.items():
        if r.source == ac.QUERY and 1 <= len(r.key) <= 5:
            queries[r.key].append(i)
    fresh = {t for t, ids in queries.items() if not any(rows[i].prior for i in ids)}
    c, hits, bank, _, _ = ac.support(rows, queries)
    possible, _ = ac.pairable({t for t in c if len(t) > 1}, queries, rows, hits, bank, rows.keys())
    order = sorted(possible, key=lambda t: (ac.digest([ac.SEED, "term", t]), t))
    reserved = [t for t in order if t in fresh][:ac.MINIMUM["held_no_prior"]]
    held = (reserved + [t for t in order if t not in reserved])[:ac.MINIMUM["held"]]
    excluded = [possible[t] for t in held]
    blocked = set(ac.lines(excluded))
    waves = {rows[i].wave_sha for i in blocked}
    scripts = {rows[i].key for i in blocked}
    allowed = {i for i, r in rows.items() if r.wave_sha not in waves and r.key not in scripts
               and not any(t in r.key for t in held)}
    fit, _ = ac.pairable(set(possible)-set(held), queries, rows, hits, bank, allowed)
    replay = ac.digest(dict(held=excluded, held_no_prior=[t in fresh for t in held],
                            fit=[fit[t] for t in order if t in fit], eligible_update_ids=sorted(allowed)))
    check(replay == PLAN_SHA and (len(held), len(fit)) == (64, 229), "count_replay")
    eligible = [t for t, (q, _) in fit.items() if rows[q].prior]
    keys = sorted(eligible, key=lambda t: (ac.digest([SCHEMA, "term", t]), t))[:MAX_WORDS]
    bags = [fit[t] for t in keys]
    ids = list(ac.lines(bags))
    check(len(bags) >= 2 and set(ids) <= allowed and blocked.isdisjoint(ids), "held_leakage")
    for t, (q, pairs) in zip(keys, bags):
        check(t == rows[q].key and 2 <= len(t) <= 5 and rows[q].prior and len(pairs) == 3,
              "query_exposure")
        check(len({rows[p].voice for p, _ in pairs}) == 3 and
              all(rows[p].voice == rows[n].voice != 0 and t in rows[p].key
                  and t not in rows[n].key for p, n in pairs), "pair_contract")
    info = dict(pool=len(fit), exposed=len(eligible), selected=len(bags), distinct_rows=len(set(ids)),
                distinct_pcm=len({rows[i].wave_sha for i in ids}), slots=len(ids),
                seen_positive=sum(rows[p].prior for _, pairs in bags for p, _ in pairs),
                seen_negative=sum(rows[n].prior for _, pairs in bags for _, n in pairs),
                known_long_readers=len({rows[p].voice for _, pairs in bags for p, _ in pairs}),
                widths=dict(Counter(str(len(t)) for t in keys)), selection_sha256=ac.digest(bags))
    return bags, info


def audio_map(bags):
    ids = set(ac.lines(bags))
    paths = {}
    root = ac.o.TRAIN.parent/"audio"
    with ac.o.TRAIN.open("rb") as f:
        for i, line in enumerate(f, 1):
            if i in ids:
                p = Path(json.loads(line)["audio"])
                check(p.resolve(strict=True).is_relative_to(root.resolve(strict=True)), "audio_root")
                paths[i] = p
    check(ids == paths.keys(), "path_set")
    return paths


def waveform(path, row):
    """O02 mono/resampling, plus R02 audit PCM checks on the exact samples used."""
    import soundfile as sf
    import soxr
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    check(0 < len(x) <= 30*sr and np.isfinite(x).all(), "audio_shape")
    check(hashlib.sha256(str((sr, x.shape)).encode()+x.tobytes()).hexdigest() == row.wave_sha,
          "pcm_identity")
    y = x.mean(1)
    if x.shape[1] > 1 and y.std() < .12*x.std():
        y = x[:, x.std(axis=0).argmax()]
    if sr != 16000:
        y = soxr.resample(y, sr, 16000)
    check(abs(len(y)/16000-row.seconds) < .1, "resample_duration")
    return y


def active(wave, frames):
    """O02's 100 mel hops -> 13 frames, including its shorter last interval."""
    x = np.pad(wave, (0, (-len(wave)) % 160))
    k = np.arange(len(frames)+1)
    edges = np.minimum(len(x), 160*(100*(k//13)+8*(k%13)))
    check(np.all(np.diff(edges) > 0) and edges[-1] == len(x), "energy_edges")
    power = np.diff(np.r_[0., np.cumsum(x.astype(np.float64)**2)][edges])/np.diff(edges)
    keep = np.flatnonzero((power >= power.max()*.001) & (power > 0))
    x = frames.detach().to(device="cpu", dtype=torch.float32)
    check(x.ndim == 2 and torch.isfinite(x).all(), "invalid_encoded_frames")
    return x[keep], keep


def encode(model, rows, paths, ids):
    waves = [waveform(paths[i], rows[i]) for i in ids]
    values = op.encode(model, waves)
    check(len(values) == len(ids), "encoded_count")
    return [active(w, a.frames) for w, a in zip(waves, values)]


def groups(x):
    if len(x) < 4:
        return None
    pieces = torch.tensor_split(x.double(), 4)
    return F.normalize(torch.stack([y.mean(0) for y in pieces]), dim=1)


def scores(query, long):
    """Mean four-bin cosine, then .05 log-mean-exp over original spans <=16.

    Each interval uses 4..16 active frames. Original span is also <=16 frames.
    Low-energy bins cannot concatenate disconnected long stretches. Identical
    active intervals (differing only by silent edges) are counted once.
    """
    x, keep = long
    starts, ends = [], []
    for width in range(4, min(16, len(x))+1):
        start = np.flatnonzero(keep[width-1:]-keep[:len(x)-width+1] < 16)
        starts.append(start)
        ends.append(start+width)
    if not starts or not sum(map(len, starts)):
        return None
    i = torch.from_numpy(np.concatenate(starts))[:, None]
    n = torch.from_numpy(np.concatenate(ends))[:, None] - i
    # Same split rule as torch.tensor_split. Cosine ignores positive bin length.
    j = torch.arange(5)[None, :]
    edges = i + (n//4)*j + torch.minimum(j, n % 4)
    prefix = F.pad(x.double().cumsum(0), (0, 0, 1, 0))
    # Compute bin norms using a Gram matrix, without materialising W x 4 x D.
    gram = prefix @ prefix.T
    a, b = edges[:, :-1], edges[:, 1:]
    norm = (gram[b,b] + gram[a,a] - 2*gram[a,b]).clamp_min(0).sqrt().clamp_min(1e-12)
    dots = torch.einsum("td,ckd->tck", prefix, query.double())
    idx = torch.arange(4)
    cosine = (dots[b, :, idx] - dots[a, :, idx])/norm[:, :, None]
    value = cosine.mean(1)
    check(torch.isfinite(value).all() and value.abs().max() < 1.0001, "cosine_bounds")
    return TEMP*(torch.logsumexp(value/TEMP, dim=0) - math.log(len(value)))


def wrong_queries(keys, documents, counts):
    """Selected short queries only. Resolve equal distances by the fixed hash order."""
    choices = []
    for i, docs in enumerate(documents):
        valid = [j for j, k in enumerate(keys) if i != j and all(k not in t for t in docs)]
        check(valid, "no_wrong_query")
        choices.append(min(valid, key=lambda j: (abs(counts[j]-counts[i]), j)))
    return choices


def one(short, wrong, longs):
    # Same comparison population for all controls. A missing window always ties.
    check(len(longs) == 6, "triple_count")
    if short is None or wrong is None:
        return np.ones((3, 3), dtype=np.int64), 3
    query = torch.stack([short, short.flip(0), wrong])
    out, invalid = [], 0
    for pos, neg in zip(longs[::2], longs[1::2]):
        p, n = scores(query, pos), scores(query, neg)
        if p is None or n is None:
            invalid += 1
            out.append([1, 1, 1])
        else:
            out.append([2 if v > 1e-9 else 0 if v < -1e-9 else 1 for v in (p-n).tolist()])
    return np.asarray(out, dtype=np.int64), invalid


def fresh(binding):
    return dict(binding=binding, completed=0, histogram={}, ties=[0, 0, 0],
                invalid_pairs=0, compute_seconds=0.)


def update(state, values, invalid):
    check(values.shape == (3, 3) and np.isin(values, [0, 1, 2]).all(), "compare_matrix")
    key = "".join(map(str, values.sum(0)))
    hist = state["histogram"]
    hist[key] = hist.get(key, 0)+1
    state["completed"] += 1
    state["invalid_pairs"] += invalid
    state["ties"] = (np.asarray(state["ties"])+(values == 1).sum(0)).tolist()


def receipt(state):
    return dict(state=state, sha256=ac.digest(state))


def restore(envelope, binding, target):
    state = envelope["state"]
    check(envelope == receipt(state) and state["binding"] == binding, "checkpoint_identity")
    n, hist = state["completed"], state["histogram"]
    check(0 <= n <= target and sum(hist.values()) == n and
          all(len(k) == 3 and set(k) <= set("0123456") and type(v) is int and v > 0
              for k, v in hist.items()), "checkpoint_histogram")
    check(len(state["ties"]) == 3 and all(0 <= state["invalid_pairs"] <= t <= 3*n
          for t in state["ties"]), "checkpoint_ties")
    return state


def aggregate(state):
    hist = state["histogram"]
    x = np.repeat(np.asarray([list(map(int, k)) for k in sorted(hist)], dtype=float),
                  [hist[k] for k in sorted(hist)], axis=0)/6.
    n = len(x)
    check(n == state["completed"] and n > 0, "bootstrap_population")
    metrics = [*CONDITIONS, "ordered_minus_half", "ordered_minus_reversed", "ordered_minus_mismatched"]
    matrix = np.column_stack((x, x[:, 0]-.5, x[:, 0]-x[:, 1], x[:, 0]-x[:, 2]))
    rng = np.random.default_rng(SEED)
    # Joint histogram reproduces the exact empirical distribution of word-level
    # triples. Every bootstrap draw uses one common index vector for all arms.
    samples = np.vstack([matrix[rng.integers(n, size=(min(250, DRAWS-i), n))].mean(1)
                         for i in range(0, DRAWS, 250)])
    point = matrix.mean(0)
    bounds = np.quantile(samples, [.025, .975], axis=0)
    estimates = {name: dict(mean=round(float(point[j]), 7),
                            ci95=np.round(bounds[:, j], 7).tolist()) for j, name in enumerate(metrics)}
    paired = {}
    for j, name in enumerate(CONDITIONS):
        ties = state["ties"][j]
        wins = int(round(x[:, j].sum()*3 - .5*ties))
        paired[name] = dict(win=wins, tie=ties, loss=3*n-ties-wins)
    return dict(words=n, pairs=3*n, pair_outcomes=paired,
                no_comparison_pairs=state["invalid_pairs"], paired_word_bootstrap=estimates)


def write(name, payload):
    path = OUT/name
    check(not path.is_symlink(), "output_symlink")
    tmp = OUT/f".{name}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    with tmp.open("x", encoding="utf8") as f:
        json.dump(payload, f, allow_nan=False, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(OUT, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@torch.inference_mode()
def run():
    import fcntl
    start = time.monotonic()
    os.umask(0o077)
    check(Path.cwd().resolve() == ac.JOB and OUT.resolve() == OUT, "root")
    OUT.mkdir(exist_ok=True)
    for name in ("job.lock", "progress.json", "summary.json"):
        check(not (OUT/name).is_symlink(), "unsafe_work_path")
    lock = (OUT/"job.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, pause)
    signal.signal(signal.SIGUSR1, pause)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA_bf16")
    check(ac.sha(Path(ac.__file__)) == COUNT_SHA and ac.sha(Path(op.__file__)) == O02_SHA,
          "driver_signature")
    audit = op.read(ac.OUT/"summary.json")
    check(audit["code_sha256"] == COUNT_SHA and audit["plan_sha256"] == PLAN_SHA
          and audit["minimum"] == ac.MINIMUM and not audit["count_gate_pass"]
          and audit["measured"] == dict(held=64, held_no_prior=16, fit=229), "count_receipt")
    rows = ac.approved_rows()
    bags, meta = select(rows)
    paths = audio_map(bags)
    print("[A02] selected", json.dumps(meta, sort_keys=True), flush=True)
    model, adapter = op.load_model()
    op.check_encoder(model)
    queries = [q for q, _ in bags]
    docs = [[rows[i].key for pair in pairs for i in pair] for _, pairs in bags]
    active_queries = []
    for i in range(0, len(queries), 16):
        active_queries.extend(encode(model, rows, paths, queries[i:i+16]))
    lengths = [len(v) for v, _ in active_queries]
    mismatch = wrong_queries([rows[i].key for i in queries], docs, lengths)
    short = [groups(v) for v, _ in active_queries]
    q_sha = hashlib.sha256()
    for v, pos in active_queries:
        q_sha.update(v.numpy().tobytes())
        q_sha.update(pos.tobytes())
    config = dict(schema=SCHEMA, code=ac.sha(Path(__file__)), count=COUNT_SHA,
                  count_plan=PLAN_SHA, o01=ac.O01_SHA, o02=O02_SHA, adapter=adapter,
                  population=meta, mismatch_sha=ac.digest(mismatch), queries_sha=q_sha.hexdigest(),
                  distinct_mismatch_queries=len(set(mismatch)), short_under_four=sum(n < 4 for n in lengths),
                  median_abs_active_frame_gap=float(np.median(
                      [abs(lengths[i]-lengths[j]) for i, j in enumerate(mismatch)])),
                  torch=str(torch.__version__), numpy=str(np.__version__), gpu=torch.cuda.get_device_name(),
                  bootstrap_draws=DRAWS, seed=SEED, temperature=TEMP, query_batch=16, long_batch=6,
                  controls="Reverse the four short-vector groups or substitute a closest active-length "
                           "exposed query absent from all six long scripts. Donors may be reused.",
                  score="Four ordered cosine means, original spans 4..16 with >=4 frames within "
                        "30 dB of individual peak. Unique active windows, log-mean-exp. Three "
                        "same-reader pairs per word. Ties and unscorable pairs contribute half.")
    binding = ac.digest(config)
    progress = OUT/"progress.json"
    n = len(bags)
    if progress.exists():
        state = restore(op.read(progress), binding, n)
    else:
        check(not (OUT/"summary.json").exists(), "orphan_summary")
        state = fresh(binding)
        write("progress.json", receipt(state))
    if (OUT/"summary.json").exists():
        prev = op.read(OUT/"summary.json")
        check(state["completed"] == n and prev["config"] == config and
              prev["results"] == aggregate(state), "prior_result_mismatch")
        print("[A02] already complete", n, flush=True)
        return
    base, t0 = state["compute_seconds"], time.monotonic()
    for k in range(state["completed"], n):
        if PAUSE or (OUT/"PAUSE").exists():
            print("[A02] paused", k, "of", n, flush=True)
            return
        ids = [i for pair in bags[k][1] for i in pair]
        values, invalid = one(short[k], short[mismatch[k]], encode(model, rows, paths, ids))
        update(state, values, invalid)
        state["compute_seconds"] = base + time.monotonic()-t0
        write("progress.json", receipt(state))
        if (k+1) % 16 == 0:
            print("[A02] processed", k+1, "of", n, flush=True)
    result = dict(config=config, results=aggregate(state), session_seconds=round(time.monotonic()-start, 2),
                  scoring_seconds=round(state["compute_seconds"], 2),
                  peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                  count_gate_pass=False, training_run=False,
                  scope="Descriptive only. Exposed short training recordings and manuscript-level "
                        "positive labels. No verified temporal boundaries. Query speakers unknown. "
                        "Intervals condition on the reader and control pools. No inference about "
                        "unseen words, translation, ASR gains or eligibility for training.")
    write("summary.json", result)
    print("[A02] complete", json.dumps(result["results"], sort_keys=True), flush=True)


def selfcheck():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(SEED)
    # Validate masking at the short 13th frame and the start of the next second.
    y = np.zeros(16000+1280, dtype=np.float32)
    y[15360:16000] = 1.
    y[16000:] = .01
    _, kept = active(y, torch.ones((14, 3)))
    check(kept.tolist() == [12], "synthetic_energy")
    x = torch.eye(4)
    q = groups(x)
    good = (x, np.arange(4))
    bad = (x.flip(0), np.arange(4))
    values, invalid = one(q, q.flip(0), [good, bad]*3)
    check(values.tolist() == [[2, 0, 0]]*3 and not invalid, "order_signal")
    check(one(None, q, [good, bad]*3)[1] == 3 and groups(x[:3]) is None, "missing_short")
    check(one(q, q, [good, (x, np.array([1, 2, 3, 17]))]*3)[1] == 3, "silent_span")
    check(wrong_queries(["甲", "乙", "丙"], [["甲乙"], ["乙"], ["丙"]], [5, 6, 9])
          == [2, 0, 1], "mismatch_exclusion")
    for n in (4, 7, 16, 25):
        vectors = torch.randn(n, 13, generator=g)
        keep = np.cumsum(np.arange(n) % 2 + 1)
        qs = torch.stack([groups(torch.randn(h, 13, generator=g)) for h in (4, 5, 9)])
        ref = torch.stack([(qs * groups(vectors[i:j])).sum(2).mean(1)
                           for i in range(n) for j in range(i+4, n+1) if keep[j-1]-keep[i] < 16])
        expected = TEMP*torch.log(torch.exp(ref/TEMP).mean(0))
        check(torch.allclose(scores(qs, (vectors, keep)), expected, atol=1e-10, rtol=1e-10),
              "window_reference")
    state = fresh("synthetic")
    update(state, values, 0)
    recovered = restore(json.loads(json.dumps(receipt(state))), "synthetic", 2)
    for s in (state, recovered):
        update(s, np.ones((3, 3), dtype=int), 3)
    agg = aggregate(state)
    check(agg == aggregate(recovered) and agg["paired_word_bootstrap"]["ordered"]["mean"] == .75
          and agg["paired_word_bootstrap"]["ordered_minus_reversed"]["mean"] == .5,
          "bootstrap_or_resume")
    altered = receipt(recovered)
    altered["state"]["completed"] = 0
    for obj, sig in [(altered, "synthetic"), (receipt(state), "other")]:
        try:
            restore(obj, sig, 2)
        except ValueError:
            continue
        raise ValueError("bad_checkpoint_accepted")
    print("[PASS] energy, four-bin reference, order, wrong query, masking, bootstrap and resume")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    if parser.parse_args().selfcheck:
        selfcheck()
    else:
        run()
