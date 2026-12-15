"""LA01. CPU-only, fixed training allowlist. No transcript or item-level exports."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import unicodedata

import numpy as np

ROOT = Path("/root/autodl-tmp")
DATA = ROOT / "tiantai_ready_1214"
TRAIN = DATA / "train.jsonl"
IDS = Path("runs/R02_audit/train.ids")
SCORES = Path("runs/R03_signal/scores.jsonl")
EXPECTED = {
    TRAIN: "f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b",
    IDS: "0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188",
    SCORES: "a10c10c5451fbcf712aa1a5171df6e1eecf12be473950c44eefe2a5607710982",
}
SOURCE_N = {"magic": 87391, "luyin": 862, "110_audio": 22721,
            "audio/110_audio": 7748, "scene": 2240, "ttrjs": 1843,
            "douyin": 874, "yubao_sentence": 1919, "yubao_vocabulary": 11}
TAG = "language Tiantai<asr_text>"
END = re.compile(r'[？！。.!?…][“”’」）"\s]*$')
DIGITS = frozenset("零〇一二两三四五六七八九十百千万亿幺")
ANCHORS = {("magic", 100), ("audio/110_audio", 100), ("110_audio", 100), ("luyin", 20)}
SAMPLE = 96
PAIR_LIMIT = 160
MIN_N = 12


class Check(Exception):
    """Fixed diagnostic labels safe to show in background logs."""


def check(ok, code):
    if not ok:
        raise Check(code)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source(path):
    parts = path.relative_to(DATA / "audio").parts
    names = set(parts[:-1]) & SOURCE_N.keys()
    check(len(parts) >= 2 and ".." not in parts and len(names) == 1, "source")
    key = names.pop()
    if key == "110_audio":
        j = parts.index(key)
        if j and parts[j - 1] == "audio":
            return "audio/110_audio"
    return key


@dataclass(slots=True)
class Row:
    order: bytes
    path: Path
    raw: int
    core: str
    terminal: bool
    digits: float
    body: float
    gain: float
    eos: float

    @property
    def supported(self):
        return self.body <= 2 and self.gain >= 2

    @property
    def weak(self):
        return self.eos >= math.log(4)


def make(i, path, text, values):
    core = "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())
    digits = sum(c.isdigit() or c in DIGITS for c in core) / max(len(core), 1)
    return Row(hashlib.sha256(f"LA01|{i}".encode()).digest(), path, len(text), core,
               bool(END.search(text)), digits, *values)


def load_train():
    for fn, digest in EXPECTED.items():
        target = ROOT.resolve(strict=True) / fn.relative_to(ROOT) if fn == TRAIN else fn.absolute()
        check(target == fn.resolve(strict=True), "unexpected_link")
        check(sha(fn) == digest, "fingerprint_" + {TRAIN: "train", IDS: "ids", SCORES: "s01"}[fn])
    allow = [int(x) for x in IDS.read_text(encoding="utf-8-sig").split()]
    ids = set(allow)
    check(len(allow) == len(ids) == 125609 and min(ids) >= 1 and max(ids) <= 129270, "allowlist")
    scores = {}
    with SCORES.open("rb") as f:
        for line in f:
            x = json.loads(line)
            i, other = x[:2]
            check(i in ids and other in ids and other != i and i not in scores, "score_ids")
            check(len(x) == 9 and x[6] > 0 and all(math.isfinite(v) for v in x[2:5]), "score")
            scores[i] = tuple(x[2:5])
    check(scores.keys() == ids, "score_coverage")
    by_source = defaultdict(list)
    n = 0
    with TRAIN.open("rb") as f:
        for n, line in enumerate(f, 1):
            if n not in ids:
                continue
            z = json.loads(line)
            path = Path(z["audio"])
            text = z["text"]
            check(text.startswith(TAG) and text[len(TAG):].strip(), "label")
            by_source[source(path)].append(make(n, path, text[len(TAG):].strip(), scores.pop(n)))
    check(n == 129270 and not scores, "train_coverage")
    check({g: len(xs) for g, xs in by_source.items()} == SOURCE_N, "source_coverage")
    return by_source


def quant(values):
    if len(values) < 5:
        return None
    return [round(float(v), 5) for v in np.percentile(values, [10, 50, 90])]


def frac(a, b):
    return round(a / b, 5) if b else None


def profile(rows):
    supported = [r for r in rows if r.supported]
    weak = sum(r.weak for r in supported)
    return dict(n=len(rows), terminal=sum(r.terminal for r in rows),
                distinct_nonempty=len({r.core for r in rows if r.core}),
                empty_core=sum(not r.core for r in rows),
                q_core_chars=quant([len(r.core) for r in rows]),
                q_body_nll=quant([r.body for r in rows]),
                q_gain=quant([r.gain for r in rows]),
                q_stop_nll=quant([r.eos for r in rows]),
                supported=len(supported), supported_weak_stop=weak,
                supported_weak_rate=frac(weak, len(supported)),
                supported_strong_stop=sum(r.eos <= -math.log(.90) for r in supported))


def unique(rows, excluded=None):
    seen = set() if excluded is None else set(excluded)
    out = []
    for r in sorted(rows, key=lambda r: r.order):
        if r.core and r.core not in seen:
            out.append(r)
            seen.add(r.core)
    return out


@dataclass(frozen=True, slots=True)
class Sound:
    sec: float
    active: float | None
    at_end: bool

    @property
    def edge(self):
        return self.sec >= 29.5 or self.at_end


def energy(wav, sr):
    """20 ms RMS. Noise and more than one speaker can count as active."""
    duration = len(wav) / sr
    frame = round(sr / 50)
    count = len(wav) // frame
    if count < 10:
        return Sound(duration, None, False)
    samples = wav[:count*frame].reshape(count, frame)
    rms = np.sqrt(np.mean(samples * samples, axis=1, dtype=np.float64))
    lo, hi = np.percentile(rms, [10, 90])
    if hi < .001 or hi < 2 * lo:
        return Sound(duration, None, False)
    threshold = max(.001, min(.32 * hi, max(1.8 * lo, .065 * hi)))
    on = rms >= threshold
    # Keep only contiguous runs of at least three frames.
    starts = on[:-2] & on[1:-1] & on[2:]
    long_enough = np.convolve(starts.astype(np.int8), np.ones(3, np.int8), mode="full") > 0
    active = float(long_enough.sum()) * frame / sr
    if active < .20:
        return Sound(duration, None, False)
    return Sound(duration, active, bool(long_enough[-10:].sum() >= 6))


def read_sound(path):
    import soundfile as sf
    target = ROOT.resolve(strict=True) / path.relative_to(ROOT)
    check(path.resolve(strict=True) == target and path.is_relative_to(DATA / "audio"), "wave_path")
    with sf.SoundFile(path) as f:
        check(8000 <= f.samplerate <= 192000 and 0 < len(f) <= 30 * f.samplerate, "wave_shape")
        sr = f.samplerate
        w = f.read(dtype="float32", always_2d=True).mean(axis=1)
        check(len(w) == len(f) and np.isfinite(w).all(), "wave_read")
    return energy(w, sr)


class Cache:
    def __init__(self, reader):
        self.reader = reader
        self.signals = {}

    def __call__(self, r):
        if r.path not in self.signals:
            self.signals[r.path] = self.reader(r.path)
        return self.signals[r.path]


def acoustics(rows, cache):
    obs = [(r, cache(r)) for r in rows]
    usable = [(r, s) for r, s in obs if s.active is not None]
    return dict(n=len(obs), usable=len(usable), near30s=sum(s.sec >= 29.5 for r, s in obs),
                active_end=sum(s.at_end for r, s in usable),
                q_sec=quant([s.sec for r, s in obs]),
                q_active_sec=quant([s.active for r, s in usable]),
                q_chars_per_second=quant([len(r.core)/s.sec for r, s in obs]),
                q_chars_per_active_second=quant([len(r.core)/s.active for r, s in usable]))


def pair(rows, controls):
    """Blind to sound and S01. Inputs already unique and hash ordered."""
    available = list(controls)
    pairs = []
    for r in rows[:PAIR_LIMIT]:
        n = len(r.core)
        options = [(abs(len(c.core)-n), abs(r.digits-c.digits), j)
                   for j, c in enumerate(available)
                   if abs(len(c.core)-n) <= .2*n and abs(r.digits-c.digits) <= .12]
        if options:
            _, _, j = min(options)
            pairs.append((r, available.pop(j)))
    return pairs


def sound_ratios(obs):
    gross, active = [], []
    for r, c, a, b in obs:
        factor = len(c.core) / len(r.core)
        gross.append((a.sec / b.sec) * factor)
        active.append((a.active / b.active) * factor)
    longer = sum(v >= 1.10 for v in active)
    passes = (len(obs) >= MIN_N and statistics.median(gross) >= 1.15
              and statistics.median(active) >= 1.15 and longer * 3 >= 2 * len(obs))
    return dict(n=len(obs), q_duration_ratio_per_char=quant(gross),
                q_active_ratio_per_char=quant(active),
                active_ratio_ge_1p10=longer, passes=passes)


def joint(obs):
    """Look for the joint event inside each matched pair in either direction."""
    def event(r, c, a, b):
        factor = len(c.core) / len(r.core)
        return (r.weak and not c.weak and a.sec/b.sec*factor >= 1.10
                and a.active/b.active*factor >= 1.10)
    xs = [(r,c,a,b) for r,c,a,b in obs if r.supported and c.supported]
    forward = sum(event(r,c,a,b) for r,c,a,b in xs)
    reverse = sum(event(c,r,b,a) for r,c,a,b in xs)
    return dict(both_supported=len(xs), forward=forward, reverse=reverse,
                passes=len(xs)>=MIN_N and 4*forward>=len(xs) and 5*(forward-reverse)>=len(xs))


def compare_sound(rows, controls, cache):
    matches = pair(rows, controls)
    usable = [(r, c, cache(r), cache(c)) for r, c in matches
              if cache(r).active is not None and cache(c).active is not None]
    no_edge = [x for x in usable if not (x[2].edge or x[3].edge)]
    return dict(attempted=min(len(rows), PAIR_LIMIT), controls=len(controls),
                matched=len(matches), peak=acoustics([r for r, c in matches], cache),
                lower=acoustics([c for r, c in matches], cache),
                usable=sound_ratios(usable), excluding_edges=sound_ratios(no_edge),
                joint_excluding_edges=joint(no_edge))


def ridge(hist, k):
    left = sum(hist[i] for i in range(k-5, k))
    right = sum(hist[i] for i in range(k+1, k+6))
    prev10 = sum(hist[i] for i in range(k-10, k))
    n = hist[k]
    passes = k >= 10 and n >= 16 and n*5 >= 3*(left+5) and right*4 <= n
    return dict(length=k, n=n, preceding_5=left, preceding_10=prev10, following_5=right,
                all_above=sum(v for i, v in hist.items() if i > k),
                ratio_smoothed=frac(5*n, left+5), passes=passes)


def style_counts(rows):
    return dict(all=profile(rows), open=profile([r for r in rows if not r.terminal]),
                closed=profile([r for r in rows if r.terminal]))


def assess(group, axis, bins, h, k, cache):
    peak = unique(bins[k])
    lower_width = max(5, math.ceil(.2*k))
    controls = unique((r for level in range(k-lower_width, k) for r in bins.get(level, [])),
                      (r.core for r in peak))
    high = [r for r in peak if not r.terminal]
    low = [r for r in controls if not r.terminal]
    a, b = style_counts(peak), style_counts(controls)
    sa, sb = a["open"]["supported"], b["open"]["supported"]
    wa, wb = a["open"]["supported_weak_stop"], b["open"]["supported_weak_stop"]
    contrast = wa/sa - wb/sb if sa and sb else None
    open_delta = len(high)/len(peak)-len(low)/len(controls) if peak and controls else None
    shape = ridge(h, k)
    sound = compare_sound(high, low, cache)
    gates = dict(
        cliff=shape["passes"],
        independent_scripts=len(peak) >= MIN_N and 5*len(peak) >= 3*h[k],
        near_controls=shape["preceding_10"] >= MIN_N and len(controls) >= MIN_N,
        open_shift=bool(open_delta is not None and 2*len(high) >= len(peak)
                        and open_delta >= .20 - 1e-12),
        supported_open_counts=min(sa, sb) >= MIN_N,
        weak_stop_shift=bool(contrast is not None and 10*wa >= 3*sa
                             and contrast >= .20 - 1e-12),
        longer_active=sound["usable"]["passes"],
        longer_active_excluding_edges=sound["excluding_edges"]["passes"],
        joint_excluding_edges=sound["joint_excluding_edges"]["passes"],
    )
    overlap = sum(r.raw==20 for r in bins[k]) if group == "luyin" else 0
    known = overlap > 0
    # No item is marked or removed, irrespective of aggregate classification.
    if known:
        tier = "prior_luyin_control"
    elif all(gates.values()):
        tier = "prioritize_human_review"
    elif gates["cliff"] and gates["independent_scripts"]:
        tier = "cliff_inconclusive"
    elif gates["cliff"]:
        tier = "template_or_small"
    else:
        tier = "no_cliff_control"
    return dict(axis=axis, shape=shape, anchor=axis=="raw" and (group,k) in ANCHORS,
                prior_luyin=known, prior_luyin_rows=overlap, tier=tier, gates=gates,
                failed=[name for name, ok in gates.items() if not ok],
                peak_all_rows=profile(bins[k]), peak_unique=a, lower_unique=b,
                lower_width=lower_width,
                open_delta=None if open_delta is None else round(open_delta, 5),
                weak_stop_delta_open_supported=None if contrast is None else round(contrast, 5),
                peak_sample_sound=acoustics(peak[:SAMPLE], cache),
                paired_open=sound, paired_any_style=compare_sound(peak, controls, cache))


def audit_source(group, rows, cache):
    sampled = sorted((r for r in rows if r.core), key=lambda r: r.order)[:SAMPLE]
    by_length = {}
    for lo, hi in [(0, 4), (5, 9), (10, 19), (20, 39), (40, 79), (80, None)]:
        subset = [r for r in rows if r.raw >= lo and (hi is None or r.raw <= hi)]
        by_length[str(lo)] = style_counts(subset)
    axes = {}
    for axis in ["raw", "core"]:
        bins = defaultdict(list)
        for r in rows:
            bins[r.raw if axis == "raw" else len(r.core)].append(r)
        h = Counter({k: len(v) for k, v in bins.items()})
        scanned = [k for k in sorted(h) if k >= 10]
        candidates = [k for k in scanned if ridge(h, k)["passes"]]
        anchors = [k for g, k in ANCHORS if g == group and axis == "raw"]
        details = [assess(group, axis, bins, h, k, cache)
                   for k in sorted(set(candidates+anchors))]
        axes[axis] = dict(maximum=max(h), hist=sorted(h.items()), tested=len(scanned),
                          cliffs=len(candidates), details=details)
    return dict(summary=style_counts(rows), raw_bands=by_length,
                sample_sound=acoustics(sampled, cache), axes=axes)


def run(by_source, reader):
    cache = Cache(reader)
    sources = {g: audit_source(g, rows, cache) for g, rows in sorted(by_source.items())}
    tiers = defaultdict(list)
    for g, source_report in sources.items():
        for axis, report in source_report["axes"].items():
            for detail in report["details"]:
                tiers[detail["tier"]].append([g, axis, detail["shape"]["length"]])
    return dict(experiment="LA01", schema=1, scope="allowed_train_only",
                unit="source_axis_length_not_independent_tests",
                observed=len(cache.signals), rows=sum(map(len, by_source.values())),
                no_training_action=True, tiers=dict(tiers), sources=sources)


def self_test():
    check(source(DATA/"audio"/"audio"/"110_audio"/"dummy") == "audio/110_audio", "source_second")
    check(source(DATA/"audio"/"110_audio"/"dummy") == "110_audio", "source_first")
    sr = 16000
    wave = np.sin(np.arange(sr)*2*math.pi*220/sr).astype(np.float32)*.2
    quiet = np.zeros(sr, np.float32)
    v, v2 = energy(np.r_[quiet, wave, quiet], sr), energy(np.r_[quiet, wave, quiet, quiet], sr)
    check(v.active == v2.active == 1 and not v.at_end and v2.sec == 4, "padding")
    check(energy(np.r_[quiet, wave], sr).at_end and energy(quiet, sr).active is None, "edge")
    check(energy(wave, sr).active is None, "stationary")
    rows, sounds = [], {}
    for i in range(48):
        cap = i < 24
        n = 30 if cap else 24 + i%6
        closed = i >= 36
        label = chr(0x5400+i) + "合"*(n-1-int(closed)) + "。" * int(closed)
        r = make(i, Path(f"private-{i}"), label, (.5, 3, 2 if cap else .01))
        rows.append(r)
        sounds[r.path] = Sound(len(r.core)*(.35 if cap else .24),
                               len(r.core)*(.26 if cap else .17), False)
    def test(xs, mapping):
        output = run({"magic": xs}, mapping.__getitem__)
        safe = json.dumps(output, ensure_ascii=False, allow_nan=False)
        check("private-" not in safe and "合" not in safe, "private")
        details = output["sources"]["magic"]["axes"]["raw"]["details"]
        return next(item for item in details if item["shape"]["length"] == 30)
    result = test(rows, sounds)
    check(result["tier"] == "prioritize_human_review", "positive")
    check(result["paired_open"]["matched"] == 12, "unique_pairs")
    check(test([replace(r, eos=.01) for r in rows], sounds)["failed"] ==
          ["weak_stop_shift", "joint_excluding_edges"], "stop")
    r, c = rows[0], rows[24]
    forward = (r, c, sounds[r.path], sounds[c.path])
    backward = (c, r, sounds[c.path], sounds[r.path])
    check(not joint([forward]*6+[backward]*6)["passes"], "paired_reverse")
    check(test([replace(r, gain=.1) for r in rows], sounds)["gates"]["supported_open_counts"] is False,
          "unsupported")
    duplicates = [replace(r, core=rows[0].core) if r.raw == 30 else r for r in rows]
    check(test(duplicates, sounds)["tier"] == "template_or_small", "templates")
    pause = {r.path: replace(sounds[r.path], active=.17*len(r.core)) for r in rows}
    check(not test(rows, pause)["gates"]["longer_active"], "pause")
    clipped = {p: replace(v, at_end=True) for p,v in sounds.items()}
    check(not test(rows, clipped)["gates"]["longer_active_excluding_edges"], "clip")
    check(not test(rows[:27], sounds)["gates"]["near_controls"], "few_controls")
    check(not test(rows[:24]+rows[36:], sounds)["gates"]["supported_open_counts"], "style")
    check(not ridge(Counter({20: 100, 21: 50}), 20)["passes"], "no_cliff")
    print("[LA01] synthetic tests passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/R03_LA01"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    check(Path.cwd() == (ROOT/"tt_asr_R01").resolve(strict=True), "workdir")
    check(args.out.parent == Path("runs") and re.fullmatch(r"R03_LA01(?:_[0-9]+)?", args.out.name),
          "out_scope")
    check(args.out.parent.resolve(strict=True) == args.out.parent.absolute(), "out_parent")
    check(not args.out.exists() and not args.out.is_symlink(), "new_output_only")
    result = run(load_train(), read_sound)
    result.update(script=sha(Path(__file__)), train=EXPECTED[TRAIN],
                  train_ids=EXPECTED[IDS], s01=EXPECTED[SCORES])
    data = json.dumps(result, ensure_ascii=False, sort_keys=True,
                      allow_nan=False, separators=(",", ":")) + "\n"
    args.out.mkdir(mode=0o700)
    with (args.out/"summary.json").open("x", encoding="utf-8") as f:
        f.write(data)
    print("[LA01] allowed rows", result["rows"], "sampled files", result["observed"],
          "group-axis-length counts", {k:len(v) for k,v in result["tiers"].items()})


if __name__ == "__main__":
    try:
        main()
    except Check as e:
        print("[LA01] blocked", str(e), file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print("[LA01] blocked", type(e).__name__, file=sys.stderr)
        sys.exit(2)
