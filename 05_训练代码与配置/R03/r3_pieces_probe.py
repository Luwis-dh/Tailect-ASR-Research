"""PI01. Observe the existing F1 pause pass on the fixed MA01 panel only.
  python -B -X utf8 r3_pieces_probe.py check   # CPU checks and input fingerprint
  python -B -X utf8 r3_pieces_probe.py run     # one MA01 F1 replay
  python -B -X utf8 r3_pieces_probe.py test    # synthetic only, no deployment or data
No transcript or per-word digest is written. All alternate scoring is in memory.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
from collections import Counter
from rapidfuzz.distance import Levenshtein as Lev

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve()
DRIVER = "4ed2944c429d95f4b3b522868c240cbab67769dcdb2f6d9a77c7ff9474b4390d"
EXPECTED = "c2f15becf2e1cb2c389f42211da79ec9b2318f7ec5375318c5195900b4916dfc"
APP = "0e27f25b8d7237c8a24324b7ae5190857d2322b1dd553c882dd0208afd0442af"
PCM = "022a64a251e5e4fca58a02fc1354a19c7ccfff7f53b68be5777a34358a296c14"
NEW = "5cbbff35515ebc2584b5aaef3ff45d58d748dbf35e2a11fbf0dc3192a149da49"
PATH = HERE.with_name("r3_marathon7.py")
if PATH.is_symlink() or hashlib.sha256(PATH.read_bytes()).hexdigest() != DRIVER:
    raise RuntimeError("driver_digest")
import r3_marathon7 as ma
from r3_marathon7 import SR, STREAMS, need, norm, sec, seal, sha, canon, atomic
need(Path(ma.__file__).resolve() == PATH and sha(PATH) == DRIVER, "driver")
ORIGINAL_WORKER = ma.worker
OUT = Path("runs/R03_Pieces")
GOLD = Path("runs/R03_MA01/summary.json")
GOOD = {"present", "short_exact"}
RISK = re.compile(r"不|没|别|未|无|非|勿|甭|约|左右|大概|改|错|差不多|[零一二三四五六七八九十百千万亿两幺半0-9斤克里米元角块点年月日时分秒]")
HEADER = ("j", "start_s", "end_s", "cliff", "status", "marked", "empty", "chars",
          "first_stop", "recovered", "pause_check", "used_parts", "incomplete_check", "tokens")
clock = time.perf_counter


def duration(intervals):
    end = total = 0
    for a, b in sorted(intervals):
        need(0 <= a < b, "range")
        total += max(0, b - max(end, a))
        end = max(end, b)
    return total


def overlap(a, b, l, r):
    return max(0, min(b, r) - max(a, l))


def edits(want, got):
    counts = Counter(k for k, _, _ in Lev.editops(want, got).as_list())
    return dict(distance=sum(counts.values()), added=counts["insert"], deleted=counts["delete"],
                replaced=counts["replace"])


def setup():
    """Only pinned deployment files, original aggregate, and ma.material(dev1). No registration."""
    need(GOLD.resolve(strict=True) == GOLD.absolute() and sha(GOLD) == EXPECTED, "receipt")
    historic = json.loads(GOLD.read_bytes())
    b = historic["binding"]
    need(b["protocol"] == "MA01" and b["script"] == DRIVER and b["pcm_and_plan"] == PCM and
         b["cache"] == ma.CACHE_SHA and b["deployed"] == APP and b["models"]["new"] == NEW, "lineage")
    app = ma.DELIVERY
    p = app / "MODEL.json"
    need(p.resolve(strict=True) == p and sha(p) == APP, "package")
    meta = json.loads(p.read_bytes())
    need(meta["candidate"] == NEW and int(meta["step"]) == 4000, "candidate")
    for f in ("engine.py", "r3_reviewengine.py", "r3_stream.py", "transcribe.py", "policy.json"):
        p = app / f
        need(p.resolve(strict=True) == p and sha(p) == meta["script"][f], "app")
    for name, digest in meta["model"].items():
        p = app / "model" / name
        need(Path(name).name == name and p.resolve(strict=True) == p and sha(p) == digest, "model")
    shards = {k for k in meta["model"] if k.endswith(".safetensors")}
    need(shards and shards == {p.name for p in (app / "model").glob("*.safetensors")}, "shards")
    module = ma.supervisor(app / "transcribe.py")
    sys.path.insert(0, str(app))
    import engine
    need(Path(engine.__file__).resolve() == app / "engine.py", "engine")
    rows, repeats, jobs, bounds, sig = ma.material(engine)
    need(sig == PCM and len(rows) == 40 and repeats == [6, 16, 21, 31] and
         list(jobs) == [f"solo{i:02}" for i in range(40)] + list(STREAMS), "panel")
    need(set(jobs) == set(historic["models"]["new"]["records"]), "jobs")
    return module, rows, repeats, jobs, bounds, historic["models"]["new"]


class Tap:
    """Wrap the private worker pipe; do not mutate either the review inputs or its return."""
    def __init__(self, pipe):
        self.pipe, self.pending, self.elapsed = pipe, None, 0.

    def wrap(self, review):
        def observed(r, pieces, spans):
            t = clock()
            need(self.pending is None and len(pieces) == len(spans), "review_order")
            self.pending = [(int(a), int(b), p["status"], norm(p["hyp"]), "[" in p["hyp"])
                            for (a, b, _), p in zip(spans, pieces, strict=True)]
            self.elapsed += clock() - t
            return review(r, pieces, spans)
        return observed

    def send(self, item):
        if item[0] == "result":
            t = clock()
            r = item[1]
            parts = self.pending or []
            need(len(parts) == r.get("pause_check", 0), "review_count")
            side = dict(parts=parts, conflict=bool(r.get("critical_conflict")),
                        alternate=bool(r.get("alternate_review")))
            side["tap_s"] = self.elapsed + (clock() - t)
            self.pending, self.elapsed = None, 0.
            self.pipe.send((item[0], r, side))
        else:
            self.pipe.send(item)

    def recv(self):
        return self.pipe.recv()

    def close(self):
        self.pipe.close()


def observe_worker(pipe, tag, spec, sig, owner_pid):
    # ma.launch starts this function in a fresh, single-use spawn process.
    need(tag == "new" and sig == PCM and spec is None, "new_only")
    sys.path.insert(0, str(ma.DELIVERY))
    import r3_reviewengine as review
    need(Path(review.__file__).resolve() == ma.DELIVERY / "r3_reviewengine.py", "worker")
    tap = Tap(pipe)
    review.review = tap.wrap(review.review)
    ORIGINAL_WORKER(tap, tag, spec, sig, owner_pid)


class Unwrap:
    """Deliver the original two-field result to the unmodified MA01 supervisor."""
    def __init__(self, inbox):
        self.inbox, self.side = inbox, []

    def receive(self, wait):
        item = self.inbox.receive(wait)
        if item[0] == "result":
            need(len(item) == 3, "side")
            self.side.append(item[2])
            return item[:2]
        return item


def replay(module, jobs, cuts, tick):
    # No retry and no second inference to generate alternatives.
    records, words, sides = {}, {}, {}
    session = None
    failed = True
    try:
        ma.worker = observe_worker
        session, load = ma.launch(module, "new", None, PCM)
        need(session is not None, "worker_start")
        _, pipe, inbox = session
        for name in jobs:
            tick(name, len(records))
            spy = Unwrap(inbox)
            r, h = ma.request(module, pipe, spy, name, cuts[name])
            records[name], words[name], sides[name] = r, h, spy.side
            if not r["complete"] or r["returned"] != len(spy.side):
                break
        else:
            failed = False
    finally:
        ma.worker = ORIGINAL_WORKER
        ma.close(module, session, failed)
    return records, words, sides, load, failed


def gate(x, y, i, u, v, owners, usable, conflict):
    """No metadata, reference, isolated output or construction boundaries."""
    s = y[u:v]
    if not usable:
        return "unusable"
    if len(owners) != 1:
        return "straddles"
    if not 2 <= len(s) <= 8:
        return "length"
    if conflict or RISK.search(s):
        return "critical"
    if owners[0][4]:
        return "marked_piece"
    if s in x or y.find(s) != y.rfind(s):
        return "repeat"
    if i < 2 or len(x) - i < 2 or u < 2 or len(y) - v < 2:
        return "edge"
    l, r = x[i-2:i], x[i:i+2]
    if y[u-2:u] != l or y[v:v+2] != r or x.find(l+r) != x.rfind(l+r):
        return "anchors"
    if x[i-1] == s[-1] or x[i] == s[0]:
        return "ambiguous"
    return "flag"


def inspect_stream(hyps, cuts, segments, sides):
    full, longer, inner, stitched, events = [], [], [], [], []
    stats = Counter()
    for j, (x, (left, right, hard), seg, side) in enumerate(zip(hyps, cuts, segments, sides, strict=True)):
        parts = side["parts"]
        stats["reviewed"] += int(bool(parts))
        stats["pieces"] += len(parts)
        stats["critical_conflicts"] += int(side["conflict"])
        stats["existing_alternates"] += int(side["alternate"])
        if parts:
            need(parts[0][0] == 0 and parts[-1][1] == right - left and
                 all(a < b and (not k or parts[k-1][1] == a)
                     for k, (a, b, *_) in enumerate(parts)), "partition")
        usable = (bool(parts) and seg["status"] == "ok" and not seg["incomplete_check"] and
                  not seg["first_stop"] and not seg["used_parts"] and
                  all((st == "ok" and bool(y)) or (st == "silent" and not y)
                      for _, _, st, y, _ in parts) and any(p[2] == "ok" for p in parts))
        y = "".join(p[3] for p in parts) if usable else x
        full.append(y)
        longer.append(y if len(y) > len(x) else x)
        if not usable:
            inner.append((left, right, hard))
            stitched.append(x)
            continue
        stats["usable"] += 1
        stats["different"] += int(x != y)
        stats["longer"] += int(len(y) > len(x))
        stats["shorter"] += int(len(y) < len(x))
        offsets, cur = [], 0
        for a, b, st, text, mark in parts:
            inner.append((left+a, left+b, False))
            stitched.append(text)
            offsets.append((cur, cur+len(text), left+a, left+b, mark))
            cur += len(text)
        for op, i, z, u, v in Lev.opcodes(x, y).as_list():
            if op != "equal":
                stats[op + "_chars"] += max(z-i, v-u)
            if op != "insert":
                continue
            owners = [p for p in offsets if overlap(u, v, p[0], p[1])]
            need(owners, "insert_owner")
            why = gate(x, y, i, u, v, owners, usable, side["conflict"])
            events.append(dict(j=j, a=owners[0][2], b=owners[-1][3], at=i, text=y[u:v],
                               reason=why, marked=seg["marked"], existing=side["alternate"]))
    need("".join(stitched) == "".join(full), "stitch")
    return full, longer, inner, stitched, events, dict(stats)


def labels(texts, positions, cuts, outputs, repeats):
    ok = dict(status="ok", incomplete_check=False)
    return ma.measure(texts, positions, cuts, outputs, dict(segments=[ok]*len(cuts)), repeats)


def short_rows(positions):
    return [j for j, (_, _, a, b) in enumerate(positions) if b-a <= 2*SR]


def compare(before, after, positions):
    A = {j for j, x in enumerate(before) if x in GOOD}
    B = {j for j, x in enumerate(after) if x in GOOD}
    short = set(short_rows(positions))
    return dict(counts=dict(Counter(after)), gained=sorted(B-A), lost=sorted(A-B),
                short_gained=sorted((B-A) & short), short_lost=sorted((A-B) & short),
                short_supported=len(B & short))


def event_score(events, hyps, positions, cuts, bases, repeats, existing, inner_labels, solo_ref):
    """Virtual one-insert counterfactuals stay private. No returned ASR text is changed."""
    out, costs = [], {}
    denom = cuts[-1][1]
    normal = "".join(hyps)
    wanted = {k: "".join(v[i] for i, _, _, _ in positions) for k, v in bases.items()}
    original = {k: edits(v, normal) for k, v in wanted.items()}
    for e in events:
        j, a, b, i = e["j"], e["a"], e["b"], e["at"]
        x = hyps[j]
        tmp = list(hyps)
        tmp[j] = x[:i] + e["text"] + x[i:]
        outrow = dict(segment=j, start_s=sec(a/SR), end_s=sec(b/SR), chars=len(e["text"]),
                      reason=e["reason"], already_marked=e["marked"], existing_alternate=e["existing"])
        gains = []
        for k, texts in bases.items():
            after = edits(wanted[k], "".join(tmp))
            diffs = {field: v-original[k][field] for field, v in after.items()}
            test, _, _ = labels(texts, positions, cuts, tmp, repeats)
            via = {p for p, pos in enumerate(positions)
                   if overlap(a, b, pos[2], pos[3]) and test[p] in GOOD and
                   existing[k][p] not in GOOD and inner_labels[k][p] in GOOD}
            gains.append(via)
            outrow[k] = dict(delta=diffs, local_gain_positions=sorted(via),
                             lost_positions=[p for p, old in enumerate(existing[k])
                                             if old in GOOD and test[p] not in GOOD])
        outrow["joint_short_units"] = [positions[p][0] for p in sorted(set.intersection(*gains))
                                      if p in short_rows(positions) and solo_ref[positions[p][0]] in GOOD]
        out.append(outrow)
    for kind in ("raw", "flag", "rejected"):
        members = [(e, row) for e, row in zip(events, out, strict=True)
                   if kind == "raw" or ((e["reason"] == "flag") == (kind == "flag"))]
        def padded(e):
            return max(0, e["a"]-SR//4), min(denom, e["b"]+SR//4)
        intervals = [padded(e) for e, _ in members]
        new = [padded(e) for e, _ in members if not e["marked"]]
        costs[kind] = c = dict(events=len(members), chars=sum(r["chars"] for _, r in members),
            existing_alternates=sum(int(e["existing"]) for e, _ in members),
            joint_short_units=sorted({i for _, r in members for i in r["joint_short_units"]}),
            listen_union_s=sec(duration(intervals)/SR), listen_fraction=sec(duration(intervals)/denom),
            on_previously_unmarked_segments_s=sec(duration(new)/SR),
            within_five_percent=20*duration(intervals) <= denom)
        for k in bases:
            deltas = [row[k]["delta"] for _, row in members]
            c[k] = dict(better=sum(q["distance"] < 0 for q in deltas),
                        worse=sum(q["distance"] > 0 for q in deltas),
                        neutral=sum(q["distance"] == 0 for q in deltas),
                        more_added=sum(q["added"] > 0 for q in deltas),
                        positive_extra_chars=sum(max(0, q["added"]) for q in deltas),
                        nonbenefit_listen_union_s=sec(duration([padded(e) for e, r in members
                                                if r[k]["delta"]["distance"] >= 0])/SR))
    return dict(reasons=dict(Counter(e["reason"] for e in events)), costs=costs, events=out)

def silence_check(positions, repeats, cuts, parts, events):
    # The artificial slot is known only for scoring. Mixed windows lack word timestamps.
    slots = [(b+round(.08*SR), b+round(.08*SR)+(b-a)) for i, _, a, b in positions if i in repeats]
    need(len(slots) == len(repeats) and slots[-1][1] < cuts[-1][1], "silence_slots")
    out = Counter()
    for (a, b, _), text in zip(cuts, parts, strict=True):
        z = sum(overlap(a, b, x, y) for x, y in slots)
        if z:
            kind = "pure" if z == b-a else "mixed"
            out[kind+"_windows"] += 1
            out[kind+"_windows_with_text"] += int(bool(text))
            if kind == "pure":
                out["pure_chars"] += len(text)
    for e in events:
        if any(overlap(e["a"], e["b"], a, b) for a, b in slots):
            out["overlap_events"] += 1
            out["overlap_flags"] += int(e["reason"] == "flag")
    return dict(slots=len(slots), pure_windows=out["pure_windows"], pure_chars=out["pure_chars"],
                mixed_windows=out["mixed_windows"], mixed_with_text=out["mixed_windows_with_text"],
                events_overlapping=out["overlap_events"], flags_overlapping=out["overlap_flags"],
                pure_observed=bool(out["pure_windows"]), word_timing_available=False)


def analyse(rows, repeats, jobs, cuts, records, words, sides, historic):
    origin = ma.content(rows, repeats, jobs, cuts, records, words)
    ref = [r["ref"] for r in rows]
    bases = dict(ref=ref, isolated=["".join(words[f"solo{i:02}"]) for i in range(len(rows))])
    diff = []
    for k, r in records.items():
        old = historic["records"][k]
        if (r["complete"] != old["complete"] or
            [[s[f] for f in HEADER] for s in r["segments"]] !=
            [[s[f] for f in HEADER] for s in old["segments"]]):
            diff.append(k)
    matches = json.loads(canon(origin)) == historic["content"]
    result = dict(content_reproduced=matches, metadata_drift=diff, comparable=matches and not diff,
                  exact_text_equality_testable=False, baseline_content=origin, streams={})
    streams = result["streams"]
    for stream in STREAMS:
        began = clock()
        raw, bounds, pos = words[stream], cuts[stream], jobs[stream][1]
        record = records[stream]
        t0 = clock()
        full, longer, inner, parts, events, reviewed = inspect_stream(
            raw, bounds, record["segments"], sides[stream])
        detector_s = clock()-t0
        alt = {"main": (bounds, raw), "all_parts": (bounds, full), "longer": (bounds, longer),
               "parts_own_time": (inner, parts)}
        baseline, own = {}, {}
        tab = streams[stream] = dict(observation=reviewed, methods={},
            side_detection_s=round(detector_s, 7), original_wall_s=historic["records"][stream]["elapsed_s"],
            run_wall_s=record["elapsed_s"], wall_delta_vs_historical_s=sec(record["elapsed_s"] -
                historic["records"][stream]["elapsed_s"]),
            capture_cpu_wall_s=round(sum(s["tap_s"] for s in sides[stream]), 7))
        for method, (spans, outputs) in alt.items():
            m = tab["methods"][method] = dict(chars=sum(map(len, outputs)))
            for key, texts in bases.items():
                lab, groups, repeat = labels(texts, pos, spans, outputs, repeats)
                old = origin[key]["stream"][stream]["labels"]
                if method == "main":
                    need(lab == old, "status_baseline")
                    baseline[key] = lab
                if method == "parts_own_time":
                    own[key] = lab
                wanted = "".join(texts[i] for i, _, _, _ in pos)
                m[key] = dict(edits=edits(wanted, "".join(outputs)), labels=lab,
                              repeat=repeat, **compare(old, lab, pos))
        tab["short"] = [dict(position=j, unit=pos[j][0], solo=origin["solo_ref"][pos[j][0]],
            labels={k: [m[b]["labels"][j] for b in bases] for k, m in tab["methods"].items()})
            for j in short_rows(pos)]
        tab["inserts"] = event_score(events, raw, pos, bounds, bases, repeats, baseline, own, origin["solo_ref"])
        if stream == "pause":
            tab["silence"] = silence_check(pos, repeats, inner, parts, events)
        tab["offline_s"] = sec(clock() - began)
    strict = {}
    for method in streams["plain"]["methods"]:
        strict[method] = {}
        for base in bases:
            checked = {}
            for i in repeats:
                cases = [streams[s]["methods"][method][base]["repeat"][i] for s in STREAMS]
                n = [x["count_capped"] for x in cases]
                supports = [x["supported"] for x in cases]
                checked[i] = dict(cues_capped=n, supported=supports, exact_112=n == [1, 1, 2] and
                    supports == [1, 1, 2] and all(x["usable"] for x in cases))
            strict[method][base] = checked
    result["repeat_112"] = strict
    result["distinct_joint_short_units"] = {k: sorted({i for tab in streams.values()
        for i in tab["inserts"]["costs"][k]["joint_short_units"]}) for k in ("raw", "flag", "rejected")}
    result["flag_budget_ok"] = all(tab["inserts"]["costs"]["flag"]["within_five_percent"]
                                    for tab in streams.values())
    return result


def self_test():
    need(duration([(3, 8), (1, 5), (7, 8), (10, 11)]) == 8, "union")
    words = ["清晨小路", "花鸟", "黄昏村庄", "荷塘月色"]
    waves = [ma.np.ones(SR * (1 if j == 1 else 3), dtype="float32") for j in range(4)]
    repeats = [2]
    jobs = {f"solo{i:02}": (w, [(i, 0, 0, len(w))]) for i, w in enumerate(waves)}
    jobs.update({k: ma.assemble(waves, repeats, k) for k in STREAMS})
    rows = [dict(ref=w) for w in words]
    records, sides, cuts, pred = {}, {}, {}, {}
    for name, (wave, pos) in jobs.items():
        cuts[name] = [(0, len(wave), False)]
        hyp = "".join(words[i] for i, _, _, _ in pos if i != 1 or name not in STREAMS)
        parts = []
        if name in STREAMS:
            for j, (i, _, a, b) in enumerate(pos):
                if name == "pause" and i in repeats:
                    parts.append((a, b, "ok", words[i], False))
                    parts.append((b, pos[j+1][2], "silent", "", True))
                else:
                    end = pos[j+1][2] if j+1 < len(pos) else b
                    parts.append((a, end, "ok", words[i], False))
        seg = dict.fromkeys(HEADER, False)
        seg.update(status="ok", pause_check=len(parts))
        records[name] = dict(segments=[seg], complete=True, elapsed_s=.1)
        pred[name] = [hyp]
        sides[name] = [dict(parts=parts, alternate=False, conflict=False, tap_s=0.)]
    hist = dict(records=records, content=ma.content(rows, repeats, jobs, cuts, records, pred))
    original = seal([pred, sides, records])
    r = analyse(rows, repeats, jobs, cuts, records, pred, sides, json.loads(canon(hist)))
    need(r["comparable"] and r["distinct_joint_short_units"]["flag"] == [1], "gain")
    need(seal([pred, sides, records]) == original and all(w not in canon(r) for w in words), "privacy")
    need(r["streams"]["plain"]["inserts"]["costs"]["flag"]["ref"]["better"] == 1, "report")
    need(r["repeat_112"]["all_parts"]["ref"][2]["exact_112"], "repeat_control")
    need(r["streams"]["pause"]["silence"]["mixed_windows"] == 1, "mixed_silence")
    owner = [(0, 4, 0, 10, False)]
    need(gate("abcd", "ababcd", 2, 2, 4, owner, True, False) == "repeat", "dup")
    need(gate("abcd", "ab三斤cd", 2, 2, 4, owner, True, False) == "critical", "risk")
    need(gate("abcd", "abefcd", 2, 2, 4, owner*2, True, False) == "straddles", "boundary")
    need(gate("abcd", "abefcd", 2, 2, 4, owner, False, False) == "unusable", "failure")
    packet = []
    class Pipe:
        def send(self, item):
            packet.append(item)
        def receive(self, limit):
            return packet.pop()
    tap = Tap(Pipe())
    sample = dict(hyp="abcd", pause_check=2)
    callback = tap.wrap(lambda r, p, s: len(p))
    need(callback(sample, [dict(status="ok", hyp=w) for w in words[:2]],
                  [(0, 1, False), (1, 2, False)]) == 2, "tap")
    tap.send(("result", sample))
    spy = Unwrap(tap.pipe)
    need(spy.receive(1) == ("result", sample) and len(spy.side[0]["parts"]) == 2 and
         sample == dict(hyp="abcd", pause_check=2), "unchanged")


def main(mode):
    self_test()
    if mode == "test":
        print("[PI01] synthetic checks passed")
        return
    need(mode in ("check", "run") and __debug__ and
         socket.gethostname() == "autodl-container-d9d74196c3-fc583f1c" and
         Path.cwd() == ma.ROOT/"tt_asr_R01" and HERE.parent == Path.cwd(), "scope")
    import fcntl
    os.umask(0o077)
    need(OUT.parent.resolve(strict=True) == OUT.parent.absolute() and not OUT.is_symlink(), "folder")
    OUT.mkdir(mode=0o700, exist_ok=True)
    need(not any(p.is_symlink() for p in OUT.iterdir()), "links")
    with (OUT/"guard").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind = dict(protocol="PI01", parent=EXPECTED, driver=DRIVER, script=sha(HERE), deployed=APP,
                    dev1_noncall_pcm=PCM, model=NEW, jobs=43, additional_model_calls_per_request=0,
                    stimuli="MA01_solo_plain_pause_twice")
        done = 0
        def progress(stage, n):
            nonlocal done
            done = n
            atomic(OUT/"progress.json", dict(mode=mode, stage=stage, completed_requests=n,
                                            ts=time.time(), script=bind["script"]))
        if (OUT/"summary.json").exists():
            old = json.loads((OUT/"summary.json").read_bytes())
            need(old["binding"] == bind and old["sha256"] == seal(old["report"]), "existing_receipt")
            print("[PI01] existing receipt", sha(OUT/"summary.json"))
            return
        try:
            progress("preflight", 0)
            module, rows, targets, jobs, cuts, historic = setup()
            if mode == "check":
                atomic(OUT/"check.json", dict(binding=bind, synthetic=True, cpu=True, panel_ok=True))
                progress("checked", 0)
                print("[PI01] CPU checks passed", bind["script"])
                return
            need((OUT/"check.json").is_file() and json.loads((OUT/"check.json").read_bytes())["binding"] == bind,
                 "check_required")
            progress("loading", 0)
            start = clock()
            records, words, sides, load, failed = replay(module, jobs, cuts, progress)
            report = dict(records=records, load=load, failed=failed, elapsed_with_load_s=sec(clock()-start))
            progress("scoring", len(records))
            if failed:
                atomic(OUT/("failure_%s.json" % time.time_ns()), dict(binding=bind, report=report))
                raise ma.Check("incomplete")
            report.update(analyse(rows, targets, jobs, cuts, records, words, sides, historic))
            report = json.loads(canon(report))
            atomic(OUT/"summary.json", dict(binding=bind, report=report, sha256=seal(report)))
            progress("completed" if report["comparable"] else "baseline_drift", len(records))
            print("[PI01] comparable", report["comparable"], "sha256", sha(OUT/"summary.json"))
        except BaseException as exc:
            progress("blocked_" + (str(exc) if isinstance(exc, ma.Check) else type(exc).__name__), done)
            raise


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) == 2 else "")
    except Exception as exc:
        print("[PI01] blocked", str(exc) if isinstance(exc, ma.Check) else type(exc).__name__)
        sys.exit(2)
