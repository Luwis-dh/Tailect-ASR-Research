"""RG01. Same-engine, paired repeat-stop ablation on the dev1 N01 panel.

python -B r3_repeatgate2.py test   # generated CPU fixtures only
python -B r3_repeatgate2.py check  # plan & source checks, no model
python -B r3_repeatgate2.py run    # two resident models, one at a time

Counts concern number blocks and private lexical cues. They are proxies.
The original sound, wording and what a listener could perceive are not adjudicated.
"""
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import sys
import textwrap
import time
from types import SimpleNamespace

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
import numpy as np

ROOT = Path("/root/autodl-tmp/tt_asr_R01")
OUT = Path("runs/R03_RG01")
DEV1 = "16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8"
SPECS = {"vcontrol": ("vcontrol",), "F1": ("R03_F1", 4000)}
SR, LIMIT, GROUPS = 16000, 25 * 16000, 8
SEQS = ("AB", "ABA", "AAAAB")
GAPS = (0, 400)
PRIORITY = ("n014", "n015", "n009")
STATUS = {"ok", "cap", "repeat", "timeout", "empty", "partial", "silent"}


class Blocked(Exception):
    pass


def need(ok, message):
    if not ok:
        raise Blocked(message)


def variants(engine):
    """Compile local functions only. No monkeypatching of module or model.

    Both arms run the real detector and keep its event in memory. The off arm
    ignores its stop mask and hides its status from dispatch. The budget, EOS,
    deadline, confidence and every path for retries remain in the original code.
    """
    original = engine._batch
    source = textwrap.dedent(inspect.getsource(original))
    stop = "return self.flags | (budgets<=n)"
    when = "when=guard.when.tolist()"
    emit = "results.append(row)"
    for s in (stop, when, emit, "if when[j] and when[j]<=n:status='repeat'",
              "elif n>=caps[j]:status='cap'", "max_time=cfg['deadline']"):
        need(source.count(s) == 1, "guard_source_changed")
    methods = {}
    for gate in ("on", "off"):
        body = source.replace(when, "rg_hits=guard.when.tolist();when=" +
                              ("rg_hits" if gate == "on" else "[0]*len(xs)"))
        if gate == "off":
            body = body.replace(stop, "return budgets<=n")
        body = body.replace(emit, "row.update(_hit=rg_hits[j] if rg_hits[j]<=n else 0,"
                            "_prefix=tuple(ids[:n]),_cap=caps[j]);" + emit)
        env = original.__globals__.copy()
        exec(compile(body, "<RG01_" + gate + ">", "exec"), env)
        methods[gate] = env["_batch"]
    need(engine._batch is original, "class_was_modified")
    return methods


def request(model, method, wave):
    """A fresh view of the same weights. Snapshot the first batch before review."""
    calls = []

    class View(type(model)):
        def _batch(self, xs, diagnostic, torch, transformers):
            result = method(self, xs, diagnostic, torch, transformers)
            calls.append([r.copy() for r in result])
            return result

    view = object.__new__(View)
    vars(view).update(vars(model))
    need(view.w is model.w and view.cfg is model.cfg, "model_mismatch")
    final = view.recognize([wave], diagnostic=False)[0]
    need(len(calls) in (1, 2) and len(calls[0]) == 1, "unexpected_route")
    need(final["status"] in STATUS, "unknown_status")
    if final.get("retry_status"):
        need(len(calls) == 2 and len(calls[1]) == 2, "missing_retry")
    return calls, final


def compare_prefix(on, off):
    """Do not credit a stopped prefix if the off arm diverged before the stop."""
    need(on["_cap"] == off["_cap"], "budget_drift")
    p, q = on["_prefix"], off["_prefix"]
    shared = min(len(p), len(q))
    need(p[:shared] == q[:shared], "prefix_diverged")
    need(off["status"] != "repeat", "masked_status_leak")
    if "timeout" in (on["status"], off["status"]):
        return False
    need(on["_hit"] == off["_hit"], "detector_disagreement")
    if on["_hit"]:
        need(len(p) == on["_hit"] <= len(q) and on["status"] == "repeat",
             "missed_repeat_boundary")
    else:
        need(p == q and on["status"] == off["status"], "nonhit_drift")
    return True


def anchors(n, raw):
    """Select one private value and one private context cue for each member.

    A cue occurs once per intact copy, including across artificial joins.
    Do not count a pair with numerical overlap or a non-unique cue.
    """
    parts = {k: n.tokens(v) for k, v in raw.items()}
    vals = {k: n.values(v) for k, v in parts.items()}
    text = {k: n.met.norm(v) for k, v in raw.items()}
    if not all(vals.values()) or set(vals["A"]) & set(vals["B"]):
        return None
    marker, cue = {}, {}
    for k in "AB":
        private = [v for v in vals[k] if vals[k].count(v) == 1]
        if not private:
            return None
        marker[k] = private[-1]
        # Overlapping matches also count here, so a shared boundary is rejected.
        def unique(token):
            for seq in ("A", "B") + SEQS:
                line = "".join(text[t] for t in seq)
                if sum(line.startswith(token, i) for i in range(len(line))) != seq.count(k):
                    return False
            return True
        s = text[k]
        candidates = (s[i:i+w] for w in (3, 2) for i in range(len(s)-w, -1, -1))
        cue[k] = next((t for t in candidates if not n.met.NUM.search(t) and unique(t)), None)
        if not cue[k]:
            return None
    return dict(parts=parts, vals=vals, marker=marker, cue=cue)


def count_blocks(items, block):
    # Disjoint, contiguous events. Never give credit twice for one mention.
    i = total = 0
    while i <= len(items) - len(block):
        if items[i:i+len(block)] == block:
            total += 1
            i += len(block)
        else:
            i += 1
    return total


def measure(n, ref, seq, hyp):
    wanted = [e for k in seq for e in ref["parts"][k]]
    events = n.tokens(hyp)
    values, goal = n.values(events), n.values(wanted)
    last = ref["vals"][seq[-1]]
    clean = n.met.norm(hyp)
    covered = n.met.lcs_size(goal, values)
    out = dict(exact=values == goal, units=events == wanted, numbers=len(values),
               missing=len(goal)-covered, extra=len(values)-covered,
               tail=values[-len(last):] == last, ordered=covered == len(goal),
               marked=bool(n.met.MARK.search(hyp)))
    for k in "AB":
        out[k] = count_blocks(values, ref["vals"][k])
        out[k+"_units"] = count_blocks(events, ref["parts"][k])
        out[k+"_anchor"] = values.count(ref["marker"][k])
        out[k+"_cue"] = clean.count(ref["cue"][k])
    # An intact final B can survive a lost A in AAAAB. In ABA the first A alone
    # cannot substantiate the last A. Use the intervening B or full A count.
    out["tail_supported"] = out["tail"] and (
        seq != "ABA" or out["A"] >= 2 or ref["marker"]["B"] in values[:-len(last)])
    out["tail_ordered"] = out["tail"] and out["ordered"]
    out["cues_exact"] = all(out[k+"_cue"] == seq.count(k) for k in "AB")
    return out


def compose(n, stream, bank, seq, ms):
    samples = sum(len(bank[k]) for k in seq) + (len(seq)-1) * ms * 16
    need(0 < samples <= LIMIT, "duration_limit")
    wave = n.render(seq, bank["A"], bank["B"], ms / 1000)
    need(len(wave) == samples and np.isfinite(wave).all(), "invalid_wave")
    pos = 0
    for k in seq:
        end = pos + len(bank[k])
        need(np.array_equal(wave[pos:end], bank[k]), "sample_change")
        pos = end + ms * 16
    need(not stream.silence_or_noise(wave), "no_signal")
    pivot = stream.safe_gap(wave)
    safe = pivot is not None and not any(stream.silence_or_noise(y)
                                          for y in (wave[:pivot], wave[pivot:]))
    return wave, dict(seq=seq, gap_ms=ms, samples=samples, pivot=pivot,
                      safe_gap=pivot is not None, can_retry=safe,
                      long_gate=bool(samples > 3*SR and pivot is not None))


def build(c, n, stream):
    need(c.ac.digest(c.sp.PART/"dev1.ids") == DEV1 == n.DEV1, "dev_digest")
    rows = c.sp.subset("dev1")
    db = {r["id"]: r for r in rows}
    need(len(db) == len(rows) == 487, "dev_size")
    pairs, _ = n.design(rows, 20)
    need(len(pairs) == 20 and len({r[k] for r in pairs for k in "AB"}) == 40, "panel")
    rejected = Counter()
    candidates = []
    for pair in pairs:
        idx = pair["case"]
        # Preserve the historical BA direction of n009 when it fits.
        order = "BA" if idx == "n009" else "AB"
        source = {k: db[pair[k]] for k in "AB"}
        need(all(r["group"] in n.SOURCES for r in source.values()), "source")
        if anchors(n, {k: r["ref"] for k, r in source.items()}) is None:
            rejected["collision_or_no_cue"] += 1
            continue
        bank = {}
        for k, r in source.items():
            x = np.asarray(c.ac.read_audio(r["a"]), dtype=np.float32)
            need(x.ndim == 1 and np.isfinite(x).all() and abs(len(x)/SR-r["sec"]) < .01,
                 "wave_check")
            bank[k] = x
        options = []
        for direction in (order, order[::-1]):
            a, b = direction
            if 4*len(bank[a]) + len(bank[b]) + 4*max(GAPS)*16 > LIMIT:
                continue
            oriented = dict(A=bank[a], B=bank[b])
            meta = [compose(n, stream, oriented, seq, ms)[1]
                    for seq in SEQS for ms in GAPS]
            if not all(it["can_retry"] for it in meta if it["gap_ms"]):
                continue
            dry = sum(not it["safe_gap"] for it in meta)
            options.append((dry, direction, oriented, meta))
        if not options:
            rejected["too_long_or_no_valid_pause"] += 1
            continue
        # Fixed before inference. Preserve historical direction when possible.
        dry, direction, oriented, meta = (options[0] if idx in PRIORITY else
                                         max(options, key=lambda p: p[0]))
        ref = anchors(n, {k: source[v]["ref"] for k, v in zip("AB", direction)})
        need(ref is not None, "anchor_drift")
        ident = dict(group=idx, swapped=direction == "BA", no_gap=dry,
                     weak="not_weak" not in pair["subsets"])
        key = (PRIORITY.index(idx) if idx in PRIORITY else len(PRIORITY), -dry, idx)
        candidates.append((key, ident, ref, oriented, meta))
    chosen = sorted(candidates, key=lambda v: v[0])[:GROUPS]
    need(len(chosen) >= 6, "insufficient_groups")
    plan = []
    fixed = []
    for _, ident, ref, bank, meta in chosen:
        jobs = []
        for seq, ms in [(k, 0) for k in "AB"] + [(s, g) for s in SEQS for g in GAPS]:
            wave, q = compose(n, stream, bank, seq, ms)
            jobs.append((wave, q))
        need([q for _, q in jobs[2:]] == meta, "unstable_plan")
        fixed.append((ident, [hashlib.sha256(x.tobytes()).hexdigest() for x, _ in jobs]))
        plan.append((ident, ref, jobs))
    need(len({d for _, signals in fixed for d in signals[:2]}) == 2*len(plan),
         "duplicate_signal")
    probe = [q for _, _, jobs in plan for _, q in jobs[2:]]
    info = dict(dev1=len(rows), candidates=len(candidates), rejected=dict(rejected),
                groups=len(chosen), group_plan=[p[0] for p in plan],
                dry_without_pivot=sum(not q["safe_gap"] for q in probe),
                dry_native_pivot=sum(q["safe_gap"] and not q["gap_ms"] for q in probe),
                safe_with_insert=sum(q["can_retry"] and q["gap_ms"] > 0 for q in probe),
                max_samples=max(q["samples"] for q in probe), plan_sha256=n.digest(fixed))
    return plan, info


def summarize_arm(n, ref, seq, result):
    calls, final = result
    first = calls[0][0]
    def one(row):
        need(row["status"] in STATUS, "unknown_status")
        return dict(tokens=row["tokens"], cap=row["_cap"], hit=row["_hit"],
                    status=row["status"], tie=bool(row["_hit"] == row["_cap"]))
    parts = calls[1] if len(calls) == 2 else []
    # Join even rejected parts only as a diagnostic, never as a replacement.
    return dict(first=one(first), first_score=measure(n, ref, seq, first["hyp"]),
                parts=[one(p) for p in parts],
                candidate=measure(n, ref, seq, "\n".join(p["hyp"] for p in parts)) if parts else None,
                retry=bool(final.get("retry_status")), recovered=bool(final.get("recovered")),
                used_parts=bool(final.get("used_parts")), pause=bool(final.get("pause_check")),
                incomplete=bool(final.get("check_incomplete")), status=final["status"],
                score=measure(n, ref, seq, final["hyp"]))


def paired(n, ref, case, arms):
    # Compare secondary calls only when both received the same first-pass route.
    on, off = (arms[k][0] for k in ("on", "off"))
    a, b = on[0][0], off[0][0]
    comparable = compare_prefix(a, b)
    phase = "first" if a["_hit"] else "none"
    if comparable and not a["_hit"]:
        if len(on) != len(off):
            comparable = False   # e.g. one side missed the 5.5 s retry window
        elif len(on) == 2:
            need(len(on[1]) == len(off[1]), "review_shape")
            for left, right in zip(on[1], off[1]):
                comparable &= compare_prefix(left, right)
                if left["_hit"]:
                    phase = "parts"
    out = dict(**case, phase=phase, prefix_checked=min(len(a["_prefix"]), len(b["_prefix"])),
               comparable=comparable, want_a=case["seq"].count("A"),
               want_b=case["seq"].count("B"))
    for k in arms:
        out[k] = summarize_arm(n, ref, case["seq"], arms[k])
    out["budget_tie"] = any(v["tie"] for v in [out["on"]["first"]] + out["on"]["parts"])
    out["timeout"] = any(v["status"] == "timeout" for k in arms
                         for v in [out[k]["first"]] + out[k]["parts"])
    if phase == "none" and comparable and not out["timeout"]:
        need(out["on"] == out["off"], "nonhit_result_drift")
    return out


def stable(row):
    return row["comparable"] and row["phase"] == "none" and not row["timeout"] and all(
        row[k]["status"] == "ok" and not row[k]["incomplete"] and
        row[k]["score"]["exact"] and row[k]["score"]["cues_exact"]
        for k in ("on", "off"))


def assess(rows, weak):
    # No deletion claim from a trigger alone. Require intact controls, a clean
    # off result and concordance of a private value and lexical cue for A.
    solo = all(stable(r) for r in rows if len(r["seq"]) == 1)
    baseline = {r["gap_ms"]: stable(r) for r in rows if r["seq"] == "AB"}
    for r in rows:
        on, off = r["on"], r["off"]
        u, v = on["score"], off["score"]
        r["solo_stable"] = solo
        r["ab_stable"] = baseline[r["gap_ms"]]
        r["new_missing_A"] = v["A"] == r["want_a"] and u["A"] < r["want_a"]
        r["new_tail_loss"] = v["tail_supported"] and not u["tail_supported"]
        r["new_unit_loss"] = v["units"] and not u["units"]
        r["gained_exact"] = u["exact"] and not v["exact"]
        r["first_short"] = on["first_score"]["A"] < r["want_a"]
        r["lost_after_replacement"] = bool(on["used_parts"] and not r["first_short"]
                                             and u["A"] < r["want_a"])
        r["restored_count"] = bool(on["used_parts"] and r["first_short"] and
                                   u["A"] == r["want_a"] and u["tail_ordered"])
        if r["seq"] not in ("ABA", "AAAAB"):
            verdict = "control"
        elif not r["comparable"] or r["timeout"]:
            verdict = "incomparable"
        elif r["phase"] == "none":
            verdict = "no_trigger"
        elif r["budget_tie"]:
            verdict = "budget_tie"
        elif weak or not solo or not r["ab_stable"]:
            verdict = "weak_controls"
        elif (off["status"] != "ok" or off["incomplete"] or
              not (v["exact"] and v["cues_exact"])):
            verdict = "off_unresolved"
        elif (r["new_missing_A"] and u["A_anchor"] < r["want_a"]
              and u["A_cue"] < r["want_a"]):
            verdict = ("loss_proxy" if on["status"] == "ok" and not on["incomplete"]
                       else "incomplete_loss_proxy")
        elif on["status"] != "ok" or on["incomplete"]:
            verdict = "incomplete"
        elif u["exact"] and u["cues_exact"]:
            verdict = "retained_proxy"
        else:
            verdict = "discordant"
        r["verdict"] = verdict


def total(rows):
    clear = [r for r in rows if r["verdict"] in ("loss_proxy", "retained_proxy")]
    return dict(n=len(rows), groups=len({r["group"] for r in rows}),
                resolved_proxy=len(clear), resolved_groups=len({r["group"] for r in clear}),
                loss_groups=len({r["group"] for r in clear if r["verdict"] == "loss_proxy"}),
                first=sum(r["phase"] == "first" for r in rows),
                parts_only=sum(r["phase"] == "parts" for r in rows),
                triggered_groups=len({r["group"] for r in rows if r["phase"] != "none"}),
                verdicts=dict(Counter(r["verdict"] for r in rows)),
                **{k:sum(r[k] for r in rows) for k in
                   ("new_missing_A", "new_tail_loss", "new_unit_loss", "gained_exact",
                    "restored_count", "lost_after_replacement", "budget_tie", "timeout")},
                by_arm={k:dict(ok=sum(r[k]["status"] == "ok" for r in rows),
                               exact=sum(r[k]["score"]["exact"] for r in rows),
                               units=sum(r[k]["score"]["units"] for r in rows),
                               recovered=sum(r[k]["recovered"] for r in rows),
                               retries=sum(r[k]["retry"] for r in rows))
                        for k in ("on", "off")})


def aggregate(rows):
    repeated = [r for r in rows if r["want_a"] > 1]
    return dict(repeated=total(repeated),
                by_actual_gap={k:total([r for r in repeated if r["safe_gap"] == flag])
                               for k, flag in (("pivot", True), ("no_pivot", False))},
                by_input={k:total([r for r in repeated if bool(r["gap_ms"]) == flag])
                          for k, flag in (("added_pause", True), ("direct_join", False))},
                by_sequence={seq:total([r for r in rows if r["seq"] == seq])
                             for seq in ("A", "B") + SEQS},
                rows=rows)


def exercise(model, methods, n, plan, tick, model_index):
    rows = []
    model.recognize([plan[0][2][0][0]])  # warm-up, same dev-only bank
    for i, (ident, ref, jobs) in enumerate(plan):
        group = []
        for j, (wave, case) in enumerate(jobs):
            order = ("on", "off") if (i+j+model_index) % 2 == 0 else ("off", "on")
            arms = {k: request(model, methods[k], wave) for k in order}
            row = paired(n, ref, case, arms)
            row.update(group=ident["group"], on_first=order[0] == "on")
            group.append(row)
            del arms
            tick()
        assess(group, ident["weak"])
        rows.extend(group)
    return aggregate(rows)


def remote(mode):
    need(__debug__ and Path.cwd() == ROOT and
         socket.gethostname() == "autodl-container-d9d74196c3-fc583f1c", "project_only")
    os.umask(0o077)
    import r3_cand5 as c
    import r3_number as n
    import r3_stream as stream
    methods = variants(stream.Engine)
    plan, info = build(c, n, stream)
    if mode == "check":
        return {k: v for k, v in info.items() if isinstance(v, int)}
    need(mode == "run", "mode")
    import torch
    import fcntl
    need(torch.cuda.is_available(), "cuda")
    need(not OUT.is_symlink() and OUT.parent.resolve(strict=True) == OUT.parent.absolute(),
         "output_path")
    OUT.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(OUT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(not (OUT/"summary.json").exists() and
             all(p.name == "progress.json" and not p.is_symlink() for p in OUT.iterdir()),
             "existing_results")
        report = dict(design=info, code_sha256=c.ac.digest(__file__),
                      engine_sha256=c.ac.digest(stream.__file__),
                      panel_sha256=c.ac.digest(n.__file__), metrics_sha256=c.ac.digest(n.met.__file__),
                      weights_and_pipeline={k:c.sp.seal(c.describe(*v)) for k,v in SPECS.items()},
                      auditory_verified=False, models={})
        count = 0
        size = len(SPECS) * sum(len(jobs) for _, _, jobs in plan)
        for index, (tag, spec) in enumerate(SPECS.items()):
            def progress(inc=1):
                nonlocal count
                count += inc
                n.save(OUT/"progress.json", dict(done=count, total=size, ts=time.time(), tag=tag))
            progress(0)
            model = c.factory(*spec)
            need(type(model) is stream.Engine, "engine_class")
            report["models"][tag] = exercise(model, methods, n, plan, progress, index)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        need(count == size, "coverage")
        n.save(OUT/"summary.json", report)
        return dict(completed_pairs=count)
    finally:
        os.close(fd)


def synthetic():
    """CPU-only fixtures. No data loaders, files, checkpoints or GPU calls."""
    import torch
    folder = Path(__file__).resolve().parents[2]/"11_最终交付"/"R03"
    if (folder/"engine.py").is_file():
        sys.path.append(str(folder))
    import r3_stream as stream
    import r3_number as n
    original = stream.Engine._batch
    methods = variants(stream.Engine)
    a, b = "abcde23", "vwxyz48"
    ref = anchors(n, {"A":a, "B":b})
    need(ref and not anchors(n, {"A":a, "B":"vwxyz23"}), "number_collision")
    need(not anchors(n, {"A":a, "B":"abcde48"}), "cue_collision")
    need(not measure(n, ref, "ABA", a)["tail_supported"], "false_tail")
    need(measure(n, ref, "ABA", b+a)["tail_supported"], "missing_first_not_last")
    need(count_blocks([1,1,1], [1,1]) == 1, "overlap")
    bank = dict(A=np.full(SR, .25, np.float32), B=np.full(SR, -.4, np.float32))

    for signal in bank.values():
        signal[::10] = 0

    class Batch(dict):
        def to(self, *args):
            return self

    class Processor:
        def __call__(self, audio, **kw):
            result = Batch()
            result.input_ids = torch.tensor([[151644]] * len(audio))
            result["input_ids"] = result.input_ids
            return result

    proc = Processor()
    proc.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids)))

    class Generator:
        device, dtype = "cpu", torch.float32
        thinker = SimpleNamespace(lm_head=torch.nn.Identity())

        def generate(self, input_ids, max_new_tokens, stopping_criteria, **kw):
            outputs = self.responses.pop(0)
            need(len(outputs) == len(input_ids) and len(stopping_criteria) == 1, "mock_route")
            finished = torch.zeros(len(outputs), dtype=torch.bool)
            for i in range(max_new_tokens):
                step = [151643 if finished[j] else (ord(s[i]) if i < len(s) else 151645)
                        for j, s in enumerate(outputs)]
                ids = torch.tensor(step)
                input_ids = torch.cat((input_ids, ids[:, None]), dim=1)
                self.thinker.lm_head(torch.zeros(len(outputs), 1, 1))
                finished |= (ids == 151645) | stopping_criteria[0](input_ids, None)
                if finished.all():
                    break
            return SimpleNamespace(sequences=input_ids)

    model = object.__new__(stream.Engine)
    model.w = SimpleNamespace(model=Generator(), processor=proc, _build_text_prompt=lambda *_:"")
    model.cfg = dict(per_sec=10, lang="", sparse=0, deadline=5, pauses=False, critical=.8, weak=.6)
    def run(wave, replies, gate):
        model.w.model.responses = list(replies)
        if gate == "original":
            return model.recognize([wave])[0]
        z = request(model, methods[gate], wave)
        need(not model.w.model.responses, "missing_call")
        return z

    rows, jobs, program = [], [], [[a]]
    for seq, gap in [(k, 0) for k in "AB"] + [(s, g) for s in SEQS for g in GAPS]:
        wave, case = compose(n, stream, bank, seq, gap)
        need(case["safe_gap"] == bool(gap), "synthetic_gap")
        normal = [[seq.replace("A", a).replace("B", b)]]
        damage = seq == "AAAAB" and gap > 0
        replies = normal + ([[a*2, a+b]] if damage else [])
        program.extend((normal + replies) if len(jobs) % 2 else (replies + normal))
        jobs.append((wave, case))
        orig = run(wave, replies, "original")
        arms = {"on":run(wave, replies, "on"), "off":run(wave, normal, "off")}
        need(orig["status"] == arms["on"][1]["status"] and
             orig["hyp"] == arms["on"][1]["hyp"], "enabled_drift")
        row = paired(n, ref, case, arms)
        row["group"] = "fixture"
        rows.append(row)
    assess(rows, False)
    result = aggregate(rows)
    need(rows[-1]["verdict"] == "loss_proxy" and rows[-1]["lost_after_replacement"]
         and rows[-1]["on"]["first"]["hit"] == 28 and rows[-1]["on"]["score"]["A"] == 3
         and rows[-1]["off"]["score"]["A"] == 4, "missed_loss")
    need(rows[-2]["verdict"] == "no_trigger", "no_pivot_long_rule")
    need(result["repeated"]["loss_groups"] == 1 and not rows[-1]["new_tail_loss"],
         "surviving_tail")
    need(a not in n.canonical(result) and b not in n.canonical(result) and
         "_prefix" not in n.canonical(result), "private_output")
    model.w.model.responses = program
    ticks = []
    panel = [(dict(group="fixture", weak=False), ref, jobs)]
    replay = exercise(model, methods, n, panel, lambda:ticks.append(1), 0)
    need(replay["repeated"] == result["repeated"] and len(ticks) == 8
         and not program, "paired_execution")
    assess(rows, True)
    need(rows[-1]["verdict"] == "weak_controls", "uncertain_reference")
    # An ordinary pause check can trigger on one batched side only.
    model.cfg["pauses"] = True
    split, trial = compose(n, stream, {k:np.tile(v, 3) for k,v in bank.items()}, "AB", 1200)
    replies = [[a+b], ["abcdefgh"*4+"x", b]]
    part = paired(n, ref, trial, {k:run(split, replies, k) for k in methods})
    need(part["phase"] == "parts" and part["on"]["incomplete"] and
         part["off"]["parts"][0]["status"] == "ok", "secondary_trigger")
    model.cfg["pauses"] = False
    model.cfg["per_sec"] = 1
    # Exact tie. Suppressing repeat still permits the cap and its regular retry.
    tie = [[("abcdefgh"*4)], [a, b]]
    both = {k:run(wave, tie, k) for k in methods}
    check = paired(n, ref, case, both)
    need(check["budget_tie"] and check["off"]["first"]["status"] == "cap" and
         check["off"]["recovered"] and check["on"]["recovered"], "cap_retry")
    both["off"][0][0][0]["_prefix"] = (0,) * 32
    try:
        paired(n, ref, case, both)
    except Blocked as err:
        need(str(err) == "prefix_diverged", "wrong_failure")
    else:
        raise Blocked("prefix_not_checked")
    need(stream.Engine._batch is original and "_batch" not in vars(model), "leaked_patch")
    # Exercise selection and duration checks on generated, independent markers.
    def fixture_pool(scope):
        need(scope == "dev1", "fixture_scope")
        return [dict(id=str(i), group="magic" if i<40 else "unused", sec=1.,
                     a=i, ref="xy"+chr(0x4e50+i)+str(100+i)) for i in range(487)]
    fake = SimpleNamespace(sp=SimpleNamespace(PART=Path("."), subset=fixture_pool),
                           ac=SimpleNamespace(digest=lambda _:DEV1,
                                              read_audio=lambda i:bank["A"]*(1+i/50)))
    plan, design = build(fake, n, stream)
    need(len(plan) == GROUPS and design["dry_without_pivot"] == GROUPS*3
         and design["safe_with_insert"] == GROUPS*3, "fixture_selection")
    return dict(fixtures=len(rows), synthetic_groups=len(plan))


def main():
    need(len(sys.argv) == 2 and sys.argv[1] in {"test", "check", "run"}, "usage")
    mode = sys.argv[1]
    # No downstream logger is allowed to print references, paths or hypotheses.
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
        summary = synthetic() if mode == "test" else remote(mode)
    print("[RG01]", mode, json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("[RG01] blocked", str(e) if isinstance(e, Blocked) else type(e).__name__,
              file=sys.stderr)
        sys.exit(2)
