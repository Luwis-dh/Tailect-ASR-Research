"""GC01. Separate installed processes, fixed dev1 cases plus the sole long validation.

python -B r3_guardcheck.py check     # CPU, no model construction, no result files
python -B r3_guardcheck.py run       # sequential GPU sessions and one cold invocation

Only numeric diagnostics leave memory. No script or model is imported from the
research factory for inference. Original inputs, installations and receipts are read-only.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time


ROOT = Path("/root/autodl-tmp")
WORK = ROOT / "tt_asr_R01"
APP = ROOT / "Tiantai_ASR_R03"
GUARD = APP / "guard51"
PY = APP / "runtime/bin/python"
DATA = ROOT / "tiantai_ready_1214"
RUNS = WORK / "runs"
OUT = RUNS / "R03_GC01"
SIX = RUNS / "R03_Six1"
HERE = Path(__file__).absolute()
DEV_SHA = "16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8"
CACHE_SHA = "cc4f50f953aa06a2266babf7ba47591b22d2d6a3d6ff93c433621e62ef059b21"
GUARD_SHA = "35657696265485d266c2e7f14b9afa9eebd0ae370f6fd6f096ea255d265f73d7"
FREEZE_SHA = "119a5a9365c1062409c2e04d2d976e58ceff6f09173758abaf16560c7be6ca8f"
SIX_BIND = "8dee81206d6120220cd12f28d7b02b0f31bff5e72c7a6777ce82e1a044bf805c"
SIX_DATA = "f659119897c0d65b49be5bafe2104297b85276e989e39b8b9f25e8e1a95e6a1f"
REQUIREMENTS = "bcc5b764ba74dc864a7dc9c7b46d972ed980b1fbe97514ea1b8d81e8d12e5249"
COMMON = ("transcribe.py", "session.py", "engine.py", "r3_reviewengine.py", "r3_stream.py", "policy.json")
SLOW = ("cced1c45579ec2fc", "81838a283183f7ed", "d280f5e46c00ae02")
PLAN = ("short", "dialect", *SLOW, *SLOW, *SLOW, "long")
TOTAL = 2 * len(PLAN) + 1
COUNTS = ("errors", "delete", "insert", "drop6", "neg_miss", "number_miss",
          "correction_miss", "failed", "echo", "blank")
NOW = time.monotonic


class GuardError(Exception):
    """Only fixed diagnostic codes are printed, never paths or exception details."""


def need(ok, code):
    if not ok:
        raise GuardError(code)


def canon(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def seal(obj):
    return hashlib.sha256(canon(obj).encode()).hexdigest()


def regular(p):
    need(p.is_absolute() and p.resolve(strict=True) == p and p.is_file(), "file_path")
    return p


def digest(p):
    with regular(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned(p, expected):
    raw = regular(p).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == expected, "input_digest")
    return raw


def verify_tree(path, files):
    need(path.resolve(strict=True) == path and path.is_dir() and
         {p.name for p in path.iterdir()} == set(files), "model_files")
    for name, value in files.items():
        need(Path(name).name == name and digest(path / name) == value, "model_digest")


def verify(launch):
    need(__debug__ and os.uname().nodename == "autodl-container-d9d74196c3-fc583f1c", "host")
    need(Path.cwd() == WORK and HERE == WORK / "r3_guardcheck.py" and
         all(p.resolve(strict=True) == p for p in (WORK, RUNS, GUARD, APP, DATA)), "root")
    need(PY.is_file() and os.access(PY, os.X_OK), "installed_python")
    need(regular(APP / ".R03").read_text() == "R03 runtime" and
         digest(APP / "requirements.lock") == REQUIREMENTS, "runtime")
    guard = json.loads(pinned(GUARD / "MODEL.json", GUARD_SHA))
    need(guard["system"] == "R03_guard51" and guard["control"] == "vcontrol" and
         guard["trained"] is False and guard["weights"] == "Tailect_v5.1" and
         guard["freeze"] == FREEZE_SHA and set(guard["script"]) == {*COMMON, "run.sh"}, "guard_id")
    for name, value in guard["script"].items():
        need(digest(GUARD / name) == value, "guard_program")
        if name in COMMON:
            need(digest(APP / name) == value, "different_decoder")
    need(os.access(GUARD / "run.sh", os.X_OK) and "model.safetensors" in guard["model"], "guard_entry")
    verify_tree(GUARD / "model", guard["model"])
    need(digest(APP / "qwen_asr/__init__.py") and not (GUARD / "qwen_asr").exists(), "qwen_root")
    qwen = seal(sorted((str(p.relative_to(APP)), digest(p)) for p in (APP / "qwen_asr").rglob("*.py")))

    # The registration is a static version manifest only. No sealed rows, outcomes
    # or listening files are opened. Compare the model descriptor, not the outer tag.
    models = json.loads(pinned(WORK / "state/R03_frozen.json", FREEZE_SHA))["manifest"]
    new, old = models["new"], models["vcontrol"]
    six = json.loads(pinned(SIX / "binding.json", SIX_BIND))
    need(six["metrics"] == digest(WORK / "R02_metrics.py") and
         six["policy"] == guard["script"]["policy.json"], "six_tools")
    need(seal(old) == guard["identity"] and seal(old["model"]) == six["systems"]["vcontrol"], "six_guard")
    need(old["model"]["model"]["same_pipeline"] is True and
         {k: v for k, v in old["model"]["model"]["weights"].items()
          if k != "trainer_state.json"} == guard["model"], "guard_weights")
    tag, step = new["spec"]
    label = tag.removeprefix("R03_")
    need(label in ("F1", "E3", "EC0") and seal(new["model"]) == six["systems"][label], "six_new")
    manifest = APP / "MODEL.json"
    installed = manifest.exists()
    need(not manifest.is_symlink() and (installed or not launch), "new_not_exported")
    if installed:
        main = json.loads(regular(manifest).read_bytes())
        need(main["system"] == "Tiantai_ASR_R03" and main["freeze"] == FREEZE_SHA and
             main["candidate"] == seal(new) and main["tag"] == tag and main["step"] == int(step) and
             main["adapter"] == new["model"]["model"]["adapter"]["sha256"] and
             main["exporter_sha256"] == digest(WORK / "r3_export6.py"), "new_id")
        need(all(main["script"][k] == guard["script"][k] for k in COMMON), "new_program")
        verify_tree(APP / "model", main["model"])
        shards = {k for k in main["model"] if k.endswith(".safetensors")}
        index = json.loads((APP / "model/model.safetensors.index.json").read_bytes())
        need(shards and shards == set(index["weight_map"].values()) and
             shards == set(main["verified_tensor_count"]), "new_shards")
    return label, dict(driver=digest(HERE), guard=GUARD_SHA, new=digest(manifest) if installed else None,
                       qwen=qwen, metrics=six["metrics"], dev1=DEV_SHA, six=SIX_DATA,
                       six_binding=SIX_BIND, new_six_tag=label, new_step=int(step))


def cases(metric, label):
    import soundfile as sf
    ids = list(map(int, pinned(RUNS / "R03_partition/dev1.ids", DEV_SHA).split()))
    need(len(ids) == 487 and ids == sorted(set(ids)), "dev1")
    roster = {"validation-" + str(i) for i in ids}
    alias = {metric.alias(i): i for i in roster}
    need(len(alias) == len(roster) and set(SLOW) <= alias.keys(), "dev1_alias")
    selected = {"short": "validation-2071", "dialect": "validation-4245",
                **{k: alias[k] for k in SLOW}}
    names = {v: k for k, v in selected.items()}
    need(len(names) == 5 and names.keys() <= roster, "selection")
    previous = {}
    for raw in pinned(SIX / "numeric.jsonl", SIX_DATA).splitlines():
        row = json.loads(raw)
        k = row["vcontrol"]["alias"]
        need(k in alias and k not in previous and row[label]["alias"] == k, "six_roster")
        previous[k] = row
    need(previous.keys() == alias.keys(), "six_coverage")

    def item(path, ref, long=False):
        p = Path(path)
        need(p.is_absolute() and str(p) == path and p.is_relative_to(DATA) and
             ".." not in p.parts and (long or p.is_relative_to(DATA / "audio")), "source_path")
        # Do not resolve a relative manifest path against a changed process cwd.
        info = sf.info(regular(p))
        sec = info.frames / info.samplerate
        need(info.channels == 1 and info.samplerate == 16000 and
             (sec > 30 if long else 0 < sec <= 30.001), "source_shape")
        return dict(path=p, duration=sec, ref=ref, stat=stamp(p))

    picked, seen = {}, set()
    # A pinned dev1-only cache avoids scanning the global validation manifest.
    for raw in pinned(RUNS / "R02_lastdev/release.jsonl", CACHE_SHA).splitlines():
        ident = re.search(rb'"id"\s*:\s*"(validation-[0-9]+)"', raw)
        need(ident is not None, "cache_id")
        key = ident[1].decode()
        need(key in roster and key not in seen, "cache_roster")
        seen.add(key)
        if key not in names:
            continue
        row = json.loads(raw)
        name = names[key]
        a = metric.alias(key)
        prior = previous[a]
        expected = {"short": "magic", "dialect": "yubao_sentence"}.get(name, "audio/110_audio")
        need(row["id"] == key and row["group"] == expected and metric.norm(row["ref"]), "case_identity")
        x = item(row["a"], row["ref"])
        for system in ("vcontrol", label):
            z = prior[system]
            need(z["duration"] == row["sec"] and abs(z["duration"] - x["duration"]) < .001 and
                 z["source"] == expected and set(z["counts"]) == set(COUNTS), "six_metadata")
        picked[name] = dict(**x, alias=a, six=prior)
    need(seen == roster and picked.keys() == selected.keys(), "dev1_coverage")
    lines = regular(DATA / "long_validation.jsonl").read_text(encoding="utf-8-sig").splitlines()
    need(len(lines) == 1, "long_count")
    long = json.loads(lines[0])
    ref = long.get("text")
    ref = ref.split("<asr_text>")[-1].strip() if isinstance(ref, str) else ""
    picked["long"] = item(long["audio"], ref if metric.norm(ref) else None, True)
    need(len({x["stat"][:2] for x in picked.values()}) == 6, "duplicate_source")
    return picked


def stamp(p):
    s = regular(p).stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def env_for(root, tmp):
    env = {k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
                                     "LD_LIBRARY_PATH", "CUDA_HOME") if k in os.environ}
    env.update(HOME=str(tmp), TMPDIR=str(tmp), HF_HOME=str(tmp / "hf"), XDG_CACHE_HOME=str(tmp / "cache"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               TOKENIZERS_PARALLELISM="false", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUTF8="1", PYTHONIOENCODING="UTF-8", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
               PATH="/usr/bin:/bin", LANG="C.UTF-8", LC_ALL="C.UTF-8")
    if root == GUARD:
        env["PYTHONPATH"] = str(GUARD) + ":" + str(APP)
    return env


PROBE = """
import sys, json, importlib.util
from pathlib import Path
import engine, r3_stream, r3_reviewengine, session, transcribe
root, app = Path.cwd(), Path(sys.argv[1])
assert Path(sys.prefix).resolve() == (app/'runtime').resolve()
assert engine.HERE == root and r3_stream.Engine.__init__ is engine.Engine.__init__
for m in (engine,r3_stream,r3_reviewengine,session,transcribe):
    assert Path(m.__file__).resolve().parent == root
assert Path(importlib.util.find_spec('qwen_asr').origin).resolve() == app/'qwen_asr/__init__.py'
assert json.loads((root/'policy.json').read_bytes())['lang'] == 'Tiantai'
assert (transcribe.LOAD_LIMIT,transcribe.READ_LIMIT,transcribe.SEGMENT_LIMIT)==(90,45,20)
"""


def probe(root, tmp):
    env = env_for(root, tmp)
    env["CUDA_VISIBLE_DEVICES"] = ""
    p = subprocess.run([str(PY), "-B", "-c", PROBE, str(APP)], cwd=root, env=env,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    need(p.returncode == 0, "module_origin")


def write(name, data):
    fd, temp = tempfile.mkstemp(dir=OUT)
    try:
        with os.fdopen(fd, "w", encoding="utf8") as f:
            f.write(canon(data) + "\n")
        os.replace(temp, OUT / name)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def progress(n, tag):
    write("progress.json", dict(done=n, total=TOTAL, ts=time.time(), tag=tag))


def secs(t):
    need(type(t) in (float, int) and math.isfinite(t) and t >= 0, "invalid_clock")
    return round(t, 6)


class Process:
    """Bounded reads of complete protocol lines. Never echo either pipe."""
    def __init__(self, role, tmp, path=None):
        root = APP if role == "r03" else GUARD
        self.role = role
        self.events = queue.Queue()
        self.first = None
        need(PY.is_file() and os.access(PY, os.X_OK), "missing_runtime")
        command = ["/bin/bash", str(GUARD / "run.sh"), "--session"]
        if role == "r03":
            command = [str(PY), "-B", "-u", str(APP / "session.py")]
        fd = None
        try:
            if path is not None:
                # Keep even the source filename out of process arguments.
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                arg = "/proc/self/fd/" + str(fd)
                need(Path(arg).resolve(strict=True) == path, "cli_source")
                command = ["/bin/bash", str(GUARD / "run.sh"), "--json", arg]
            self.start = NOW()
            self.proc = subprocess.Popen(command, cwd=root, env=env_for(root, tmp),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                start_new_session=True, pass_fds=() if fd is None else (fd,))
        finally:
            if fd is not None:
                os.close(fd)
        self.threads = []
        for pipe, answer in ((self.proc.stdout, True), (self.proc.stderr, False)):
            t = threading.Thread(target=self.reader, args=(pipe, answer), daemon=True)
            self.threads.append(t)
            t.start()

    def reader(self, pipe, answer):
        try:
            for raw in pipe:
                if answer:
                    self.events.put(("answer", raw, NOW()))
                elif raw.startswith(b"ready "):
                    self.events.put(("ready", None, NOW()))
                elif raw.startswith("片段 ".encode()) and self.first is None:
                    self.first = secs(NOW() - self.start)
        finally:
            if answer:
                self.events.put(("eof", None, NOW()))
            pipe.close()

    def wait(self, expected, n, deadline):
        while True:
            left = deadline - NOW()
            need(left > 0, "transport_timeout")
            try:
                key, raw, when = self.events.get(timeout=min(left, 3.))
                need(key == expected, "protocol_order")
                return raw, when
            except queue.Empty:
                progress(n, self.role)

    def close(self, force=False):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=0 if force else 15)
        except subprocess.TimeoutExpired:
            force = True
        # A multiprocessing resource tracker may briefly outlive its parent.
        # Ignore reaped or zombie processes. Never overlap two live workers.
        def active():
            for f in Path("/proc").glob("[0-9]*/stat"):
                try:
                    fields = f.read_bytes().rsplit(b") ", 1)[1].split()
                    if int(fields[2]) == self.proc.pid and fields[0] != b"Z":
                        return True
                except (OSError, ValueError, IndexError):
                    pass
            return False
        deadline = NOW() + 3
        while not force and active() and NOW() < deadline:
            time.sleep(.1)
        if force or active():
            force = True
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.proc.wait(timeout=10)
        for t in self.threads:
            t.join(3)
        if not force:
            need(all(not t.is_alive() for t in self.threads), "pipe_close")
            need(self.events.qsize() == 1 and self.events.get_nowait()[0] == "eof", "extra_output")
        return dict(exit=self.proc.returncode, wall_s=secs(NOW() - self.start),
                    forced=force, first_begin_s=self.first)


def describe(metric, key, rep, item, packet, wall, baseline):
    """Whitelisted numeric fields; keep strings only transiently for equality checks."""
    obj = json.loads(packet)
    rows = obj["segments"]
    text = obj["text"]
    need(isinstance(rows, list) and type(obj["complete"]) is bool and isinstance(text, str) and
         isinstance(obj["issues"], list), "response_type")
    joined = text == "\n".join(r["hyp"] for r in rows)
    cursor = 0.
    continuous = True
    for r in rows:
        a, b = r.get("start"), r.get("end")
        if not (type(a) in (float, int) and type(b) in (float, int) and
                abs(a - cursor) <= .0002 and 0 <= a < b and b - a <= 25.0002):
            continuous = False
            break
        cursor = b
    timeline = continuous and abs(cursor - item["duration"]) <= .0002
    valid = all(r["status"] in ("ok", "silent") and not r.get("check_incomplete") and
                (not r.get("empty") if r["status"] == "ok" else True) for r in rows)
    clean = metric.norm(text)
    passed = bool(joined and timeline and valid and clean and not obj["error"] and
                  not obj["issues"] and obj["complete"] and
                  obj["returned_segments"] == len(rows) == obj["total_segments"])
    first = next((r["first_stop"] for r in rows if r.get("first_stop")), None)
    retry = next((r["retry_status"] for r in rows if r.get("retry_status")), None)
    spans = [secs(r["elapsed"]) for r in rows if r.get("elapsed") is not None]
    warnings = dict(uncertain=text.count("[不确定]"), unclear=text.count("[听不清]"),
        marked_segments=sum("[不确定]" in r["hyp"] or "[听不清]" in r["hyp"] for r in rows),
        boundary=sum(bool(r.get("boundary_start") or r.get("boundary_end")) for r in rows),
        conflicts=sum(bool(r.get("critical_conflict") or r.get("review_conflict")) for r in rows),
        checked=sum(bool(r.get("pause_check")) for r in rows),
        check_incomplete=sum(bool(r.get("check_incomplete")) for r in rows),
        first_repeat=sum(r.get("first_stop") == "repeat" for r in rows),
        first_cap=sum(r.get("first_stop") == "cap" for r in rows),
        retried=sum(bool(r.get("retry_status")) for r in rows),
        recovered=sum(bool(r.get("recovered")) for r in rows),
        repeat_left=sum(r["status"] == "repeat" for r in rows),
        cap_left=sum(r["status"] == "cap" for r in rows),
        timeouts=sum(r["status"] == "timeout" for r in rows))
    result = dict(case=key, rep=rep, duration_s=secs(item["duration"]), complete=obj["complete"],
                  issues=len(obj["issues"]), passed=passed, joined=joined, timeline=timeline,
                  segments=len(rows), hyp_chars=len(clean), warnings=warnings, wall_s=secs(wall),
                  load_s=secs(obj["load_seconds"]) if obj["load_seconds"] is not None else None,
                  elapsed_s=secs(obj["elapsed"]), segment_sum_s=secs(sum(spans)),
                  segment_max_s=max(spans, default=None), reference_available=item["ref"] is not None,
                  counts=None, six=None)
    # Never score the supervisor's fixed failure message as recognized speech.
    if item["ref"] and joined and not obj["error"] and rows:
        status = next((r["status"] for r in rows if r["status"] not in ("ok", "silent")), "ok")
        if status not in metric.STATUSES:
            status = "error"
        score = metric.score(dict(ref=item["ref"], hyp=text, status=status))
        result["counts"] = {k: int(score[k]) for k in COUNTS}
        result["ref_chars"] = len(metric.norm(item["ref"]))
    if "six" in item:
        prior = item["six"][baseline]
        old = prior["counts"]
        flags_equal = (first == prior["first_stop"] and retry == prior["retry_status"] and
                       bool(warnings["recovered"]) == prior["recovered"] and
                       bool(warnings["check_incomplete"]) == prior["check_incomplete"])
        result["six"] = dict(alias=item["alias"], counts_match=result["counts"] == old,
            status_match=len(rows) == 1 and rows[0]["status"] == prior["status"],
            flags_match=flags_equal, reference_s=secs(prior["seconds"]),
            errors=old["errors"], delete=old["delete"], insert=old["insert"])
    return result, text


def measure(role, order, dataset, tmp, metric, baseline, offset):
    cold = role == "guard_cli"
    data = []
    reps = {}
    progress(offset, role)
    single = dataset["long"] if cold else None
    if single:
        need(single["stat"] == stamp(single["path"]), "source_changed")
    proc = Process(role, tmp, single["path"] if single else None)
    ready = None
    finished = False
    try:
        if not cold:
            _, t = proc.wait("ready", offset, proc.start + 120.)
            ready = secs(t - proc.start)
            need(Path("/proc", str(proc.proc.pid), "exe").samefile(PY), "wrong_session_runtime")
        for key in order:
            item = dataset[key]
            need(stamp(item["path"]) == item["stat"], "source_changed")
            reps[key] = reps.get(key, 0) + 1
            t = proc.start if cold else NOW()
            if not cold:
                proc.proc.stdin.write((canon(dict(audio=str(item["path"]))) + "\n").encode())
                proc.proc.stdin.flush()
            # Bound a broken transport, never shorten the installed per-stage watchdogs.
            deadline = t + (190. if cold else 95.) + 25 * math.ceil(item["duration"] / 2)
            raw, arrival = proc.wait("answer", offset + len(data), deadline)
            data.append(describe(metric, key, reps[key], item, raw, arrival - t, baseline))
            need(stamp(item["path"]) == item["stat"], "source_changed")
            progress(offset + len(data), role)
        finished = True
    finally:
        stats = proc.close(force=not finished)
    need(not stats["forced"], "process_cleanup")
    need(stats["exit"] == (2 if cold and not data[0][0]["complete"] else 0), "process_exit")
    stats["ready_s"] = ready
    stats["load_s"] = data[0][0]["load_s"]
    stats["sum_request_wall_s"] = secs(sum(v["wall_s"] for v, _ in data))
    stats["sum_segment_s"] = secs(sum(v["segment_sum_s"] for v, _ in data))
    stats["max_request_wall_s"] = max(v["wall_s"] for v, _ in data)
    return data, stats


def aggregate(pairs):
    rows = [v for v, _ in pairs]
    scored = [v for v in rows if v["counts"] is not None]
    same = [v["six"] for v in rows if v["six"] is not None]
    return dict(n=len(rows), complete=sum(r["complete"] for r in rows),
                passed=sum(r["passed"] for r in rows), scored=len(scored),
                ref_chars=sum(r["ref_chars"] for r in scored),
                counts={k: sum(r["counts"][k] for r in scored) for k in COUNTS},
                warnings={k: sum(r["warnings"][k] for r in rows) for k in rows[0]["warnings"]},
                six_n=len(same), six_counts_match=sum(r["counts_match"] for r in same),
                six_flags_match=sum(r["flags_match"] for r in same),
                six_status_match=sum(r["status_match"] for r in same))


def group(metric, data, stats):
    repeated = {}
    for key in SLOW:
        parts = [(r, s) for r, s in data if r["case"] == key]
        if not parts:
            continue
        need(len(parts) == 3, "repeat_count")
        repeated[key] = dict(n=len(parts), exact=len({s for r, s in parts}) == 1,
            normalized=len({metric.norm(s) for r, s in parts}) == 1,
            all_passed=all(r["passed"] for r, s in parts),
            median_s=statistics.median(r["wall_s"] for r, s in parts),
            min_s=min(r["wall_s"] for r, s in parts), max_s=max(r["wall_s"] for r, s in parts))
    return dict(process=stats, requests=aggregate(data), repeats=repeated,
                unique_first=aggregate([(r, s) for r, s in data if r["rep"] == 1]),
                rows=[v for v, _ in data])


def compare(metric, left, right):
    (a, s), (b, t) = left, right
    need((a["case"], a["rep"], a["duration_s"]) == (b["case"], b["rep"], b["duration_s"]), "pair")
    good = a["passed"] and b["passed"]
    delta = None
    if a["counts"] is not None and b["counts"] is not None:
        delta = {k: a["counts"][k] - b["counts"][k] for k in ("errors", "delete", "insert")}
    return dict(case=a["case"], rep=a["rep"], both_passed=good,
                exact=good and s == t, normalized=good and metric.norm(s) == metric.norm(t),
                left_minus_right=delta, same_warnings=a["warnings"] == b["warnings"])


def run(dataset, tmp, metric, label, report):
    paired = {}
    offset = 0
    for role, order, system in (("guard_session", PLAN, "vcontrol"), ("r03", PLAN, label),
                                ("guard_cli", ("long",), "vcontrol")):
        data, stats = measure(role, order, dataset, tmp, metric, system, offset)
        paired[role] = data
        report["systems"][role] = group(metric, data, stats)
        offset += len(data)
        report["done"] = offset
    sessions = paired["guard_session"]
    report["guard_minus_r03"] = [compare(metric, a, b) for a, b in zip(sessions, paired["r03"], strict=True)]
    cli = compare(metric, paired["guard_cli"][0], sessions[-1])
    report["cold_vs_warm_long"] = cli
    systems = report["systems"].values()
    report["runtime_pass"] = offset == TOTAL and all(g["requests"]["passed"] == g["requests"]["n"] for g in systems)
    report["six_counts_and_flags_match"] = all(
        a["six_counts_match"] == a["six_flags_match"] == a["six_status_match"] == a["six_n"]
        for a in (g["requests"] for g in systems))
    report["repeat_exact"] = all(v["exact"] for g in systems for v in g["repeats"].values())
    report["cold_warm_exact"] = cli["exact"]


def prepare(launch, tmp):
    label, binding = verify(launch)
    import R02_metrics as metric
    need(Path(metric.__file__).resolve() == WORK / "R02_metrics.py", "metrics_origin")
    metric.STATUSES = ("ok", "timeout", "cap", "repeat", "error", "empty", "silent", "partial")
    dataset = cases(metric, label)
    for root in (GUARD, APP):
        probe(root, tmp)
    return dataset, metric, label, binding


@contextmanager
def exclusive_output():
    import fcntl
    fd = os.open(OUT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(not any(OUT.iterdir()), "output_not_empty")
        yield
    finally:
        os.close(fd)


def main():
    need(sys.argv[1:] in (["check"], ["run"]), "mode")
    os.umask(0o077)
    sys.dont_write_bytecode = True
    if sys.argv[1] == "check":
        with tempfile.TemporaryDirectory() as d:
            dataset, _, _, binding = prepare(False, Path(d).resolve())
        print("[GC01 CHECK]", len(dataset), TOTAL, int(binding["new"] is not None), flush=True)
        return 0
    need(os.uname().nodename == "autodl-container-d9d74196c3-fc583f1c" and Path.cwd() == WORK and
         RUNS.resolve(strict=True) == RUNS and OUT.resolve() == OUT, "run_root")
    OUT.mkdir(mode=0o700, exist_ok=True)
    with exclusive_output():
        progress(0, "verify")
        report = dict(protocol="GC01", runtime_pass=False, total=TOTAL, done=0, systems={})
        try:
            with tempfile.TemporaryDirectory(dir=OUT) as d:
                tmp = Path(d)
                start = NOW()
                dataset, metric, label, report["binding"] = prepare(True, tmp)
                report["verify_s"] = secs(NOW() - start)
                run(dataset, tmp, metric, label, report)
        except BaseException as exc:
            report["failure"] = str(exc) if isinstance(exc, GuardError) else "runtime_error"
            report["runtime_pass"] = False
            write("summary.json", report)
            progress(report["done"], "failed")
            raise
        write("summary.json", report)
        progress(TOTAL, "done" if report["runtime_pass"] else "incomplete")
        print("[GC01 DONE]", TOTAL, int(report["runtime_pass"]), int(report["six_counts_and_flags_match"]))
        return 0 if report["runtime_pass"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GuardError as exc:
        print("[GC01 ERROR]", str(exc), file=sys.stderr)
        raise SystemExit(2) from None
    except Exception as exc:
        print("[GC01 ERROR]", type(exc).__name__, file=sys.stderr)
        raise SystemExit(2) from None
