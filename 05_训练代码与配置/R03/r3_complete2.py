"""Post-report audit of completion indicators on R03 registered traces.

No re-decode, audio, labels, external path arguments or training code.
The supervision fields are approximated from stored model outputs only.
This cannot measure IPC, deadlines in a launched worker or semantic fidelity.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import tempfile

BASE = Path("/root/autodl-tmp/tt_asr_R01")
HOST = "autodl-container-d9d74196c3-fc583f1c"
PARTITION = "34281230794cf27fba5539697b3a79841a32a74d5f0f2d0b858f5dc3e0bca37b"
MODES = ("batch", "single")
STATES = ("ok", "silent", "timeout", "cap", "repeat", "error", "empty", "partial")
FLAGS = ("incomplete", "status_failed", "extra_vs_status", "timeout", "partial", "repeat",
         "cap", "error", "empty", "unexpected_speech", "check_incomplete",
         "no_body", "all_silent", "any_silent", "incomplete_or_no_body",
         "review_timeout", "retry_timeout", "any_observed_timeout", "recovered",
         "any_observed_first_stop", "full_trace", "trace_not_full", "multiple_outer_pieces")
# Store all observed reasons, including nested ones. Missing telemetry is not a failure.
DETAIL = set(FLAGS) - {"full_trace", "trace_not_full"}


def require(cond):
    if not cond:
        raise ValueError("invalid input at %d" % sys._getframe(1).f_lineno)


def fingerprint(h):
    return type(h) is str and re.fullmatch("[0-9a-f]{64}", h) is not None


def hashed(raw):
    return hashlib.sha256(raw).hexdigest()


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


SKIP = object()


def checked(p, expect=SKIP):
    require(p.is_file() and p.resolve() == BASE / p and not p.is_absolute())
    if expect is not SKIP:
        require(fingerprint(expect))
    data = p.read_bytes()
    require(expect is SKIP or hashed(data) == expect)
    return data


def read(p, expect=SKIP):
    return json.loads(checked(p, expect))


def body(hyp):
    # Same as transcribe.has_content. Whitespace, punctuation and markers alone are not content.
    return any(c.isalnum() for c in hyp.replace('[听不清]', '').replace('[不确定]', ''))


def events(row, legacy=False):
    if legacy:
        require("pieces" not in row and row["status"] in STATES and type(row["hyp"]) is str)
        e = {"trace_not_full"}
        if row["status"] != "ok":
            e.update({"status_failed", "incomplete", row["status"]})
        if row["status"] == "timeout":
            e.add("any_observed_timeout")
        if not body(row["hyp"]):
            e.add("no_body")
        if e & {"incomplete","no_body"}:
            e.add("incomplete_or_no_body")
        return e
    pieces = row["pieces"]
    require(isinstance(pieces, list) and pieces and row["status"] in STATES and type(row["hyp"]) is str)
    require(row["status"] == next((p["status"] for p in pieces
                                  if p["status"] not in ("ok", "silent")), "ok"))
    e = set()
    if row["status"] != "ok":
        e.add("status_failed")
    if len(pieces) > 1:
        e.add("multiple_outer_pieces")
    if all(p["status"] == "silent" for p in pieces):
        e.add("all_silent")
    if not body(row["hyp"]):
        e.add("no_body")
    if all(p.get("trace_complete") is True for p in pieces):
        e.add("full_trace")
    else:
        e.add("trace_not_full")
    for p in pieces:
        s = p["status"]
        require(s in STATES and type(p["hyp"]) is str)
        for k in ("empty", "check_incomplete", "recovered", "trace_complete"):
            require(k not in p or type(p[k]) is bool)
        if s not in ("ok", "silent"):
            e.add(s)
        if s == "silent":
            e.add("any_silent")
            if body(p["hyp"]):
                e.add("unexpected_speech")
        if s == "ok" and (p.get("empty") or not body(p["hyp"])):
            e.add("empty")
        if p.get("check_incomplete"):
            e.add("check_incomplete")
        for key, reason in (("check_status", "review_timeout"), ("retry_status", "retry_timeout")):
            z = p.get(key, [])
            require(type(z) is list and all(v in STATES for v in z))
            if "timeout" in z:
                e.add(reason)
        if p.get("first_stop"):
            require(p["first_stop"] in ("cap", "repeat"))
            e.add("any_observed_first_stop")
        if p.get("recovered"):
            e.add("recovered")
    if e & {"timeout", "review_timeout", "retry_timeout"}:
        e.add("any_observed_timeout")
    if e & {"status_failed", "empty", "unexpected_speech", "check_incomplete"}:
        e.add("incomplete")
        if "status_failed" not in e:
            e.add("extra_vs_status")
    if e & {"incomplete", "no_body"}:
        e.add("incomplete_or_no_body")
    return e


def summarize(rows):
    counts = {k: sum(k in v for v in rows.values()) for k in FLAGS}
    counts.update(n=len(rows), proxy_complete=len(rows)-counts["incomplete"])
    require(counts["incomplete"] == counts["status_failed"] + counts["extra_vs_status"])
    return counts


def compare(left, right):
    def changes(k):
        both = sum(k in left[i] and k in v for i, v in right.items())
        return dict(both=both, left_only=sum(k in left[i] for i in right)-both,
                    right_only=sum(k in v for v in right.values())-both)
    require(set(right) <= set(left))
    return dict(n=len(right), **{k: changes(k) for k in (
        "incomplete", "status_failed", "no_body", "incomplete_or_no_body", "any_observed_timeout")})


def update(rows, row, mode, legacy=False):
    ident = row["id"]
    require(re.fullmatch(r"validation-[1-9][0-9]{0,3}", ident) and int(ident[11:]) <= 6234)
    require(row["mode"] == mode)
    if mode == "single":
        require(row["group_size"] == 1 and row["group_first"] == ident)
        require(math.isfinite(row["elapsed"]) and row["elapsed"] > 0)
    alias = hashed(ident.encode())[:16]  # R02_metrics.alias, same join key as slices
    require(alias not in rows)
    rows[alias] = events(row,legacy)


def traces(root, model, mode, plan, auth, verified, ordered, num):
    name = model + "_" + mode
    token = dict(freeze=auth, identity=plan["all_models"][model])
    require(read(root/(model+"_model.json")) == token)
    rec = read(root/(name+".receipt.json"))
    require(rec == verified[name] and rec["mode"] == mode and rec["n"] == num)
    require(all(rec[k] == v for k, v in token.items()))
    require(fingerprint(rec["sha256"]))
    raw = checked(root/(name+".jsonl"), rec["sha256"])
    ids, rows = [], {}
    for line in raw.splitlines():
        obj = json.loads(line)
        update(rows, obj, mode, model in ("base","v51"))
        ids.append(obj["id"])
    require(num == len(rows) and hashed(packed(ids)) == ordered)
    return rows


def audit(args):
    import fcntl
    require(__debug__ and socket.gethostname() == HOST and Path.cwd() == BASE)
    with open("state/R03_registry.lck", "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        scope, auth = args.scope, args.authorization
        require(scope in ("dev2", "lock") and all(map(fingerprint, (auth, args.report, args.judged))))
        root = Path("runs")/("R03_reg_"+scope)
        listen = Path("runs")/("R03_listening_"+scope)
        freeze = Path("state")/("R03_dev2.json" if scope == "dev2" else "R03_frozen.json")
        # No prediction access before the review, report and declared fingerprints agree.
        report = read(root/"report.json", args.report)
        judged = read(root/"judged.json", args.judged)
        plan = read(freeze, auth)
        require(report["scope"] == scope == plan["scope"])
        require(report["freeze"] == judged["freeze"] == auth)
        require(plan["partition_sha256"] == PARTITION)
        require(plan["protocol"] == ("R03_DEV2_V1" if scope == "dev2" else "R03_LOCK_V1"))
        for code in ("r3_register6.py", "accept.py", "r3_stream.py", "r3_reviewengine.py",
                     "r3_regwork.py", "engine.py", "r3_slices3.py"):
            checked(Path(code), plan["technical"][code])
        for kind in ("observation", "judgments"):
            proof = read(Path("R03_"+scope+"_"+kind+".json"), judged[kind])
            require(proof["scope"] == scope and proof["freeze"] == auth and proof["event"] == kind)
        require(proof["blinded"] == judged["blinded"])
        checked(listen/"blinded.json", judged["blinded"])
        checked(root/"exposures.json", report["exposures"])
        if scope == "lock":
            checked(root/"uncertainty"/"summary.json", report["uncertainty"])
        rec = read(root/"receipts.json", report["outputs"])
        observed = read(root/"observed.json")
        require(observed["freeze"] == auth and observed["observation"] == judged["observation"])
        require(observed["predictions"] == report["outputs"])
        slices = read(root/"slices.json", report["slices"])["inputs"]["sha256"]
        names = plan["order"]
        require(len(names) == len(set(names)) and set(names) == set(plan["all_models"]) == set(plan["manifest"]))
        classic = {"base", "v51", "r02", "vcontrol", "bcontrol"}
        if scope == "lock":
            require(set(names) == classic | {"new"})
        else:
            require(classic < set(names) and all(re.fullmatch(r"E[A-Za-z]*[0-9]+|F[012]", x)
                                                for x in set(names) - classic))
        for name in names:
            require(hashed(packed(plan["manifest"][name])) == plan["all_models"][name])
        require(set(rec) == {k+"_"+m for k in names for m in MODES})
        require(slices == {m: {k: rec[k+"_"+m]["sha256"] for k in names} for m in MODES})
        order = read(root/"input_receipt.json")
        counts = {"batch": 1428 if scope == "dev2" else 4284, "single": rec["base_single"]["n"]}
        require(0 < counts["single"] <= counts["batch"] == order["rows"])
        results = {}
        for mode in MODES:
            results[mode] = {k: traces(root, k, mode, plan, auth, rec, order["ordered_"+mode], counts[mode])
                             for k in names}
        stats = dict(freeze=auth, report=args.report, judged=args.judged, outputs=report["outputs"],
                     script=hashed(checked(Path("r3_complete2.py"))), scope=scope,
                     batch={}, single={}, anomalies={}, own_batch_vs_single={})
        for mode, versions in results.items():
            keys = set(versions["base"])
            stats["anomalies"][mode] = {}
            for name, rows in versions.items():
                require(set(rows) == keys)
                stats[mode][name] = dict(counts=summarize(rows), versus={m: compare(rows, versions[m])
                                           for m in ("v51", "base", "r02", "vcontrol") if m != name})
                stats["anomalies"][mode][name] = {i: sorted(v & DETAIL) for i, v in rows.items() if v & DETAIL}
        for name in names:
            stats["own_batch_vs_single"][name] = compare(results["batch"][name], results["single"][name])
        out = Path("runs")/("R03_complete_"+scope)
        require(out.resolve() == BASE/out)
        out.mkdir(mode=0o700, exist_ok=True)
        path = out/"summary.json"
        raw = packed(stats)
        if not path.exists():
            fd, name = tempfile.mkstemp(dir=out)
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(raw)
                    f.flush()
                    os.fsync(f.fileno())
                os.link(name, path)
            finally:
                os.unlink(name)
        require(raw == checked(path))
        print("[COMPLETE PROXY]", scope, len(names), hashed(raw))


def selftest():
    require(events(dict(status="ok",hyp="甲"),True)=={"trace_not_full"})
    require(events(dict(status="cap",hyp="[听不清]"),True)=={"trace_not_full","status_failed","cap","incomplete","incomplete_or_no_body","no_body"})
    def piece(s="ok", text="示例", **kw):
        return dict(status=s, hyp=text, **kw)
    def row(*ps):
        return dict(status=next((p["status"] for p in ps if p["status"] not in ("ok", "silent")), "ok"),
                    pieces=list(ps), hyp="\n".join(p["hyp"] for p in ps))
    missing = piece(text="[不确定]。", empty=False)
    silent = piece("silent", "[听不清]", empty=True)
    failed = piece(text="待查", check_status=["ok", "timeout"], check_incomplete=True)
    a = events(row(failed))
    require(set(("extra_vs_status", "review_timeout", "incomplete")) <= a and "status_failed" not in a)
    require("incomplete" in events(row(piece(), missing)))
    require("incomplete" not in events(row(silent)) and "no_body" in events(row(silent)))
    require("no_body" not in events(row(piece(), silent)))
    require("unexpected_speech" in events(row(piece("silent"))))
    b = events(row(piece("partial", check_incomplete=True), piece("timeout")))
    c = events(row(piece(recovered=True, first_stop="cap", retry_status=["ok", "ok"], trace_complete=True)))
    require("incomplete" not in c and "full_trace" in c and "recovered" in c)
    d = events(row(piece("repeat", first_stop="repeat", retry_status=["timeout", "ok"])))
    require({"incomplete", "repeat", "retry_timeout"} <= d)
    x = dict(a=a, b=b, c=c, d=d)
    require(summarize(x)["incomplete"] == 3 and summarize(x)["extra_vs_status"] == 1)
    require(compare(x, dict(a=b, c=a, d=c))["incomplete"] == dict(both=1, left_only=1, right_only=1))
    z = dict(row(piece()), id="validation-1", group_first="validation-1", mode="single",
             group_size=1, elapsed=1.)
    q = {}
    update(q, z, "single")
    require(len(q) == 1 and all(re.fullmatch("[0-9a-f]{16}", k) for k in q))
    for invalid in (dict(z, id="validation-2", group_first="validation-2", status="partial"), dict(z, id="bad"), z):
        try:
            update(q, invalid, "single")
        except ValueError:
            pass
        else:
            raise RuntimeError("guard failed")
    print("[PASS] completion, silent, no-body, review, recovery, overlap, paired, duplicate guards")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=("dev2", "lock"), nargs="?")
    parser.add_argument("--authorization")
    parser.add_argument("--report")
    parser.add_argument("--judged")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            selftest()
        else:
            audit(args)
    except Exception as exc:
        where = exc.__traceback__
        while where.tb_next is not None:
            where = where.tb_next
        print("[FAIL] completion", type(exc).__name__, "line", where.tb_lineno, str(exc) if type(exc) is ValueError and re.fullmatch(r"invalid input at [0-9]+", str(exc)) else "")
        sys.exit(2)
