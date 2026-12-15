"""合成队列测试。所有文件仅写在本目录自己的临时子目录中。
实际评分器、网络、录音、项目题库和模型不会启动或打开。
执行   python -X utf8 -B harnessreview/check_queue.py
"""
from contextlib import nullcontext, redirect_stdout
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
import hashlib
import io
import json
import math
import os
import re
import sys
import time

import numpy as np

from check_harness import HERE, BASE, read_functions, rejects


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, s):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", newline="\n", encoding="utf8") as f:
        f.write(s)


def immutable(p, d):
    s = json.dumps(d, sort_keys=True, indent=1) + "\n"
    if not p.is_file():
        write(p, s)
    assert p.read_bytes() == s.encode()
    return sha(p)


def run(tmp):
    # ROOT is always synthetic. Mocks do not call the model or open a source item.
    root = tmp / "toy"
    d = json.loads((BASE / "core/draft8.json").read_text(encoding="utf-8-sig"))
    pol = read_functions("core/policy8.py", "NAT PRIMARY BASE AUDIO MORE ITEMS arm produce")
    p = json.loads(json.dumps(pol["produce"](d), sort_keys=True))
    sig = hashlib.sha256(b"not-a-real-lock").hexdigest()
    p["label"] = "Intentional_Simulation"
    oc = read_functions("core/orchestrate8.py", "families gpu_tasks needs validated completed")
    tasks, needs = oc["validated"](p)
    route = read_functions("core/intake8.py", "NAT GOLD_FREE DIAG SEALED path8 bank8",
                           ROOT=root, BANKS=root/"banks", GLOSS=root/"spoken"/"gloss")
    path = route["path8"]
    bank = route["bank8"]
    assert path("natural") == path("scarce") == path("phone")
    assert bank("natural") != bank("scarce") != bank("phone") == bank("core")
    assert bank("gloss", "rival") != bank("gloss")
    assert bank("spoken") == bank("general") == bank("playback") == bank("core")
    rejects(path, "reserve")
    rejects(path, "test")
    ids = ["A0", "B1", "C2", "D3", "E4"]
    models = read_functions("core/run8.py", "dump immutable_hash")
    folder = root / "formal" / p["label"]
    tables = folder / "tables"

    def source(part):
        return [dict(id=x) for x in ids]

    for mode, part, method in tasks:
        if mode == "text":
            spec = p["models"][method]
            f = folder / part / method
            q = path(part)
            b = bank(part, spec.get("role"))
            for item in [q, b]:
                if not item.exists():
                    write(item, "simulation\n")
            who = dict(run=sig, model=method, panel=part, spec=spec, query=sha(q), bank=sha(b), limit=0)
            write(f.with_suffix(".identity"), models["dump"](who))
            out = f.with_suffix(".jsonl")
            text = [dict(id=i, text="", complete=True, perf=dict(segments=1, duration=1., time=0.)) for i in ids]
            write(out, "".join(json.dumps(z) + "\n" for z in text))
            summary = dict(signature=models["immutable_hash"](part, who), outputs=sha(out), method=method,
                           panel=part, n=len(ids), incomplete=0, seconds=len(ids), compute=0, segments=len(ids))
            write(f.with_suffix(".summary.json"), models["dump"](summary))
        else:
            assert mode == "hear"
            src = folder / "hear" / method / part
            write(src / "scope.sha", "simulation")
            matrices = {}
            for name, meta in p["sound"].items():
                if p["sound"][meta.get("source", name)]["family"] != method:
                    continue
                mat = np.arange(len(ids)*2, dtype="f").reshape(-1, 2)
                z = src / (name + ".npz")
                np.savez(z, qid=ids, rid=["A", "B"], score=mat, raw=mat, t=mat/10)
                matrices[z.name] = sha(z)
            immutable(src/"completed.json", dict(group=method, panel=part, signature=sig, hashes=matrices, n=len(ids)))
    assert all(oc["completed"](folder, j) for j in tasks)

    unique = set()
    calls = []
    crashed = set()
    def mock_score(argv, **kwargs):
        assert argv[:3] == [sys.executable, "-B", "-u"]
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        command = Path(argv[3])
        assert command.is_relative_to(root)
        kind, part, name = current["type"], current["panel"], current["name"]
        calls.append(name)
        if kind == "natural":
            assert command.name == "natscore8.py" and argv[4:8] == [part, "--seal", p["natural_sha"], "--text"]
            output = [root / "natural" / (part + "_score.json")]
        elif kind == "meaning":
            assert command.name == "score.py" and argv[-2:] == ["--out", name]
            output = [root / "meaning" / ("audit_" + name) / n for n in ("summary.json", "items.jsonl")]
        elif kind == "alias":
            assert argv[4:] == [sig, part]
            output = [tables / (name+".json")]
        else:
            dest = Path(argv[argv.index("--out") + 1])
            output = [dest]
            assert dest == tables / (name + ".json")
            if "--private" in argv:
                output.append(Path(argv[argv.index("--private") + 1]))
            if kind == "ledger":
                output.append(dest.with_suffix(".audit.json"))
            if kind == "continuity" and part != "phone":
                output.append(dest.with_suffix(".private.json"))
        if part in ["phone", "natural", "scarce"]:
            assert "--private" not in argv and len(output) == 1
        for f in output:
            assert f.is_relative_to(root) and not f.exists() and f not in unique
        if kind in ("meaning", "natural", "main") and kind not in crashed:
            crashed.add(kind)
            write(output[0], "SIMULATED INTERRUPTION")
            return NS(returncode=1, stdout=b"", stderr=b"")
        for f in output:
            unique.add(f)
            write(f, "simulated output")
        return NS(returncode=0, stdout=b"", stderr=b"")

    proc = NS(run=mock_score, PIPE=0)
    options = dict(ROOT=root, sha_file=sha, immutable=immutable, with_lock=lambda _: nullcontext(),
                   os=os, re=re, sys=sys, time=time, subprocess=proc, path8=path, bank8=bank, in8=source,
                   immutable_hash=models["immutable_hash"])
    adapter = read_functions("core/scorejob8.py", "job scores checks dependencies", **options)
    job = adapter["job"]
    audit = read_functions("core/integrity8.py", "audit", **options)["audit"]
    count_tries = 0
    bridges = {"orchestrate8": NS(needs=oc["needs"]), "scorejob8": NS(dependencies=adapter["dependencies"])}
    with redirect_stdout(io.StringIO()), patch.dict(sys.modules, bridges):
        for current in p["tables"]:
            assert current["name"] in needs
            try:
                job(p, sig, current)
            except RuntimeError as err:
                assert str(err) == "score command failed"
                count_tries += 1
                job(p, sig, current)
            assert oc["completed"](folder, ("table", current["panel"], current["name"]))
            calls_before = len(calls)
            job(p, sig, current)
            assert calls_before == len(calls)
            actual = json.loads((tables / (current["name"] + ".origin")).read_text())["inputs"]
            wanted = set()
            for mode, part, method in needs[current["name"]]:
                if mode == "text":
                    wanted.update(folder/part/(method+s) for s in (".jsonl", ".identity", ".summary.json"))
                else:
                    wanted.add(folder/"hear"/method/part/"completed.json")
            assert actual == {str(path.relative_to(root)): sha(path) for path in wanted}
        evidence = audit(p, sig, tasks)
        assert count_tries == 3 and len(calls) == len(p["tables"]) + 3
        preserved = [x for x in (tables / "unfinished").rglob("*") if x.is_file()]
        assert len(preserved) == 3 and all(z.read_bytes() == b"SIMULATED INTERRUPTION" for z in preserved)
        # Simulated post-completion damage. Presence tests alone still pass, full audit must reject.
        for bad in [folder/"core"/"V51.jsonl", folder/"core"/"NameWrong.identity",
                    folder/"hear"/"legacy"/"cut"/"r07.npz", tables/"core.main.json"]:
            original = bad.read_bytes()
            bad.write_bytes(original.replace(sig.encode(), b"0"*64) if bad.suffix == ".identity" else original + b" ")
            assert all(oc["completed"](folder, j) for j in tasks)
            rejects(audit, p, sig, tasks)
            bad.write_bytes(original)
        # Replace both the upstream payload and the immediately enclosing summary,
        # keeping their mutual checksum valid but leaving the original scores untouched.
        by_name = {u["name"]: u for u in p["tables"]}
        cases = [
            (folder/"core"/"NameWrong.jsonl", folder/"core"/"NameWrong.summary.json", "core.alias"),
            (folder/"hear"/"legacy"/"cut"/"r07.npz", folder/"hear"/"legacy"/"cut"/"completed.json", "cut.audio"),
        ]
        for upstream, summary, table in cases:
            original, state = upstream.read_bytes(), summary.read_bytes()
            v = json.loads(state)
            if upstream.suffix == ".jsonl":
                upstream.write_bytes(original.replace(b'"text": ""', b'"text": "new"'))
                v["outputs"] = sha(upstream)
            else:
                with np.load(upstream, allow_pickle=False) as z:
                    arrays = {k:z[k] for k in z.files}
                arrays["score"][0, 0] += 1
                np.savez(upstream, **arrays)
                v["hashes"][upstream.name] = sha(upstream)
            summary.write_bytes(json.dumps(v).encode())
            assert sha(upstream) != evidence[str(upstream.relative_to(root))]
            rejects(job, p, sig, by_name[table])
            rejects(audit, p, sig, tasks)
            upstream.write_bytes(original)
            summary.write_bytes(state)
        assert audit(p, sig, tasks) == evidence
    print("队列模拟通过。所有评分请求在本机拦截，未运行外部程序。")
    print(f"模拟模型任务 {len(tasks)} 项，模拟表 {len(p['tables'])} 张。主表、词义和自然对话各中断一次，重试留存全部半件，重复调用未重算。")
    print("文本输出、模型标识、声学矩阵、评分输出四类文件单独损坏都被最终核验拒绝。")
    print("重写预测或声学矩阵并同步更改上游摘要，旧计分表复用和终验均拒绝。")


if __name__ == "__main__":
    assert __debug__
    with TemporaryDirectory(prefix="queue_", dir=HERE) as d:
        run(Path(d))

