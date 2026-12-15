"""Isolated CLI self-check. Everything except public Python function definitions is fabricated.
Does not inspect any real plan, seal, corpus, output, user note, bank or dictionary data.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / "panel"
FAKE_SIG = "1" * 64
LABEL = "simulation_only"
KEYS = ("V51", "R06", "R07", "R08")
PRIMARY = "artificial"
THRESHOLD = .625
OUT = Path("R08/formal") / LABEL / "tables/wordbook.json"
PARTS = {"core": (707, 182, 84, 44), "cut": (569, 140, 118, 52), "playback": (53, 53, 0, 0)}
CORE = ["拟核" + chr(0x4E00 + i) for i in range(53)]
CUT = ["拟剪" + chr(0x4E00 + i) for i in range(96)]
FACTORY = ["拟旧" + chr(0x4E00 + i) for i in range(64)]
CORE[:2] = ["拟称甲", "拟外乙"]
CUT[:2] = ["张拟丙", "拟缺丁"]
MASK = set(CORE[:2] + CUT[:2])
RAW = "NEVER_EXPORT_ARTIFICIAL_TEXT_OR_ID"


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    b = (data if isinstance(data, str) else dump(data)).encode("utf8")
    path.write_bytes(b)
    return sha(b)


def lines(path, seq):
    return put(path, "".join(dump(z) + "\n" for z in seq))


def functions(file, names):
    tree = ast.parse((PUBLIC / file).read_text(encoding="utf8"))
    take = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names.split()]
    assert {n.name for n in take} == set(names.split())
    return "\n".join(ast.unparse(n) for n in take) + "\n"


def modules(root):
    panel = root / "panel"
    put(root / "lexexport/words8.py", (HERE / "words8.py").read_text(encoding="utf8"))
    # Copy only the scoring functions. Omitted project imports would need unrelated live resources.
    pre = """
import numpy as np, math, re, json, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from types import SimpleNamespace as NS
ROOT8=Path('R08/panel')
SOLO=set(%s)
DIG=NEG=set()
L=NS(distance=lambda a,b:int(a!=b))
ALT8={}
def norm(t):return ''.join(c for c in t if c.isalnum())
def subset(t,x):return ''
def allowed8(t,vocab):return literal8(t,vocab)
def rows(path):return [json.loads(r) for r in path.read_text(encoding='utf8').splitlines()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
""" % repr(FACTORY)
    put(panel / "score8.py", pre + functions("rules8.py", "literal8 assign8")
        + functions("score8.py", "q8 avg counts bankname mappings contexts corpus pred8 stats"))
    put(panel / "hearmetrics8.py", "from score8 import *\nRANKS=('raw','score')\n"
        + functions("widemetrics8.py", "ap8")
        + functions("hearmetrics8.py", "rounded perm matrix cell warn rank_metrics event_metrics conditional alarm evaluate"))
    put(panel / "lex8.py", "from pathlib import Path\nimport hashlib\n" + functions("lex8.py", "key8 lookup"))
    (panel / "lex8.bin").write_bytes(b"".join(hashlib.sha256(("R08 vocab v1 " + w).encode()).digest()[:10]
                                               + b"\x08" for w in CUT if w != CUT[1]))
    put(panel / "plan8.py", "LEXICAL=set(" + repr(" ".join([CORE[0], *CORE[2:34]])) + ".split())\n"
        + "PHRASES=set(" + repr(" ".join(CORE[34:])) + ".split())\n")
    for name in ("strata8", "widemetrics8", "rules8", "group8", "pool8", "aliases8"):
        put(panel / (name + ".py"), "# unused simulation stub\n")


def fixtures(project):
    root = project / "R08"
    modules(root)
    panel = root / "panel"
    formal = root / "formal" / LABEL
    plan = dict(label=LABEL, panels={p: KEYS for p in PARTS}, models={k: {"method": k.lower()} for k in KEYS},
                sound_panels=list(PARTS), sound={PRIMARY: {"family": "legacy", "cut": THRESHOLD}},
                primary=PRIMARY, inputs=["lexexport/words8.py"])
    expected = {}
    for part, (size, event_count, held, unseen) in PARTS.items():
        bank = "core" if part == "playback" else part
        ws = CUT if part == "cut" else CORE
        if part != "playback":
            support = ("daily", "other") if part == "cut" else ("lexical", "phrase")
            seeds = [dict(word=w, id=RAW + "_seed_" + str(j), kind=support[int(j >= 34)], group=bank + str(j),
                          source="magic", seen_learn=False, known=True, signal={"seconds": 1.5})
                     for j, w in enumerate(ws)]
            lines(panel / (part + ".evidence.jsonl"), seeds)
            contacts = {w: dict(exposed_to_previous_panels=False, earlier_r08=False, validation=False) for w in ws}
            put(panel / (part + ".contacts.private.json"), contacts)
            filtered = set(ws[:6] + ws[31:32]) if part == "core" else set(ws[:15] + ws[22:23])
            forms = {w: dict(no_history=True, no_fixed_contact=w in filtered, documented_without_found=False) for w in ws}
            put(panel / (part + ".aliases.private.json"), forms)
            put(root / "banks" / (bank + ".json"), {"simulation": True, "bank": bank})
        ids = [RAW + ("_seed_" if part == "playback" else ("_" + part + "_")) + str(i) for i in range(size)]
        qsha = lines(panel / (part + ".inputs.jsonl"), [dict(id=qid, audio=RAW) for qid in ids])
        bsha = sha((root / "banks" / (bank + ".json")).read_bytes())
        pos = [set() for _ in ids]
        relations = [dict() for _ in ids]
        context = [dict(group=RAW + str(i), known=True, seen_learn=False, novel_voice=True) for i in range(size)]
        held_pairs = set()
        for e in range(event_count):
            # Two words in one sentence as well as repeated mentions of a single word.
            i = 13 if e == 14 and part != "playback" else e
            w = ws[e % len(ws)]
            pos[i].add(w)
            if part == "playback":
                continue
            if e < held:
                relation = "different"
                held_pairs.add((i, w))
                if e >= unseen:
                    context[i]["group"] = ("core" if part == "cut" else "cut") + "0"
            elif part == "core" and e < 143:
                relation = "different"
                context[i].update(seen_learn=True, novel_voice=False)
            elif part == "core" and e < 167:
                relation = "same_id"
                context[i].update(group=bank + str(e % len(ws)), novel_voice=False)
            else:
                relation = "unverified"
                context[i].update(known=False, novel_voice=False)
            relations[i][w] = dict(relation=relation, seed_type=seeds[e % len(ws)]["kind"])
        if part != "playback":
            gold = []
            for i, qid in enumerate(ids):
                factory = [FACTORY[0]] if i % 29 == 0 else []
                body = ("我叫" if i == 0 else "") + "".join(sorted(pos[i])) * 2 + "".join(factory) + RAW
                gold.append(dict(id=qid, ref=body, positive=sorted(pos[i]), factory=factory, target=None,
                                 source="magic", cohort="synthetic", sec=1.5, relations=relations[i], **context[i]))
            gsha = lines(panel / (part + ".gold.jsonl"), gold)
            put(panel / (part + ".json"), {"part": part, "files": {part + ".inputs.jsonl": qsha,
                                                               part + ".gold.jsonl": gsha}})
        # Build a direct set-based oracle independent of the panel scoring code.
        counts = {w: Counter() for w in ws}
        emitted = {}
        for step, key in enumerate((*KEYS, "sound")):
            marks = []
            for i, truth in enumerate(pos):
                emit = {w for j, w in enumerate(sorted(truth)) if (i + step + j) % 4}
                if i % (step + 7) == 0:
                    emit.add(next(w for w in ws if w not in truth))
                if key == "sound" and i == 3:
                    emit.clear()
                for w in truth:
                    counts[w][key + "_hit"] += int(w in emit)
                    if (i, w) in held_pairs:
                        counts[w][key + "_held"] += int(w in emit)
                for w in emit - truth:
                    counts[w][key + "_fp"] += 1
                marks.append(emit)
            emitted[key] = marks
        for i, group in enumerate(pos):
            for w in group:
                counts[w]["n"] += 1
                counts[w]["held"] += int((i, w) in held_pairs)
        expected[part] = counts
        for key in KEYS:
            folder = formal / part
            ident = dict(run=FAKE_SIG, model=key, panel=part, spec=plan["models"][key], query=qsha, bank=bsha, limit=0)
            put(folder / (key + ".identity"), ident)
            records = [dict(id=k, text="，".join(sorted(emitted[key][i]) * 2) + RAW, complete=i != 2)
                       for i, k in enumerate(ids)]
            outsha = lines(folder / (key + ".jsonl"), records)
            put(folder / (key + ".summary.json"), dict(method=key, panel=part, n=size, incomplete=1,
                outputs=outsha, signature=sha((part + "|" + dump(ident)).encode())))
        dst = formal / "hear" / "legacy" / part
        dst.mkdir(parents=True)
        rng = np.random.default_rng(81420)
        names = sorted(FACTORY + ws)
        raw = rng.uniform(.1, .5, size=(size, len(names))).astype("f")
        score = raw.copy()
        t = np.full_like(raw, .3)
        for i, hit in enumerate(emitted["sound"]):
            for w in hit:
                score[i, names.index(w)] = THRESHOLD
        # Silent row must stay in the denominator, with neither a hit nor a false alarm.
        score[3] = raw[3] = -50.
        t[3] = 0.
        name = PRIMARY + ".npz"
        np.savez(dst / name, qid=ids[::-1], rid=names[::-1], raw=raw[::-1, ::-1], score=score[::-1, ::-1], t=t[::-1, ::-1])
        put(dst / "completed.json", dict(signature=FAKE_SIG, panel=part, group="legacy", n=size,
                                          hashes={name: sha((dst / name).read_bytes())}))
    files = sorted(panel.iterdir())
    seals = {}
    for name in ("seal8.sha256", "seal_hear8.sha256"):
        raw = "".join(sha(f.read_bytes()) + "  R08/panel/" + f.name + "\n" for f in files)
        seals["panel/" + name] = put(panel / name, raw)
    put(root / "core/freeze8.py", "import json\nSEALS=" + repr(seals) +
        "\ndef verify(sig):\n assert sig==" + repr(FAKE_SIG) + "\n return json.loads(" + repr(dump(plan)) + ")\n")
    return expected


def cli(project, good=True, sig=FAKE_SIG, out=OUT):
    run = subprocess.run([sys.executable, "-B", "-X", "utf8", "R08/lexexport/words8.py", sig, "--out", str(out)],
                         cwd=project, capture_output=True, check=False, timeout=45)
    log = (run.stdout + run.stderr).decode("utf8")
    assert RAW not in log and not any(w in log for w in MASK)
    assert (run.returncode == 0) == good, log
    if good:
        assert "[WORDBOOK8] 202 149 4" in log


def verify(project, expected):
    output = project / OUT
    audit = json.loads(output.with_suffix(".audit.json").read_bytes())
    assert audit["wordbook_sha256"] == sha(output.read_bytes()) and audit["masked_terms"] == 4
    spec = importlib.util.spec_from_file_location("local_ledger8", HERE.parent / "掌握记录/build.py")
    ledger = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ledger)
    records, _ = ledger.read_extra(output)
    assert len(records) == 202
    for part, data in expected.items():
        rows = [r for r in records if r["panel"] == part]
        summary = audit["panels"][part]
        assert len(rows) == len(data) and summary["masked"]["terms"] == 2
        assert all(r["total"] == PARTS[part][0] and r["bank"] == "new" for r in rows)
        for scope in ("all", "visible", "masked"):
            keep = [x for w, x in data.items() if scope == "all" or (w in MASK) == (scope == "masked")]
            assert summary[scope]["n"] == sum(r["n"] for r in keep)
            for k in (*KEYS, "sound"):
                for field in ("hit", "fp"):
                    assert summary[scope][k][field] == sum(x[k + "_" + field] for x in keep)
        for row in rows:
            if row["word"].startswith("词形已隐"):
                continue
            ref = data[row["word"]]
            assert row["n"] == ref["n"]
            for key in (*KEYS, "sound"):
                assert row[key] == {"hit": ref[key + "_hit"], "fp": ref[key + "_fp"]}
                if part != "playback":
                    assert row["strata"]["different_held"]["n"] == ref["held"]
                    assert row["strata"]["different_held"][key] == ref[key + "_held"]
    for filename in (output, output.with_suffix(".audit.json")):
        raw = filename.read_text(encoding="utf8")
        assert RAW not in raw and all(w not in raw for w in MASK) and all(w not in raw for w in FACTORY)
        assert not any(key in raw for key in ('"id":', '"audio":', '"qid":', '"rid":', '"text":', '"ref":'))


def test():
    with tempfile.TemporaryDirectory(prefix=".simulation-", dir=HERE) as tmp:
        project = Path(tmp)
        expected = fixtures(project)
        output = project / OUT
        base = output.parent.parent
        cli(project, False, "0" * 64)
        cli(project, False, out=OUT.with_name("unapproved.json"))
        assert not output.exists()
        cli(project)
        verify(project, expected)
        old = output.read_bytes()
        cli(project)
        assert old == output.read_bytes()
        # Here only temporary fabricated files are changed. The real input tree is never traversed.
        cases = [
            (project / "R08/panel/core.gold.jsonl", b"broken seal"),
            (base / "core/V51.jsonl", b"stale input\n"),
            (base / "cut/R07.identity", b"{}"),
            (base / "core/R06.summary.json", b'{"n":1,"n":2}'),
            (base / "playback/R08.summary.json", b"{}"),
            (base / "hear/legacy/cut/completed.json", b"{}"),
            (base / ("hear/legacy/core/" + PRIMARY + ".npz"), b"broken npz"),
            (output, b'{"never_replace":true}'),
        ]
        for path, bad in cases:
            original = path.read_bytes()
            try:
                path.write_bytes(bad)
                cli(project, False)
                assert path.read_bytes() == bad
            finally:
                path.write_bytes(original)
        target = base / ("hear/legacy/cut/" + PRIMARY + ".npz")
        with np.load(target, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        stamp = target.parent / "completed.json"
        done = json.loads(stamp.read_bytes())
        for field, change in [("score", np.nan), ("t", 20.0), ("qid", arrays["qid"][1])]:
            broken = {k: v.copy() for k, v in arrays.items()}
            broken[field].flat[0] = change
            np.savez(target, **broken)
            done["hashes"][target.name] = sha(target.read_bytes())
            put(stamp, done)
            cli(project, False)
        assert output.read_bytes() == old
        print("SIMULATION ONLY — three panels, 202 rows, 149 forms, 4 masked. Counts, import, integrity and failures passed.")


if __name__ == "__main__":
    test()
