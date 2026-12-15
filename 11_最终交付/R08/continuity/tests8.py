"""Offline tests. Only constructed strings and fabricated recording journals under this directory.
No project predictions, reserved data, real utterances, network, GPU, or access to jobs.
"""
from __future__ import annotations

import ast
import copy
import inspect
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import check8 as c

HERE = Path(__file__).resolve().parent


def record(i, text, end=True):
    return dict(id=i, text=text, complete=end, perf={"duration": 5.0},
                segments=[dict(start=0., end=5., hyp=text)])


def fake(n=6):
    texts = ["今天不送明天送", "开门请把窗户关好睡觉", "花了五元钱", "晚饭后送过去", "知道了", "甲乙丙丁"]
    gold, runs = [], {m: [] for m in c.MODELS}
    for i in range(n):
        idx = "SIMULATEDSECRET" + str(i)
        text = texts[i % len(texts)]
        gold.append({"id": idx, "ref": text, "group": "NOTAREALSPEAKER" + str(i % 9)})
        for m in c.MODELS:
            runs[m].append(record(idx, text))
    def put(k, i, text, done=True):
        runs[k][i] = record(gold[i]["id"], text, done)
    put("V51", 0, "也许还有太阳彩虹")
    put("V51", 2, "花了三元钱")
    put("R06", 5, "千山万水")
    put("R07", 1, "开门睡觉")
    put("R08", 0, "今天送明天不送")
    put("R08", 1, "开门睡觉")
    runs["R08"][1]["segments"] = [dict(start=0., end=2., hyp="开门"),
                                    dict(start=2., end=5., hyp="睡觉")]
    put("R08", 2, "花了八元钱")
    put("R08", 3, "晚饭后送过去" * 3)
    put("R08", 4, "[听不清]", False)
    runs["R08"][0]["hits"] = [dict(state="写入", start=.1, end=.8, word="不")]
    return gold, runs


def view(a, b):
    return c.view(a, record("fabricated", b))


def lanes(x):
    return {s.lane for s in x.primary}


class Algorithm(unittest.TestCase):
    def test_thresholds(self):
        self.assertNotIn("gap", lanes(view("甲乙丙丁戊", "")))
        self.assertNotIn("addition", lanes(view("", "甲乙丙丁戊")))
        self.assertIn("gap", lanes(view("甲乙丙丁戊己", "")))
        self.assertIn("addition", lanes(view("", "甲乙丙丁戊己")))
        self.assertIn("rewrite", lanes(view("甲乙丙丁戊己庚辛", "天地玄黄宇宙洪荒")))
        self.assertNotIn("rewrite", lanes(view("甲乙丙丁戊己庚", "天地玄黄宇宙洪")))
        self.assertIn("gap", lanes(view("乙丙丁戊安己庚辛壬", "安")))
        self.assertNotIn("gap", lanes(view("乙丙丁戊安己庚辛", "安")))
        self.assertNotIn("gap", lanes(view("乙丙丁戊安河川己庚辛壬", "安河川")))
        self.assertIn("burst", lanes(view("甲乙丙丁戊己庚辛壬癸", "天地玄黄宇宙")))
        self.assertTrue(view("甲乙丙丁戊己庚辛壬癸午未", "无").flags["halved"])
        self.assertTrue(view("甲乙丙丁戊己庚辛壬癸午未", "").flags["gap_12"])
        self.assertTrue(view("甲乙丙丁戊己庚辛壬癸午未", "午未").flags["gap_head"])
        self.assertTrue(view("甲乙丙丁戊己庚辛壬癸午未", "甲乙").flags["gap_tail"])
        self.assertTrue(view("甲乙丙丁戊己庚辛壬癸午未", "甲乙午未").flags["gap_inner"])

    def test_echo(self):
        for pattern in ("灯", "太阳", "水龙头", "山脚下的孩子们"):
            self.assertIn("echo", lanes(view(pattern, pattern * 10)))
            self.assertNotIn("echo", lanes(view(pattern * 10, pattern * 10)))
        self.assertNotIn("echo", lanes(view("甲", "甲" * 8)))
        self.assertNotIn("echo", lanes(view("甲乙丙丁戊", "甲乙丙丁戊" * 2)))
        self.assertEqual(sum(s.count for s in view("", "来" * 200).primary if s.lane == "echo"), 200)

    def test_ambiguity(self):
        x = view("从前甲甲甲甲甲甲甲甲后来", "从前甲甲后来")
        gap = next(s for s in x.primary if s.lane == "gap")
        self.assertNotIn(gap, x.backward)
        self.assertEqual([s.count for s in x.backward if s.lane == "gap"], [6])

    def test_same_marker_different_locations(self):
        for a, b, k in (("今天不送明天送", "今天送明天不送", "neg"),
                        ("甲三碗乙碗", "甲碗乙三碗", "digits")):
            x = view(a, b)
            self.assertTrue(x.flags[k + "_same_moved"])
            self.assertFalse(x.flags[k + "_sequence"])
            self.assertIn(k, lanes(x))
        x = view("明天不买苹果", "明天不卖苹果")
        self.assertIn("neg_near", lanes(x))
        self.assertIn("exchange", lanes(x))
        self.assertNotIn("neg", lanes(x))
        self.assertEqual(lanes(view("买五斤", "买五吨")), {"unit", "digits_near"})

    def test_orthography_and_limits(self):
        x = view("价钱二五元", "价钱25元")
        self.assertTrue(x.flags["digits_format_only"] and x.flags["digits_sequence"])
        self.assertFalse(view("买五十个", "买50个").flags["digits_format_only"])
        self.assertFalse(view("买五个", "买六个").flags["digits_format_only"])
        self.assertTrue(view("甲", "甲[不确定]！").flags["warned"])
        self.assertEqual(view("甲", "甲[不确定]！").distance, 0)
        self.assertFalse(view("甲", "甲[不确定]！").flags["neg_sequence"])

    def test_people_and_history(self):
        for a, b, k in (("我给你", "你给我", "person"), ("去年", "昨晚", "calendar"),
                        ("打暑假工", "打水果工", "historical"), ("进来", "出去", "movement"),
                        ("大概五个", "五个", "qualifier")):
            self.assertIn(k, lanes(view(a, b)))

    def test_multiplicity_and_positions(self):
        x = view("甲", "五个甲")
        y = view("甲", "五个五个甲")
        u, v = c.compare(x, y)
        self.assertTrue(all(status == "unchanged" for status in u))
        self.assertEqual([n for s, n in zip(y.primary, v) if s.lane == "digits"],
                         ["unchanged", "modified"])
        # Added prefix shifts the hypothesis position only. The known mistake stays put.
        x = view("天地花五元", "天地花六元")
        y = view("天地花五元", "新天地花六元")
        self.assertEqual(c.compare(x, y)[1], ["unchanged"])

    def test_defined_guards(self):
        g, r = fake()
        s, d = c.review(g, r, "core")
        self.assertEqual(s["models"]["R08"]["flags"]["neg_same_moved"], 1)
        self.assertEqual(s["models"]["R08"]["flags"]["incomplete"], 1)
        self.assertEqual(s["versus"]["R06"]["lanes"]["gap"]["on"], 1)
        self.assertEqual(s["versus"]["R07"]["lanes"]["gap"]["both"], 1)
        self.assertEqual(s["versus"]["V51"]["both_bad_digits_changed"], 1)
        self.assertGreaterEqual(s["versus"]["V51"]["signals"]["markers"]["with_less_error_rows"], 1)
        self.assertEqual(s["paired"]["versus"]["R06"]["gap"][0], round(1 / 6, 7))
        self.assertEqual(s["paired"]["versus"]["R07"]["gap"], [0., 0., 0.])
        self.assertEqual(d["rows"][0]["r08_write_windows"], [[.1, .8]])
        self.assertEqual(d["rows"][0]["r08_writes"], 1)
        self.assertIsNone(d["rows"][1]["r08_writes"])
        self.assertEqual(d["rows"][2]["changes"]["V51"]["sequence_changed"], ["digits"])
        v = next(q for q in d["rows"][1]["models"]["R08"]["events"] if q["kind"] == "gap")
        self.assertEqual(v["clip"], [0., 5.])  # Zero-width gap at the segment boundary.
        self.assertTrue(v["exact_segment"])
        self.assertEqual(v["ref"], [2, 8])
        self.assertEqual(v["hyp"], [2, 2])
        self.assertEqual(c.review(g, r, "core"), (s, d))

    def test_replay_windows(self):
        row = record("notanid", "五甲乙")
        row["segments"] = [dict(start=0., end=1.1, hyp="五"), dict(start=1.1, end=5., hyp="甲乙")]
        z = c.private_events(row, c.view("六甲乙", row))["events"][0]
        self.assertEqual(z["clip"], [0., 1.1])
        row["segments"][0]["hyp"] = "不相符"
        z = c.private_events(row, c.view("六甲乙", row))["events"][0]
        self.assertEqual(z["clip"], [0., 5.])
        self.assertFalse(z["exact_segment"])

    def test_rejections(self):
        g, r = fake()
        for k in ("reserve", "playback", "wideA", "other"):
            with self.assertRaises(ValueError):
                c.review(g, r, k)
        for error in ("part", "order", "missing", "duplicated", "type", "complete", "small"):
            a, b = copy.deepcopy(g), copy.deepcopy(r)
            if error == "part":
                b["alien"] = b["R06"]
            if error == "order":
                b["V51"].reverse()
            if error == "missing":
                b["R08"].pop()
            if error == "duplicated":
                a[-1] = a[0]
            if error == "type":
                b["R07"][0]["text"] = 9
            if error == "complete":
                b["R08"][0]["complete"] = 1
            if error == "small":
                a = a[:4]
                b = {k: v[:4] for k, v in b.items()}
            with self.assertRaises(ValueError):
                c.review(a, b, "phone")
        for raw in (b'{"x":2,"x":3}', b'{"y":NaN}', b'{"x":Infinity}'):
            with self.assertRaises(ValueError):
                c.decode(raw)
        with self.assertRaises(ValueError):
            c.jsonlines(b'{"x":2}')

    def test_aggregate_only(self):
        gold, runs = fake()
        a, d = c.review(gold, runs, "phone")
        self.assertIsNone(d)
        self.assertNotIn("paired", a)
        self.assertFalse(a["private"])
        def verify_payload(x):
            if type(x) is dict:
                for k, v in x.items():
                    self.assertRegex(k, "^[a-zA-Z0-9_]+$")
                    self.assertNotIn(k, ("id", "ids", "ref", "audio", "text", "hyp", "path", "timestamp",
                                          "duration", "clip", "group", "groups", "segment", "segments"))
                    verify_payload(v)
            elif type(x) is str:
                self.assertIn(x, ("phone", "continuity8"))
            else:
                self.assertIn(type(x), (int, bool))
        verify_payload(a)
        with TemporaryDirectory(dir=HERE) as temp:
            out = Path(temp) / "m.json"
            c.save(out, a, d)
            c.save(out, a, d)
            self.assertEqual([f.name for f in out.parent.iterdir()], ["m.json"])
            raw = out.read_text(encoding="ascii")
            self.assertNotIn("SIMULATEDSECRET", raw)
            self.assertNotIn("NOTAREALSPEAKER", raw)
            with self.assertRaises(ValueError):
                c.save(out, a, {})
            with self.assertRaises(ValueError):
                c.save(out, dict(a, n=9999), None)
            self.assertEqual(c.decode(out.read_bytes()), a)

    def test_primary_equivalence(self):
        # Inspect only two signed historical scoring source files, never import their data loaders.
        panel = HERE.parent.parent / "R06" / "panel"
        legacy = {}
        for name, expected in (("general.py", "965525ce122a366fbbeae5d1d9da803cbf1dd557bbdd0a0a8cebc543e4fc1a4a"),
                               ("score.py", "a071cb67146384c7124804ee35b2c987c04ae6384d965d0ca33a36eca2c5f368")):
            raw = c.read(panel / name, expected)
            for node in ast.parse(raw).body:
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("DIG", "NEG"):
                    legacy[node.targets[0].id] = ast.literal_eval(node.value)
                if isinstance(node, ast.FunctionDef) and node.name in ("norm", "subset"):
                    legacy[node.name] = node
        self.assertEqual((c.DIG, c.NEG), (legacy["DIG"], legacy["NEG"]))
        # Check normalized semantics without importing or executing signed historical scripts.
        class MapVars(ast.NodeTransformer):
            def visit_Name(self, node):
                node.id = {"text": "t", "alphabet": "chars"}.get(node.id, node.id)
                return node
        for name, fn in (("norm", c.norm), ("subset", c.seq)):
            actual = MapVars().visit(ast.parse(inspect.getsource(fn)).body[0].body[0].value)
            self.assertEqual(ast.dump(legacy[name].body[0].value), ast.dump(actual))
        import re
        for t in ["[不确定]我买5个！", "甲乙<保留?>13元", "Ａa3.5台", "0〇五二没", "１億十万"]:
            expected = "".join(x.lower() for x in re.sub(r"\[[^\]]*\]|<[^>]*>", "", t) if x.isalnum())
            self.assertEqual(c.norm(t), expected)

    def test_randomized(self):
        rng = random.Random(830018)
        alphabet = "五六日甲三九你买下来了不否没借十年人"
        for size in range(60):
            def make():
                return "".join(rng.choices(alphabet, k=rng.randrange(2 * size + 1)))
            src = make()
            g = [dict(id=i, ref=src) for i in range(5)]
            r = {k: [record(i, make(), rng.random() > .08) for i in range(5)] for k in c.MODELS}
            result, private = c.review(g, r, "phone")
            self.assertIsNone(private)
            for k in c.MODELS:
                self.assertEqual(result["models"][k]["errors"], sum(c.L.distance(src, row["text"]) for row in r[k]))
            x = view(src, make())
            for s in x.primary + x.backward:
                self.assertTrue(0 <= s.a <= s.b <= len(src))
                self.assertTrue(0 <= s.c <= s.d <= len(x.text))
                self.assertGreater(s.count, 0)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")


def lines(rows):
    return b"".join(dump(z) + b"\n" for z in rows)


class SyntheticCLI(unittest.TestCase):
    def test_authorized_interface(self):
        # Entire project path below is created from scratch under continuity/.
        # Four public source files are copied byte-for-byte. The lock, all data,
        # the bank, and software versions are test fixtures. No real journal is loaded.
        with TemporaryDirectory(dir=HERE) as temp:
            wd = Path(temp) / "mock"
            root = wd / "R08"
            for d in ("core", "continuity", "fixed", "banks", "panel", "formal/Test/tables"):
                (root / d).mkdir(parents=True)
            for name in ("intake8", "run8", "scorejob8", "freeze8"):
                shutil.copyfile(HERE.parent / "core" / (name + ".py"), root / "core" / (name + ".py"))
            source = root / "continuity/check8.py"
            shutil.copyfile(HERE / source.name, source)
            seed = {k: {"method": k.lower()} for k in c.MODELS}
            plan = dict(label="Test", criteria=[0] * 5, selection=[0, 1], inputs=["continuity/check8.py"],
                        models=seed, panels={p: list(c.MODELS) for p in c.PARTS}, sound_panels=[],
                        sound={"example": {"cut": .5}}, primary="example")
            files = {}
            for name in ("core", "cut"):
                (root / "banks" / (name + ".json")).write_bytes(b"{}")
            members = []
            for p in c.PARTS:
                g, _ = fake()
                dest = root / "formal/Test" / p
                dest.mkdir()
                for kind, content in (("gold", lines(g)), ("inputs", lines([dict(id=z["id"], audio="FABRICATED") for z in g]))):
                    path = root / "panel" / (p + "." + kind + ".jsonl")
                    path.write_bytes(content)
                    members.append(c.sha(content) + "  " + path.relative_to(wd).as_posix())
            seal_body = ("\n".join(members) + "\n").encode("ascii")
            seal = c.sha(seal_body)
            (root / "panel/seal8.sha256").write_bytes(seal_body)
            for f in (source, root / "panel/seal8.sha256", *(root / "core").glob("*.py")):
                files[f.relative_to(wd.parent).as_posix()] = dict(n=f.stat().st_size, v=f.stat().st_mtime_ns, sha256=c.sha(f.read_bytes()))
            package = dict(plan=plan, prior={"panel/seal8.sha256": seal}, versions={}, files=files)
            sig = c.sha(dump(package))
            (root / "fixed/Test.json").write_bytes(dump(package))
            (root / "fixed/Test.sha256").write_text(sig + "  R08/fixed/Test.json\n", encoding="ascii")
            g, runs = fake()
            for p in c.PARTS:
                query = c.sha((root / "panel" / (p + ".inputs.jsonl")).read_bytes())
                for k in c.MODELS:
                    rows = [dict(q) for q in runs[k]]
                    if p == "phone":
                        for z in rows:
                            z.pop("segments")
                    i = dict(run=sig, model=k, panel=p, spec=seed[k], query=query, bank=c.sha(b"{}"), limit=0)
                    target = root / "formal/Test" / p / (k + ".jsonl")
                    target.write_bytes(lines(rows))
                    target.with_suffix(".identity").write_bytes(dump(i))
                    summary = dict(method=k, panel=p, n=len(rows), outputs=c.sha(target.read_bytes()),
                                   signature=c.sha((p + "|").encode("ascii") + dump(i)))
                    target.with_suffix(".summary.json").write_bytes(dump(summary))
            # Only this test runner can substitute the fake seal and six-row denominator.
            runner = wd / "mock.py"
            runner.write_text(
                "import sys,types,pathlib\n"
                "sys.path[:0]=['R08/continuity','R08/core']\n"
                "for name in ['torch','fcntl']:sys.modules[name]=types.ModuleType(name)\n"
                "import check8 as c,freeze8 as f\n"
                "f.A=f.V/'guard51'\n"
                "f.versions=lambda:{}\n"
                "c.SEAL='" + seal + "'\n"
                "f.SEALS={'panel/seal8.sha256':c.SEAL}\n"
                "c.PARTS={p:6 for p in c.PARTS}\n"
                "c.main()\n", encoding="ascii")
            def call(part, expect=True, revision=sig):
                out = root / "formal/Test/tables" / (part + ".json")
                z = subprocess.run([sys.executable, "-B", "-X", "utf8", str(runner), revision, part, "--out", str(out)],
                                   cwd=wd, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                                                   OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"),
                                   capture_output=True, text=True, encoding="utf8")
                self.assertEqual(z.returncode == 0, expect, z.stderr[-1600:] if expect else "unexpected acceptance")
                if not expect:
                    return
                self.assertEqual(z.stdout.strip(), "[CONTINUITY8] OK")
                a, d = c.review(g, runs, part)
                self.assertEqual(c.decode(out.read_bytes()), a)
                extra = out.with_suffix(".private.json")
                if part == "phone":
                    self.assertFalse(extra.exists())
                else:
                    self.assertEqual(c.decode(extra.read_bytes()), d)
            for part in c.PARTS:
                call(part)
            call("core")  # Identical files retained.
            call("core", False, "a" * 64)
            call("reserve", False)
            # Separate tamper checks on fabricated files only.
            for path in [root / "panel" / "general.gold.jsonl", root / "formal/Test/general/R07.jsonl",
                         root / "formal/Test/general/V51.identity", root / "banks/core.json", source]:
                previous = path.read_bytes()
                path.write_bytes(previous + b" ")
                try:
                    if path.suffix == ".identity":
                        path.write_bytes(previous.replace(b'"limit":0', b'"limit":2'))
                    call("general", False)
                finally:
                    path.write_bytes(previous)


if __name__ == "__main__":
    unittest.main(verbosity=2)

