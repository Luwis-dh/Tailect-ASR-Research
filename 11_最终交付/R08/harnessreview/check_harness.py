"""本机 CPU 人造反例。只读取代码和旧草案，绝不运行模型、读取题目或调起评分进程。
执行   python -X utf8 -B harnessreview/check_harness.py
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def read_functions(file, names, **extra):
    """只抽取显式许可的定义，不导入项目或执行模块顶层逻辑。"""
    assert file.endswith(".py") and ".." not in file
    f = BASE / file
    tree = ast.parse(f.read_text(encoding="utf-8-sig"))
    need = set(names.split())
    defs = []
    for v in tree.body:
        name = None
        if isinstance(v, ast.FunctionDef):
            name = v.name
        if isinstance(v, ast.Assign) and len(v.targets) == 1 and isinstance(v.targets[0], ast.Name):
            name = v.targets[0].id
        if name in need:
            defs.append(v)
            need.remove(name)
    assert not need, (file, need)
    ns = dict(np=np, NS=NS, Counter=Counter, defaultdict=defaultdict, math=math,
              hashlib=hashlib, random=random, json=json, Path=Path, **extra)
    exec(compile(ast.Module(defs, type_ignores=[]), file, "exec"), ns)
    return ns


def rejects(fn, *args):
    try:
        fn(*args)
    except (AssertionError, ValueError, KeyError):
        return
    raise AssertionError("invalid synthetic fixture passed")


def check_plan():
    d = json.loads((BASE / "core/draft8.json").read_text(encoding="utf-8-sig"))
    p = read_functions("core/policy8.py", "NAT PRIMARY BASE AUDIO MORE ITEMS arm produce")["produce"](d)
    p = json.loads(json.dumps(p, sort_keys=True))
    tasks, needs = read_functions("core/orchestrate8.py", "families gpu_tasks needs validated")["validated"](p)
    named = {t["name"]: t for t in p["tables"]}
    fams = read_functions("core/heartrial8.py", "entries")["entries"](p)
    assert set(fams) == set(p["family_panels"])
    for name in ("core", "cut", "playback"):
        assert p["renamed"][name] == ["NameWrong", "Name"]
        assert [p["models"][k]["mode"] for k in p["renamed"][name]] == ["aliaswrong", "alias"]
    for name in ("core", "cut"):
        assert named[name + ".main"]["keys"][:4] == ["V51", "R06", "R07", "R08"]
        assert named[name + ".previous"]["keys"][0] == "R07"
        assert named[name + ".pair"]["keys"] == ["R08", "Swap", "Salt", "Script", "Empty"]
        assert named[name + ".audio"]["keys"][:2] == ["r07", p["primary"]]
        assert named[name + ".hear_pair"]["keys"] == [p["primary"], p["primary"]+"_swap", p["primary"]+"_salt", "r07"]
        for mode in ["swap", "salt"]:
            idem = p["primary"] + "_" + mode
            assert p["sound"][idem]["source"] == p["primary"]
            assert p["sound"][idem]["cut"] == p["decision"]["alert"]
            assert idem in named[name + ".audio"]["keys"]
    assert named["versions"]["aliases"] == list("ABCDEF")
    assert named["versions"]["keys"] == ["V51", "R06", "R07", "R08", "Script", "Swap"]
    for n in ("natural", "scarce"):
        t = needs[n + ".natural"]
        assert all(("text", "phone", k) in t for k in ["R06", "V51"])
    assert all("reserve" not in x and "test" not in x for x in p["order"])
    print(f"旧草案连接通过。任务 {len(tasks)} 项，表 {len(named)} 张，依赖闭合，无模型运行。")


def check_events():
    class P:
        @staticmethod
        def check(v, why):
            if not v:
                raise ValueError(why)

    meaning = read_functions("meaning/score.py", "hits STATES", p=P)
    panel = read_functions("panel/score8.py", "REASON TAGS")
    events = [dict(word="甲乙", start=0.05, end=0.5, score=0.6, used=(i == 0), reason=r)
              for i, r in enumerate(("参与选字", "原解码已听到", "近音待听"))]
    adapt = read_functions("core/run8.py", "unwind full_events",
                           torch=NS(is_tensor=lambda _: False))["full_events"]
    rejects(meaning["hits"], dict(hits=events), 1.0)
    valid = adapt({"method": "r07"}, events)
    converted = meaning["hits"](dict(hits=valid), 1.0)
    assert all(set(v) - set(before) == {"state"} and all(v[k] == before[k] for k in before)
               for v, before in zip(valid, events))
    assert [z["state"] for z in converted] == [panel["REASON"][z["reason"]] for z in events]
    assert set(panel["TAGS"]) == meaning["STATES"]
    rejects(adapt, {"method": "r07"}, [dict(events[0], state="待听")])
    assert adapt({"method": "r08"}, valid) == valid
    print("事件状态通过。未适配的 R07 事件会被拒绝，适配后与评分器一致，冲突状态会被拒绝。")


def check_controls(tmp):
    perm = read_functions("core/evidence8.py", "permutation")["permutation"]
    shuffle = read_functions("core/sonar8.py", "shuffled", permutation=perm)["shuffled"]
    terms = sorted(["甲", "甲乙", "丙丁", "戊己", "庚辛", "壬癸"])
    for mode in ["swap", "salt"]:
        ix = perm(terms, mode)
        assert sorted(ix) == list(range(len(terms))) and all(i != j for i, j in enumerate(ix))
        rev = {t: str(i) for i, t in enumerate(terms)}
        wrong_arm = read_functions("spoken/gloss/judge_gloss.py", "wrong_arm",
            h=lambda t: hashlib.sha256(t.encode()).hexdigest(), REV=rev,
            TEACH={v: k for k, v in rev.items()})["wrong_arm"]
        assert all(wrong_arm(rev[terms[j]], mode) == rev[terms[i]] for i, j in enumerate(ix))
        a = np.arange(3 * len(terms), dtype="f").reshape(3, -1)
        arrays = dict(qid=["r", "s", "t"], rid=terms, raw=a, t=a / 10, score=a * 2 - 1)
        src = tmp / "toy.npz"
        dst = tmp / (mode + ".npz")
        np.savez(src, **arrays)
        shuffle(src, dst, mode)
        with np.load(dst, allow_pickle=False) as out:
            assert list(out["rid"]) == terms and list(out["qid"]) == arrays["qid"]
            for name in ["raw", "score", "t"]:
                assert np.array_equal(out[name], arrays[name][:, ix])
    lesson = read_functions("core/lesson8.py", "rename retag")
    nm = lesson["rename"](terms)
    assert nm == lesson["rename"](terms[::-1])
    assert len(set(nm.values())) == len(terms) and not set(terms) & set(nm.values())
    alias = read_functions("core/aliasjudge8.py", "assignment", retag=lesson["retag"])
    out, events = alias["assignment"]("甲乙甲乙丙丁", nm)
    assert out == nm["甲乙"] * 2 + nm["丙丁"] and events == {"甲乙", "丙丁"}
    print("错配与改名通过。两种错配的三张矩阵同步移动，错位词反查正确，长词优先、同句重复只计一次。")


def check_scores():
    a = read_functions("panel/hearmetrics8.py", "perm matrix")
    w = read_functions("panel/widemetrics8.py", "permutation readmatrix")
    m = NS(qid=["a", "b", "c", "d"], words=["甲", "乙", "丙"], n=4, m=3,
           sec=np.ones(4), active=np.ones(4, bool), y=np.eye(4, 3, dtype=bool))
    z = np.array([[0.5, 0.5, -2], [0.2, -3, 1], [1, 3, 0], [2, 4, -4]], dtype="f")
    vals = dict(qid=m.qid[::-1], rid=m.words[::-1], raw=z[::-1, ::-1],
                score=z[::-1, ::-1], t=np.zeros_like(z))
    def blob(**changes):
        b = io.BytesIO()
        np.savez(b, **dict(vals, **changes))
        b.seek(0)
        return b
    r = a["matrix"](blob(), m, 0.5)
    assert np.array_equal(r.raw, z) and r.marks[0, 0] and r.ranks["score"][0, 0] == 2
    meta = dict(qid=m.qid, rid=m.words)
    raw, score, _ = w["readmatrix"](blob(), meta)
    assert np.array_equal(raw, z) and np.array_equal(score, z)
    for changes in (dict(qid=["a"] * 4), dict(raw=np.zeros_like(z)), dict(score=z*np.nan)):
        rejects(a["matrix"], blob(**changes), m, 0.5)
        rejects(w["readmatrix"], blob(**changes), meta)
    silence = z.copy()
    silence[0, :] = -50
    kwargs = dict(raw=silence[::-1, ::-1], score=silence[::-1, ::-1])
    silent = a["matrix"](blob(**kwargs), m, 0.5)
    assert silent.silent[0] and not silent.marks[0].any()
    rejects(w["readmatrix"], blob(**kwargs), meta)
    fn = read_functions("panel/score8.py", "q8 avg counts stats")["stats"]
    frame = [dict(sec=1., raw={"甲"}, allowed={"甲", "甲甲"}, target=set())]
    base = [dict(mentions={"literal": {"乙"}})]
    cur = [dict(mentions={"literal": {"甲", "甲甲", "丙"}})]
    stat = fn(frame, base, cur, [0], {"甲", "甲甲", "乙", "丙"}, "literal")
    assert (stat["fp"], stat["unsupported"], stat["unsupported_added"], stat["unsupported_removed"]) == (2, 1, 1, 1)
    print("评分反例通过。含等阈值、并列从严、错序、重号、非有限值、整行常数、静音及无支持词净值掩盖新增。")


def check_eligibility():
    # 纯内存替身。三种新词中 U 的示范组未知。F 为固定库词。前四条查询来自受控训练未见组。
    class FakePanel:
        def __truediv__(self, key):
            assert key in ("strata8.private.json", "quality8.private.json",
                           "core.evidence.jsonl", "cut.evidence.jsonl")
            return NS(read_text=lambda: '{"core":[]}')

    seeds = {w:dict(group="g"+w, known=w != "U") for w in ("A", "B", "U")}
    gold = [dict(group="g"+c, id=c, novel_voice=i < 4, seen_learn=i == 4, known=i != 5)
            for i,c in enumerate("ABCDEX")]
    frame = [dict(raw={w}, allowed={w}, target=set(), sec=1.) for w in "ABABAU"]
    frame[1]["allowed"].add("A")  # 允许的替代表达不计无支持，但仍是字面阴性。
    held = [(2, "A", "gC"), (3, "B", "gD")]
    seen = [(4, "A", "gE")]
    ctx = dict(different_held=held, changed_seen_voice=seen,
               all_banks_unseen=held, bank_unseen=held, **{"relation/different": held+seen})
    defs = read_functions("panel/score8.py", "q8 avg counts")
    options = dict(ROOT8=FakePanel(), SOLO={"F"}, rows=lambda _: list(seeds.values()),
                   mappings=lambda _: (seeds, gold), corpus=lambda *_: (frame, {}),
                   contexts=lambda *_: ctx, assignments=lambda *_: {
                       "new/all": seeds, "new/restricted": seeds, "new/no_fold_or_alias": seeds},
                   ap8=read_functions("panel/widemetrics8.py","ap8")["ap8"],
                   **{key:defs[key] for key in ("q8","avg","counts")})
    funcs = read_functions("panel/hearmetrics8.py",
        "PARTS RANKS metadata perm matrix cell warn rank_metrics event_metrics conditional alarm rounded evaluate", **options)
    meta = funcs["metadata"]("core")
    assert meta.words == ["A", "B", "F", "U"]
    mask = meta.masks["different_held"]
    assert np.array_equal(mask.astype(int), [[0,1,0,0],[1,0,0,0],[1,1,0,0],[1,1,0,0],[0,0,0,0],[0,0,0,0]])
    x = funcs["cell"](meta, mask)
    assert x.empty.tolist() == [0,1] and x.strict.tolist() == [0]
    a = np.array([[.75,.6,.8,.1],[.7,.6,.4,.3],[.55,.35,.9,.1],
                  [.4,.1,.9,.2],[.6,.2,.1,.8],[.2,.5,.7,.3]], dtype="f")
    blob = io.BytesIO()
    np.savez(blob, qid=meta.qid, rid=meta.words, raw=a, score=a, t=np.zeros_like(a))
    blob.seek(0)
    d = funcs["matrix"](blob, meta, .5)
    v = funcs["evaluate"](meta,d,x)
    assert d.ranks["score"][2,0] == 2  # F 在掩码外，仍参与排名。
    assert (v["pairs"],v["n"],v["positive_terms"],v["rows"]) == (6,2,2,4)
    acc = v["accept"]
    assert (acc["hit"],acc["fp"],acc["unsupported"]) == (1,2,1)
    print("掩码反例通过。异组留出按句词对筛选，字面阴性包含允许别名，子集无词与全库无词有别，全库参与排名。")


if __name__ == "__main__":
    assert __debug__
    with TemporaryDirectory(prefix="sim_", dir=HERE) as d:
        check_plan()
        check_events()
        check_controls(Path(d))
        check_scores()
        check_eligibility()
    print("仅自造数据，不含任何真实预测或成绩。")

