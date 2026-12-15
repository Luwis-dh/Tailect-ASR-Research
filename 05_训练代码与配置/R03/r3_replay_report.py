"""Recount GC01/RG01/PW02 from local numeric receipts only. Run with python -B."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[1] / "06_实验记录" / "R03"


def counts(rows):
    return {k: sum(r["counts"][k] for r in rows) for k in ("errors", "delete", "insert")}


def replay(record, pair):
    systems = record["systems"]
    assert record["done"] == record["total"] == 25
    assert record["repeat_exact"] and record["cold_warm_exact"]
    for name, system in systems.items():
        rows, proc = system["rows"], system["process"]
        assert proc["exit"] == 0 and not proc["forced"]
        assert all(r["complete"] and r["passed"] and r["timeline"] and not r["issues"] for r in rows)
        assert all(all(x["six"][k + "_match"] for k in ("counts", "flags", "status"))
                   for x in rows if x["six"])
        print(name, "requests, segments, wall_s, process_s, ready_s", len(rows),
              sum(x["segments"] for x in rows), round(sum(x["wall_s"] for x in rows), 6),
              proc["wall_s"], proc["ready_s"])
        if name == "guard_cli":
            continue
        first = [r for r in rows if r["rep"] == 1]
        assert len(first) == 6 and len(rows) == 12
        print("unique", sum(x["ref_chars"] for x in first), counts(first), "slow", counts(first[2:5]))
        for i, x in enumerate(first):
            group = [r for r in rows if r["case"] == x["case"]]
            times = [r["wall_s"] for r in group]
            assert len(group) == (3 if 2 <= i <= 4 else 1)
            assert all(r["counts"] == x["counts"] and r["warnings"] == x["warnings"] for r in group)
            print(i + 1, x["duration_s"], times, median(times), counts(group[:1]),
                  {k: v for k, v in x["warnings"].items() if v})
        dialect = first[1]
        assert dialect["six"]["alias"] == pair["id"]
        side = pair["guard51" if name == "guard_session" else "r03"]
        assert side["complete"] and side["segments"] == 1 and not side["unattempted"]
        assert side["counts"] == {k: dialect["counts"].get(k, dialect["warnings"].get(k))
                                  for k in side["counts"]}
    print("PW02", pair["elapsed"], pair["code"], pair["complete"], pair["cues"])


def repeat(model):
    data = model["rows"]
    assert len(data) == 64 and all(x["comparable"] and not x["timeout"] and not x["budget_tie"]
                                   for x in data)
    assert all(x["on"] == x["off"] for x in data if x["phase"] == "none")
    rows = [x for x in data if x["seq"] in ("ABA", "AAAAB")]
    assert len(rows) == 32 and all(x["safe_gap"] for x in rows)
    print("triggers", Counter(x["phase"] for x in rows), Counter(x["verdict"] for x in rows))
    for k in ("exact", "units", "tail_supported"):
        pairs = [(x["off"]["score"][k], x["on"]["score"][k]) for x in rows]
        print(k, "off, on, losses, gains", sum(a for a, _ in pairs), sum(b for _, b in pairs),
              pairs.count((True, False)), pairs.count((False, True)))
    for arm in ("off", "on"):
        side = [x[arm] for x in rows]
        print(arm, "status", Counter(x["status"] for x in side),
              {k: sum(x[k] for x in side) for k in ("incomplete", "retry", "recovered")},
              "ok_and_review_complete", sum(x["status"] == "ok" and not x["incomplete"] for x in side))
    for x in rows:
        if x["phase"] != "none":
            assert x["seq"] == "AAAAB"
            print(x["group"], x["gap_ms"], x["phase"], x["verdict"], "A off/on",
                  x["off"]["score"]["A"], x["on"]["score"]["A"],
                  "A with units off/on", x["off"]["score"]["A_units"], x["on"]["score"]["A_units"])
    print({k: sum(x[k] for x in rows) for k in
           ("new_missing_A", "lost_after_replacement", "restored_count", "new_unit_loss")})
    assert all(x["phase"] == "none" for x in rows if x["restored_count"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    gc, rg, pw = (json.loads((RECORDS / (name + ".json")).read_bytes())
                  for name in ("GC01", "RG01", "PW02"))
    assert sha256((HERE / "r3_guardcheck3.py").read_bytes()).hexdigest() == gc["binding"]["driver"]
    assert sha256((HERE / "r3_repeatgate2.py").read_bytes()).hexdigest() == rg["code_sha256"]
    replay(gc, pw)
    for name, model in rg["models"].items():
        print("RG01", name)
        repeat(model)
