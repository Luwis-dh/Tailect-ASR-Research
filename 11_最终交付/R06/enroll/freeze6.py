"""Freeze the new control carriers before any neighbor training."""
import hashlib
import sys
import torch
import json
import math
from probe6 import ROOT, HERE, TARGETS, PAIRS, active, rms, crop, norm

PLAN = HERE / "guard" / "fixed.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    with (ROOT / "learn.jsonl").open() as f:
        return {x["id"]: x for x in map(json.loads, f) if x["kind"] == "word"}


def main():
    PLAN.parent.mkdir(mode=0o700)
    sys.path.insert(0, str(ROOT / "release"))
    from engine import read_audio
    prev = json.loads((HERE / "trial1" / "probe.json").read_text())
    old_anchors = {i for v in prev["plan"].values() for i in v["ids"]}
    ids = torch.load(ROOT / "lex400.pt", weights_only=True, map_location="cpu")["ids"]
    g = inventory()
    assert set(g) - set(ids) == set(TARGETS)
    used = {g[i]["sha"] for i in old_anchors | set(TARGETS)}
    words = [g[j]["text"] for j in TARGETS]
    seen = set()
    pool = {}
    for i in ids:
        v = g[i]
        w = norm(v["text"])
        if v["sha"] in used or w in seen or not 2 <= len(w) <= 4:
            continue
        if any(w in z or z in w for z in words):
            continue
        try:
            x = active(read_audio(v["audio"]))
        except ValueError:
            continue
        if .32 <= len(x) / 16000 <= 1.2:
            pool[i] = rms(x)
            seen.add(w)
            used.add(v["sha"])
    targets = {}
    for i in TARGETS:
        x = read_audio(g[i]["audio"])
        _, (a, b) = crop(x, True)
        targets[i] = rms(x[a:b])
    fixed = dict(previous_distinct=len(old_anchors), available=len(pool), pairs=PAIRS,
                 mode="raw carriers selected by absolute active RMS dB in round-robin order",
                 rates=[100, 90], positions=["front", "middle", "back", "gap"],
                 target_order=list(TARGETS), hashes={}, baseline={})
    for stage in ("test", "learn"):
        d = {str(i): [] for i in TARGETS}
        maximum = 0
        for k in range(PAIRS * 2):
            for i in TARGETS:
                diff = lambda j: abs(20 * math.log10(pool[j] / targets[i]))
                j = min(pool, key=lambda j: (diff(j), j))
                maximum = max(maximum, diff(j))
                d[str(i)].append(j)
                fixed["hashes"][str(j)] = g[j]["sha"]
                del pool[j]
        fixed[stage] = d
        fixed[stage + "_max_db"] = round(maximum, 5)
        print(stage, maximum)
    for i in TARGETS:
        fixed["baseline"][str(i)] = sha(HERE / "trial1" / f"extra{i}.pt")
    with PLAN.open("x") as f:
        json.dump(fixed, f, ensure_ascii=False, indent=2)
    print(sha(PLAN))


if __name__ == "__main__":
    main()
