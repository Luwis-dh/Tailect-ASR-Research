"""Fixed-weight position challenge. All three targets and all carrier words come
from the R06 training inventory. No decoder tuning or new enrollment."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from cold6 import install
from register6 import crop, release_engine, tempo
from demo6 import TARGETS, ROOT, HERE, run, norm

PAIRS = 12


def active(x):
    _, (a, b) = crop(x)
    return x[a:b]


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def edge(x):
    # Preserve active boundaries, attenuate only the outermost 3 ms to avoid a click.
    z = x.copy()
    z[:48] *= np.linspace(0, 1, 48)
    z[-48:] *= np.linspace(1, 0, 48)
    return z


def stimuli(byid, ids, read):
    words = [byid[i]["text"] for i in TARGETS]
    pool = []
    for i in ids:
        v = byid[i]
        w = norm(v["text"])
        if not 2 <= len(w) <= 4 or any(w in z or z in w for z in words):
            continue
        try:
            x = active(read(v["audio"]))
        except ValueError:
            continue
        if .32 <= len(x) / 16000 <= 1.2:
            pool.append((i, w, x))
    out = []
    plan = {}
    for sid in TARGETS:
        row = byid[sid]
        full = read(row["audio"])
        _, (a, b) = crop(full, True)
        first = full[a:b]
        ref = row["text"]
        ratio = lambda x: abs(20 * math.log10(rms(x) / rms(first)))
        pairs = sorted(pool, key=lambda v: ratio(v[-1]))[:2 * PAIRS]
        assert len(pairs) == PAIRS * 2
        plan[sid] = dict(ids=[z[0] for z in pairs],
                         abs_db=[round(ratio(z[-1]), 3) for z in pairs])
        for rate in (100, 90):
            core = first if rate == 100 else tempo(first, rate)
            t = edge(core)
            def add(key, y, carriers=(), pad=2400, j=-1):
                out.append((sid, key, ref, np.pad(y, pad).astype(np.float32), rate, carriers, j))
            add("short", t)
            add("long", t, pad=24000)
            for k in range(PAIRS):
                _, l, u = pairs[k * 2]
                _, r, v = pairs[k * 2 + 1]
                u, v = edge(u), edge(v)
                gap = np.zeros(3840, np.float32)
                cat = np.concatenate
                for key, left, right, adjacent in (
                        ("front", t[:0], v, (r,)),
                        ("middle", u, v, (l, r)),
                        ("back", u, t[:0], (l,)),
                        ("gap", cat([u, gap]), cat([gap, v]), (l, r))):
                    add(key, cat([left, t, right]), adjacent, j=k)
                    add(key + "_sil", cat([np.zeros_like(left), t, np.zeros_like(right)]), j=k)
                if rate == 100:
                    add("other", cat([u, v]), (l, r), j=k)
    out.sort(key=lambda z: len(z[3]))
    return out, plan


def analyze(items, before, after, plan):
    stats = {}
    pairs = []
    for z, a, b in zip(items, before, after, strict=True):
        sid, kind, word, _, rate, neighbors, j = z
        u, v = norm(a["hyp"]), norm(b["hyp"])
        gate = b["gate"] or [0.] * len(TARGETS)
        row = dict(n=1, active=int(gate[TARGETS.index(sid)] > 0),
                   hit_pre=int(word in u), hit_post=int(word in v),
                   gain=int(word in v and word not in u), loss=int(word in u and word not in v),
                   changed=int(a["hyp"] != b["hyp"]), neighbors=len(neighbors),
                   kept_pre=sum(c in u for c in neighbors), kept_post=sum(c in v for c in neighbors),
                   damaged=sum(c in u and c not in v for c in neighbors),
                   recovered=sum(c in v and c not in u for c in neighbors),
                   other_trigger=int(max(gate) > 0 and gate[TARGETS.index(sid)] == 0))
        if kind == "other":
            row["false_new"] = sum(w in v and w not in u for w in
                                   {x[2] for x in items})
        for k in [kind, f"{kind}/{rate}", f"{kind}/{sid}"]:
            stats.setdefault(k, Counter()).update(row)
        pairs.append(dict(id=sid, pair=j, kind=kind, rate=rate, gate=gate,
                          before=a["hyp"], after=b["hyp"], **row))
    return dict(stats=stats, plan=plan, samples=pairs)


def main(directory):
    if directory.resolve().parent != HERE:
        raise ValueError("Expected a sidecar directory in enroll/")
    path = directory / "probe.json"
    if path.exists():
        raise FileExistsError(path)
    torch.cuda.set_per_process_memory_fraction(.4)
    torch.set_num_threads(2)
    tic = time.time()
    model = release_engine(ROOT / "release")
    from engine import read_audio
    with (ROOT / "learn.jsonl").open() as f:
        byid = {r["id"]: r for r in map(json.loads, f) if r["kind"] == "word"}
    ids = torch.load(ROOT / "lex400.pt", weights_only=True, map_location="cpu")["ids"]
    assert set(byid) - set(ids) == set(TARGETS)
    examples, plan = stimuli(byid, ids, read_audio)
    items = [z[:4] for z in examples]
    print("[INPUT]", len(items), round(time.time() - tic, 3))
    before, t1 = run(model, items)
    print("[BEFORE]", t1)
    patch = install(model, *(directory / f"extra{i}.pt" for i in TARGETS))
    try:
        after, t2 = run(model, items, patch)
        print("[AFTER]", t2)
    finally:
        patch.remove()
    result = analyze(examples, before, after, plan)
    result.update(t1=t1, t2=t2, max_mb=torch.cuda.max_memory_allocated() // 2**20)
    for k, v in sorted(result["stats"].items()):
        if "/" not in k:
            print(k, dict(v))
    with path.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("[DONE]", round(time.time() - tic, 3), result["max_mb"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    os.umask(0o077)
    main(p.parse_args().directory)
