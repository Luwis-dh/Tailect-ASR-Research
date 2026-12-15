"""Internal reproducibility run. Uses R06/learn.jsonl and exported release only."""
from pathlib import Path
import json
import time
import argparse
import os
import random
import re
import sys
import torch
from register6 import register, crop, tempo, release_engine
from cold6 import install, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGETS = (82597, 93063, 98279)


def norm(s):
    return "".join(c.lower() for c in re.sub(r"\[[^\]]*\]", "", s) if c.isalnum())


def run(e, items, patch=None):
    results = []
    begin = time.perf_counter()
    for i in range(0, len(items), 16):
        group = items[i:i+16]
        ys = e.recognize([x[-1] for x in group])
        activated = [None] * len(ys)
        if patch is not None:
            n = sum(y["status"] != "silent" for y in ys)
            if n:
                ids, b = patch.last
                a = b.new_zeros((n, b.size(1)))
                a.scatter_reduce_(0, ids[:, None].expand_as(b), b, "amax")
                scores = iter(a.cpu().tolist())
                activated = [next(scores) if y["status"] != "silent" else None for y in ys]
        for (sid, variant, word, _), y, row in zip(group, ys, activated, strict=True):
            hyp = y["hyp"]
            results.append(dict(id=sid, variant=variant, expected=word, hyp=hyp, status=y["status"],
                                exact=norm(hyp) == norm(word),
                                gate=None if row is None else [round(float(v), 4) for v in row]))
    return results, round(time.perf_counter() - begin, 3)


def assess(e, paths, positive, controls, words, label, out):
    pre, t1 = run(e, positive + controls)
    print("[BEFORE]", label, t1, flush=True)
    ext = install(e, *paths)
    try:
        post, t2 = run(e, positive + controls, ext)
        print("[AFTER]", label, t2, ext.calls, flush=True)
    finally:
        ext.remove()
    back, _ = run(e, (positive + controls)[:16])
    if back != pre[:16]:
        raise AssertionError("Rollback mismatch")
    rows = []
    for x, y in zip(pre[:len(positive)], post[:len(positive)], strict=True):
        rows.append(dict(id=x["id"], variant=x["variant"], expected=x["expected"],
                         before=x["hyp"], after=y["hyp"], gate=y["gate"],
                         correct_before=x["exact"], correct_after=y["exact"]))
    result = dict(label=label, before_seconds=t1, after_seconds=t2, positive=rows, rollback_checked=len(back))
    for k in ("file", "source", "speed", "pad", "second"):
        a = [r for r in rows if r["variant"].startswith(k)]
        if a:
            result[k] = [sum(r["correct_before"] for r in a), sum(r["correct_after"] for r in a), len(a)]
            print("[PROBE]", k, result[k], flush=True)
    neg = list(zip(pre[len(positive):], post[len(positive):], strict=True))
    if neg:
        changed = [(x, y) for x, y in neg if x["hyp"] != y["hyp"] or x["status"] != y["status"]]
        stats = dict(n=len(neg), changed=len(changed),
                     exact_before=sum(x["exact"] for x, y in neg), exact_after=sum(y["exact"] for x, y in neg),
                     worsened=sum(x["exact"] and not y["exact"] for x, y in neg),
                     improved=sum(y["exact"] and not x["exact"] for x, y in neg),
                     gate_nonzero=sum(bool(y["gate"] and max(y["gate"]) > 0) for x, y in neg),
                     new_false_terms=sum(any(w in norm(y["hyp"]) and w not in norm(x["hyp"]) and
                                             w not in norm(y["expected"]) for w in words) for x, y in neg),
                     changed_ids=[x["id"] for x, y in changed])
        result["existing_words"] = stats
        print("[CONTROL]", stats, flush=True)
    with (out / (label + ".json")).open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def main(out):
    if out.resolve().parent != HERE:
        raise ValueError("Use a new directory directly under enroll/")
    out.mkdir(mode=0o700)
    torch.cuda.set_per_process_memory_fraction(.4)
    torch.set_num_threads(2)
    torch.manual_seed(606060)
    start = time.time()
    e = release_engine(ROOT / "release")
    from engine import read_audio
    from lexical import WordDialect
    assert e.branch.__class__.__name__ == "Ordered" and e.branch.level == .79
    print("[LOADED]", time.time() - start, digest(e.branch.net), flush=True)
    with (ROOT / "learn.jsonl").open() as fh:
        g = [z for z in map(json.loads, fh) if z["kind"] == "word"]
    byid = {z["id"]: z for z in g}
    old = torch.load(ROOT / "lex400.pt", map_location="cpu", weights_only=True)
    assert set(byid) - set(old["ids"]) == set(TARGETS)
    assert all(torch.equal(v.cpu(), old["net"][k].to(v.dtype)) for k, v in e.branch.net.state_dict().items())
    positive, controls, paths, words, data = [], [], [], [], {}
    for i in TARGETS:
        item = byid[i]
        wave = read_audio(item["audio"])
        word = item["text"]
        words.append(word)
        outpath = out / f"extra{i}.pt"
        stats = register(e, wave, word, outpath, first=True)
        stats["competitors"] = [old["ids"][k] for k in stats["competitors"]]
        print("[TRAIN]", i, stats, flush=True)
        paths.append(outpath)
        data[i] = stats
        support, span = crop(wave, True)
        positive.append((i, "file", word, wave))
        positive.append((i, "source", word, support))
        for speed in (80, 90, 110, 120):
            positive.append((i, "speed" + str(speed), word, tempo(support, speed)))
        # Raw full files may contain a second reading. Never use this as supervision.
        remainder = wave[span[1] + 3840:]
        if len(remainder) >= 3200:
            try:
                second, _ = crop(remainder, True)
                positive.append((i, "second", word, second))
            except ValueError:
                pass
    with (out / "training.json").open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    for i in old["ids"]:
        v = byid[i]
        controls.append((i, "control", v["text"], read_audio(v["audio"])))
    controls.sort(key=lambda z: len(z[-1]))
    assess(e, paths, positive, controls, words, "ordered", out)
    # The same three new files must be usable with the lexical branch without an order check.
    e.branch.remove()
    e.branch = WordDialect(e, ROOT / "release" / "dialect.pt").install()
    assess(e, paths, positive, [], words, "lexical", out)
    print("[DONE]", round(time.time() - start, 2), torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    os.umask(0o077)
    main(p.parse_args().output)
