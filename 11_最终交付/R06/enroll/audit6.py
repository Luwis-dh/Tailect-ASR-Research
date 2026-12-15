"""CPU-only whole-string audit of the synthetic challenge. No model tuning."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import re

ROOT = Path(__file__).resolve().parents[1]


def norm(s):
    return "".join(c.lower() for c in re.sub(r"\[[^\]]*\]", "", s) if c.isalnum())


def distance(s, t):
    row = list(range(len(t)+1))
    for i, x in enumerate(s, 1):
        new = [i]
        for j, y in enumerate(t, 1):
            new.append(min(new[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = new
    return row[-1]


def main(path):
    with path.open(encoding="utf8") as f:
        probe = json.load(f)
    with (ROOT / "learn.jsonl").open(encoding="utf8") as f:
        words = {x["id"]: norm(x["text"]) for x in map(json.loads, f) if x["kind"] == "word"}
    groups = defaultdict(Counter)
    for x in probe["samples"]:
        kind = x["kind"]
        if kind not in ("front", "back", "middle", "gap"):
            continue
        sid = x["id"]
        i = 2 * x["pair"]
        a, b = probe["plan"][str(sid)]["ids"][i:i+2]
        neighbors = [words[z] for z in ([b] if kind == "front" else [a] if kind == "back" else [a, b])]
        gold = ("" if kind == "front" else words[a]) + words[sid] + ("" if kind == "back" else words[b])
        before, after = norm(x["before"]), norm(x["after"])
        for z, key in ((before, "kept_pre"), (after, "kept_post")):
            assert sum(w in z for w in neighbors) == x[key]
        d1, d2 = distance(before, gold), distance(after, gold)
        for key in ("all", kind, str(sid), "rate" + str(x["rate"])):
            groups[key].update(n=1, chars=len(gold), old_edits=d1, new_edits=d2,
                               worsened=int(d2 > d1), improved=int(d2 < d1),
                               old_exact=int(before == gold), new_exact=int(after == gold),
                               target_only_before=int(before == words[sid]), target_only_after=int(after == words[sid]),
                               hit_pre=x["hit_pre"], hit_post=x["hit_post"], active=x["active"],
                               damaged=x["damaged"], recovered=x["recovered"],
                               kept_pre=x["kept_pre"], kept_post=x["kept_post"])
    for k, g in groups.items():
        g["cer_pre"] = round(g["old_edits"]/g["chars"], 5)
        g["cer_post"] = round(g["new_edits"]/g["chars"], 5)
        print(k, g["n"], g["cer_pre"], g["cer_post"], g["old_exact"], g["new_exact"])
    assert groups["all"]["n"] == 288
    with path.with_name("whole.json").open("x", encoding="utf8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    main(p.parse_args().probe)
