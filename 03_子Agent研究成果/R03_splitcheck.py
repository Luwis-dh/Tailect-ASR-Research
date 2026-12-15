"""R03. Reproducible validation-only allocation. Python 3.10+, standard library.
Input is a strict metadata projection and four historical validation ID lists.
Never pass an ASR manifest, private metadata table, audio path or prediction file.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tarfile

N = 6234
VAL = "0969e71bf800946bea6154ad16edd5dfc49d3907d5bc2d6864c12ece53771bb1"
TOTALS = {"magic": 5333, "douyin": 57, "scene": 143, "ttrjs": 106,
          "yubao_sentence": 114, "luyin": 55, "audio/110_audio": 426}
MEMBERS = {
    "runs/R02_audit/validation.ids": "1c8fae35a5ae9b47a4c89db6f631c94cfda24595f7cfc893866892eec3775fae",
    "runs/R02_probe/ids.json": "806f619c3fd8262814c5980d37c6426e916101dbf565c33d21715ec6942d0bfb",
    "runs/R02_mid/ids.json": "2f92c7c0dfa65c404f619d6f1e781f9ba67e76aef0918958cc240b8d9ab4bdeb",
    "runs/R02_lastdev/ids.json": "2f92c7c0dfa65c404f619d6f1e781f9ba67e76aef0918958cc240b8d9ab4bdeb",
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ids(values):
    need(isinstance(values, list), "ID list expected")
    result = set()
    for i in values:
        if type(i) is str and re.fullmatch(r"validation-[1-9][0-9]{0,3}", i):
            i = int(i[11:])
        need(type(i) is int and 1 <= i <= N, "bad validation ID")
        result.add(i)
    return result


def previous(path):
    found = []
    with tarfile.open(path, "r:gz") as t:
        for name, expected in MEMBERS.items():
            member = t.getmember(name)
            need(member.isfile() and 0 < member.size < 50000, "invalid ID archive")
            data = t.extractfile(member).read()
            need(sha(data) == expected, "historical ID fingerprint changed")
            found.append(ids(list(map(int, data.split())) if name.endswith(".ids") else json.loads(data)))
    loss, probe, mid, last = found
    need((len(loss), len(probe), len(mid), len(loss & probe)) == (408, 107, 487, 28), "ID counts")
    need(mid == last == loss | probe, "historical panel mismatch")
    need({637, 3131, 3435, 4095, 2071, 4245, 3968, 2965, 4673} <= mid, "fixed cases")
    return mid


def parse(obj):
    need(set(obj) == {"validation_sha256", "mix_d02", "mix_final", "other", "rows"}, "metadata schema")
    need(obj["validation_sha256"] == VAL and len(obj["rows"]) == N, "validation identity")
    exposures = {name: ids(obj[name]) for name in ("mix_d02", "mix_final", "other")}
    need(all(len(obj[name]) == len(exposures[name]) == 36 for name in ("mix_d02", "mix_final")), "missing mix IDs")
    rows = {}
    for r in obj["rows"]:
        need(type(r) is list and len(r) == 7, "metadata row shape")
        i, src, sec, sp, session, text, seen = r
        need(type(i) is int and 1 <= i <= N and i not in rows, "duplicate or out-of-range ID")
        need(src in TOTALS and type(sec) in (int, float) and math.isfinite(sec) and 0 < sec <= 30.001, "source/time")
        need(type(seen) is bool and text is not None, "seen/text tag")
        for tag in (sp, session, text):
            need(tag is None or (type(tag) is str and re.fullmatch("[0-9a-f]{64}", tag)), "opaque metadata tag expected")
        rows[i] = r
    need(Counter(z[1] for z in rows.values()) == TOTALS, "source census")
    need(all(rows[i][1] in ("magic", "luyin", "scene") for i in exposures["mix_d02"] | exposures["mix_final"]), "unexpected mix source")
    return rows, exposures


class Components:
    def __init__(self):
        self.p = list(range(N+1))

    def root(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def join(self, a, b):
        x, y = self.root(a), self.root(b)
        self.p[max(x, y)] = min(x, y)


def components(rows, remaining, text_policy):
    c = Components()
    first = {}
    # Keep bridges through already used rows for known speaker/session links.
    for i in range(1, N+1):
        for col in (3, 4):
            tag = rows[i][col]
            if tag is not None:
                c.join(i, first.setdefault((col, tag), i))
    for i in sorted(remaining):
        if text_policy == "all" or (text_policy == "unknown" and rows[i][3:5] == [None, None]):
            c.join(i, first.setdefault((5, rows[i][5]), i))
    return {i: c.root(i) for i in range(1, N+1)}


def subset(groups, goal, rng):
    # Exact one-dimensional subset sum, using bitsets for reachability.
    pool = list(groups)
    rng.shuffle(pool)
    reachable = 1
    states = []
    for g in pool:
        states.append(reachable)
        reachable |= reachable << len(g)
    size = sum(map(len, pool))
    target = min((j for j in range(size+1) if reachable >> j & 1),
                 key=lambda j: (abs(j-goal), j))
    result = set()
    for g, bits in zip(reversed(pool), reversed(states)):
        if not (bits >> target & 1):
            result.update(g)
            target -= len(g)
    need(target == 0, "partition reconstruction")
    return result


def choose(rows, remaining):
    totals = Counter(rows[i][1] for i in remaining)
    need(len(totals) == len(TOTALS), "missing fresh source")
    best = None
    for policy in ("all", "unknown", "none"):
        comp = components(rows, remaining, policy)
        groups = defaultdict(list)
        for i in sorted(remaining):
            groups[comp[i]].append(i)
        buckets = defaultdict(list)
        for members in groups.values():
            dominant = Counter(rows[i][1] for i in members).most_common(1)[0][0]
            buckets[dominant].append(members)
        for seed in range(32):
            rng = random.Random(12140300 + seed)
            dev = set()
            for src in sorted(totals, key=lambda k: (-totals[k], k)):
                goal = totals[src]/4 - sum(rows[i][1] == src for i in dev)
                dev.update(subset(buckets[src], goal, rng))
            lock = remaining-dev
            sizes = Counter(rows[i][1] for i in dev)
            # Prefer whole speaker/session groups, then source coverage and
            # closeness to 25%, then the fewest fresh rows with cross-arm text.
            absent = sum(sizes[k] in (0, n) for k, n in totals.items())
            error = sum(abs(sizes[k]/n-.25) for k, n in totals.items())
            dev_text = {rows[i][5] for i in dev}
            ties = sum(rows[i][5] in dev_text for i in lock)
            score = (absent, round(error, 10), ties)
            if best is None or score < best[0]:
                best = score, policy, seed, dev, lock
    return best


def plan(rows, exposures, dev1):
    used = dev1.union(*exposures.values())
    all_ids = set(range(1, N+1))
    fresh = all_ids - used
    score, policy, seed, dev, lock = choose(rows, fresh)
    primary = components(rows, fresh, "none")
    def tags(part, col):
        return {rows[i][col] for i in part if rows[i][col] is not None}
    def cross(part, col):
        tagset = tags(part, col)
        return {i for i in lock if rows[i][col] in tagset}
    need(lock | dev == fresh and not lock & dev, "coverage")
    need(not {primary[i] for i in lock} & {primary[i] for i in dev}, "speaker/session split")
    known = {i for i in lock if rows[i][3] or rows[i][4]}
    prior = used | dev
    prior_components = {primary[i] for i in prior}
    old_component = {i for i in lock if primary[i] in prior_components}
    clean = lock - cross(prior, 5) - cross(prior, 4)
    strict = {i for i in clean & known - old_component if not rows[i][6]}
    partitions = {"dev1": dev1, "used": used, "dev2": dev, "lock": lock,
                  "lock_clean": clean, "lock_strict": strict}
    def profile(part):
        return {k: sum(rows[i][1] == k for i in part) for k in TOTALS}
    detail = {}
    for j, label in ((3, "speaker"), (4, "session"), (5, "text")):
        detail[label] = {"lock_rows_shared_with_used": profile(cross(used,j)),
                         "lock_rows_shared_with_dev2": profile(cross(dev,j)),
                         "lock_rows_unknown": profile({i for i in lock if rows[i][j] is None})}
    detail["known_component_overlap_prior"] = profile(old_component)
    detail["training_text_overlap_lock"] = profile({i for i in lock if rows[i][6]})
    summary = {"validation_sha256": VAL, "n": N, "exposure_counts": {k:len(v) for k,v in exposures.items()},
               "mix_same_set": exposures["mix_d02"] == exposures["mix_final"],
               "additional_used_beyond_dev1": len(used-dev1), "sources": TOTALS,
               "allocation": {"policy": policy, "seed": 12140300+seed, "score": list(score)},
               "partitions": {k: {"n":len(p),"sources":profile(p)} for k,p in partitions.items()},
               "cross_checks": detail}
    # Assign opaque component numbers without exporting any input tags.
    def ordinals(values):
        codes = {}
        return {i:codes.setdefault(values[i], len(codes)+1) for i in sorted(values)}
    cluster = ordinals(primary)
    text_group = ordinals({i:r[5] for i,r in rows.items()})
    metadata = [[i, rows[i][1], cluster[i], text_group[i], bool(rows[i][3] or rows[i][4]), rows[i][6]]
                for i in sorted(lock)]
    summary["lock_components"] = {src:len({cluster[i] for i in lock & known if rows[i][1] == src}) for src in TOTALS}
    return partitions, summary, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True, type=Path)
    p.add_argument("--safe", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    dev1 = previous(args.bundle)
    if args.safe is None:
        need(args.output is None, "metadata required to allocate")
        print("Verified prior panel:", len(dev1), "Fresh ceiling before mixes:", N-len(dev1))
        return
    need(args.output is not None and not args.output.exists(), "fresh output directory required")
    data = args.safe.read_bytes()
    rows, exposures = parse(json.loads(data.decode("utf-8-sig")))
    parts, summary, clusters = plan(rows, exposures, dev1)
    files = {name+".ids": "".join(str(i)+"\n" for i in sorted(values)).encode()
             for name,values in parts.items()}
    files["lock_clusters.json"] = json.dumps(clusters, separators=(",", ":")).encode()
    summary.update(safe_sha256=sha(data), script_sha256=sha(Path(__file__).read_bytes()),
                   historical_id_files=MEMBERS, files={name:sha(x) for name,x in files.items()})
    files["summary.json"] = (json.dumps(summary, ensure_ascii=False, indent=2)+"\n").encode()
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    for name, payload in files.items():
        with (args.output/name).open("xb") as stream:
            stream.write(payload)
    print("Validation ID counts", {k:len(v) for k,v in parts.items()})
    print("summary.sha256", sha(files["summary.json"]))


if __name__ == "__main__":
    main()
