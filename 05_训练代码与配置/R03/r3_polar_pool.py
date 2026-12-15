"""PolarPool v1. CPU-only, allowlisted training material. No audio or hypothesis files.
Run 'python -Bu r3_polar_pool.py check' in the pinned research environment.
rebuild() returns private in-memory Row objects and the public summary. Never serialize rows.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

SEED = "R03-polar-20261215-v1"
CAP = 2048
NEED = 16
OUT = Path("runs/R03_PolarPool")
# Canonical spelling for intervention. K00 also accepts the plain positive copula.
PAIRS = (
    ("就是", "不是"), ("有", "没有"), ("能", "不能"), ("会", "不会"),
    ("可以", "不可以"), ("需要", "不需要"), ("知道", "不知道"), ("愿意", "不愿意"),
    ("应该", "不应该"), ("可能", "不可能"), ("同意", "不同意"), ("认识", "不认识"),
    ("清楚", "不清楚"), ("喜欢", "不喜欢"), ("方便", "不方便"), ("记得", "不记得"),
    ("敢", "不敢"), ("肯", "不肯"), ("相信", "不相信"), ("允许", "不允许"),
    ("要", "不要"), ("想", "不想"), ("明白", "不明白"), ("懂", "不懂"),
    ("一样", "不一样"), ("在", "不在"), ("去", "不去"), ("来", "不来"),
    ("做", "不做"), ("说", "不说"), ("看", "不看"), ("听", "不听"),
)
FORMS = {word: (k, side) for k, pair in enumerate(PAIRS)
         for word, side in zip(pair, ("P", "N"))}
FORMS["是"] = (0, "P")
# One longest match per position. A content verb following a modal is not
# a second alternative under test. Use action predicates only without a main site.
ACTION = 26
SITE = re.compile("|".join(sorted(FORMS, key=lambda w: (-len(w), w))))
QUESTION = re.compile(r"[?吗嘛]|难道|岂|怎么|为何|为什么|还是|或者|要么|到底|哪[个里]|什么|是否|有没有|能否|可否|有无")
REPAIR = re.compile(r"不对|说错|口误|改口|更正|应该说|重新说|等一等|我的意思是|准确地说|说反")
OTHER = re.compile(r"[不没勿弗无未莫别甭]|休想|禁止")
ANCHOR = re.compile(r"[\u3400-\u9fff]{2}\Z")
BAD = re.compile(r"\[(?:不确定|听不清)\]|<\|")
# Phrases which are not an occurrence of the apparent short predicate here.
BLOCK = re.compile(r"但是|于是|可是|总是|凡是|只要|主要|重要|必要|要是|社会|会议|机会|大会|都会儿|才能够|现在|实在|正在|所有|有的[人事]|过去|原来|后来|出来|起来|下来|进来|回去|上去|下去|听说|据说|比如说")
SIDES = ("P", "N")
ERR = {"miss": "N", "extra": "P"}


@dataclass(frozen=True, slots=True, repr=False)
class Site:
    kind: int
    side: str
    left: str
    right: str
    form: str
    begin: int
    end: int


@dataclass(frozen=True, slots=True, repr=False)
class Row:
    i: int
    path: Path
    sec: float
    src: str
    kind: int
    side: str
    left: str
    right: str
    form: str
    person: str

    @property
    def domain(self):
        return self.src, self.kind


def require(ok):
    if not ok:
        raise ValueError("polar_binding_or_invariant")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pack(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def rank(i):
    return sha(f"{SEED}|{i}".encode())


def normalize(text):
    return unicodedata.normalize("NFKC", text).strip()


def _screen(text):
    s = normalize(text)
    if BAD.search(s):
        return None, "unsupported"
    if QUESTION.search(s):
        return None, "question_choice"
    if REPAIR.search(s):
        return None, "repair"
    # Mask lexical traps without shifting offsets. A blocked word overlapping
    # an explicit negative target must not eat that negative.
    blocked = {i for b in BLOCK.finditer(s) for i in range(b.start(), b.end())}
    sites = [m for m in SITE.finditer(s)
             if FORMS[m[0]][1] == "N" or not blocked.intersection(range(m.start(), m.end()))]
    main = [m for m in sites if FORMS[m[0]][0] < ACTION]
    sites = main or sites
    if not sites:
        return None, "no_slot"
    if len(sites) != 1:
        return None, "multiple"
    m = sites[0]
    a, b = m.span()
    if OTHER.search(s[:a]) or OTHER.search(s[b:]):
        return None, "other_negation"
    left, right = s[max(0, a-2):a], s[b:b+2]
    if not ANCHOR.fullmatch(left) or not ANCHOR.fullmatch(right):
        return None, "anchor"
    kind, side = FORMS[m[0]]
    return Site(kind, side, left, right, m[0], a, b), "eligible"


def parse(text):
    return _screen(text)[0]


def judge(r, first_text, second_text):
    """Call after checking both upstream statuses, uncertainty and disagreement flags."""
    a, b = parse(first_text), parse(second_text)
    if not a or not b or (a.kind, a.side, a.left, a.right, a.form) != (
            b.kind, b.side, b.left, b.right, b.form):
        return "different"
    if (a.kind, a.left, a.right) != (r.kind, r.left, r.right):
        return "unmatched"
    if a.side == r.side:
        return "ok"
    return "miss" if r.side == "N" else "extra"


def _speaker(raw):
    key = str(raw or "").strip().casefold()
    if "unknown" in key or key in {"", "-", "none", "null", "nan", "未知", "无", "unk"}:
        return ""
    return sha(("subject|" + key).encode())


def _metadata(path, wanted, durations=False):
    """R02_audit JSON is indent=1. Skip nonmembers as bytes, never decode their fields.
    The first pass needs only permitted durations. All other fields are for exposed rows.
    """
    n = 0
    with path.open("rb") as f:
        require(next(f).rstrip() == b"[")
        for head in f:
            if head.rstrip() == b"]":
                break
            require(head.rstrip() == b" [")
            n += 1
            keep = n in wanted
            lines = []
            for j, part in enumerate(f):
                if part.rstrip() in (b" ],", b" ]"):
                    break
                if keep and (not durations or j < 3):
                    lines.append(part)
            else:
                raise ValueError("metadata_end")
            if keep:
                if durations:
                    require(int(lines[0].strip().rstrip(b",")) == n)
                    sec = float(lines[2].strip().rstrip(b","))
                    require(math.isfinite(sec) and 0 < sec <= 30)
                    yield n, sec
                else:
                    item = json.loads(b"[" + b"".join(lines) + b"]")
                    require(len(item) == 10 and item[0] == n and item[9])
                    yield n, item
        else:
            raise ValueError("metadata_incomplete")
        require(n == 129270 and not f.read().strip())


def _exposed(b):
    ids = [int(i) for i in b.la.IDS.read_text(encoding="utf-8-sig").split()]
    allowed = set(ids)
    require(ids == sorted(allowed) and len(ids) == 125609 and min(ids) >= 1 and max(ids) <= 129270)
    durations = dict(_metadata(b.META, allowed, True))
    require(durations.keys() == allowed)
    # R02 adapt.sample_at first epoch, replayed without importing torch or starting a GPU.
    random.Random(1214).shuffle(ids)
    buckets = defaultdict(list)
    for i in ids:
        buckets[int(durations[i] * 1.6)].append(i)
    blocks, tail = [], []
    for group in buckets.values():
        n = len(group)//32*32
        blocks.extend(group[k:k+32] for k in range(0, n, 32))
        tail.extend(group[n:])
    blocks.extend(tail[k:k+32] for k in range(0, len(tail), 32))
    random.Random(1303).shuffle(blocks)
    j2 = set([i for block in blocks for i in block][:115200])
    lineage = json.loads(b.LINE.read_bytes())
    require(len(lineage) == 15360 and all(len(z) in (1, 3) for z in lineage))
    c1 = {i for z in lineage for i in z[:2]}
    seen = j2 | c1
    require(len(j2) == 115200 and len(c1) == 17761 and len(seen) == 116656 and seen < allowed)
    return seen, {i for i in seen if 3 <= durations[i] <= 12}


def _collect(b, seen, eligible_duration):
    meta = dict(_metadata(b.META, eligible_duration))
    require(meta.keys() == eligible_duration)
    funnel = Counter(allow=125609, exposed=len(seen), duration=len(meta))
    raw = []
    count = 0
    with b.la.TRAIN.open("rb") as f:
        for i, line in enumerate(f, 1):
            if i not in eligible_duration:
                continue
            count += 1
            z = meta[i]
            value = json.loads(line)
            path = Path(value["audio"])
            require(path.is_relative_to(b.la.DATA) and ".." not in path.parts)
            require(b.la.source(path) == z[1] and value["text"].startswith(b.la.TAG))
            text = value["text"][len(b.la.TAG):].strip()
            require(re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text.lower())) == z[4])
            site, status = _screen(text)
            funnel[status] += 1
            if site:
                raw.append((Row(i, path, z[2], z[1], site.kind, site.side,
                                site.left, site.right, site.form, _speaker(z[5])), z[3], z[4]))
    require(i == 129270 and count == len(meta))
    pcm, scripts, unique = set(), set(), []
    for row, waveform, script in sorted(raw, key=lambda z: rank(z[0].i)):
        if waveform in pcm:
            funnel["duplicate_pcm"] += 1
        elif script in scripts:
            funnel["duplicate_script"] += 1
        else:
            pcm.add(waveform)
            scripts.add(script)
            unique.append(row)
    funnel["unique"] = len(unique)
    return unique, dict(funnel)


def _sample(unique):
    groups, order, stats = defaultdict(deque), [], {}
    for row in sorted(unique, key=lambda r: rank(r.i)):
        groups[(row.side, row.domain)].append(row)
    for side in SIDES:
        active = [g for g in sorted(groups) if g[0] == side]
        selected = 0
        while active and selected < CAP:
            for g in active:
                if selected == CAP:
                    break
                order.append(groups[g].popleft())
                selected += 1
            active = [g for g in active if groups[g]]
        stats[side] = selected
    # Interleave both sides by a deterministic order; labels never enter decoding.
    order.sort(key=lambda r: rank(-r.i))
    require(len(set(r.i for r in order)) == len(order))
    return order, stats

def _compatible(case, control):
    return (case.domain == control.domain and case.side != control.side
            and abs(control.sec - case.sec) <= case.sec * 0.2 + 1e-9
            and bool(case.person and control.person and case.person != control.person))


def _pair(rows, labels, start):
    """Labels=None constructs only a feasibility witness, before any model output."""
    controls = defaultdict(list)
    cases = {q: [] for q in ERR}
    for r in sorted(rows, key=lambda r: rank(r.i)):
        if not r.person:
            continue
        if labels is None or labels.get(r.i) == "ok":
            controls[r.domain, r.side].append(r)
        for name, side in ERR.items():
            if r.side == side and (labels is None or labels.get(r.i) == name):
                cases[name].append(r)
    cases = {k: deque(v) for k, v in cases.items()}
    taken = set()
    out = {k: [] for k in ERR}
    other = "extra" if start == "miss" else "miss"
    for _ in range(NEED):
        for name in (start, other):
            while cases[name]:
                a = cases[name].popleft()
                if a.person in taken:
                    continue
                group = controls[a.domain, "P" if a.side == "N" else "N"]
                b = min((r for r in group if r.person not in taken and _compatible(a, r)),
                        key=lambda r: (abs(a.sec-r.sec), rank(r.i)), default=None)
                if b is not None:
                    taken.update([a.person, b.person])
                    out[name].append((a.i, b.i))
                    break
    return out


def match(rows, labels):
    """Keys are training IDs. Unknown/ineligible labels are ignored. Returns ID pairs."""
    require(labels is not None)
    return _pair(rows, labels, "miss")


def _bounds(rows):
    """Upper bounds, not estimated errors. Relax one speaker across the two roles.
    A joint constructive witness below checks actual non-reuse for the two directions.
    """
    domains = defaultdict(lambda: {"P": [], "N": []})
    for row in rows:
        domains[row.domain][row.side].append(row)
    tables = {}
    total = {}
    for name, side in ERR.items():
        total_cases, total_controls = set(), set()
        max_pairs = 0
        for (source, kind), by in sorted(domains.items()):
            key = f"{source}|K{kind:02d}"
            counts = tables.setdefault(key, {k: len(v) for k, v in by.items()})
            potential, candidates = set(), set()
            known_a, known_b = set(), set()
            for a in by[side]:
                for b in by["P" if side == "N" else "N"]:
                    if abs(a.sec-b.sec) > a.sec * 0.2 + 1e-9:
                        continue
                    potential.add(a.i)
                    candidates.add(b.i)
                    if _compatible(a, b):
                        known_a.add(a.person)
                        known_b.add(b.person)
            upper = min(len(known_a), len(known_b), len(known_a | known_b)//2)
            counts[name] = dict(possible_rows=len(potential), possible_controls=len(candidates),
                                all_row_upper=min(len(potential), len(candidates)),
                                known_case_subjects=len(known_a), known_control_subjects=len(known_b),
                                known_pair_upper=upper)
            total_cases.update(known_a)
            total_controls.update(known_b)
            max_pairs += upper
        total[name] = min(max_pairs, len(total_cases), len(total_controls),
                          len(total_cases | total_controls)//2)
    return tables, total


def _summary(unique, rows, stats, funnel):
    by_domain, upper = _bounds(rows)
    unique_n = Counter((r.domain, r.side) for r in unique)
    for ((source, kind), side), n in sorted(unique_n.items()):
        tab = by_domain.setdefault(f"{source}|K{kind:02d}", {})
        tab["before_cap_" + side] = n
    people = {r.person for r in rows if r.person}
    witness = _pair(rows, None, "miss")
    counts = {k: len(v) for k, v in witness.items()}
    require(all(counts[k] <= upper[k] for k in ERR))
    bounds_ok = min(upper.values()) >= NEED and len(people) >= 4*NEED
    ok = min(counts.values()) >= NEED
    require(not ok or bounds_ok)
    reasons = "witness" if ok else ("impossible" if not bounds_ok else "unresolved")
    plan = [[r.i, r.src, r.sec, r.kind, r.side, r.left, r.right, r.form, r.person] for r in rows]
    return dict(protocol="R03_PolarPool_v1", seed=SEED, cap_per_side=CAP,
                required_per_direction=NEED, funnel=funnel, selected=stats, n=len(rows),
                known_subjects=len(people), unknown_subject_rows=sum(not r.person for r in rows),
                known_pair_upper=upper, joint_pair_upper=min(sum(upper.values()), len(people)//2),
                by_domain=by_domain, witness_count=counts, decision=reasons, allow_gpu=ok,
                plan_sha256=sha(pack(plan)), pairs_sha256=sha(pack(PAIRS)),
                scope="train_exposed_only_reference_support_not_errors")


def rebuild():
    """Reconstruct the exact plan, without writing anything or reading an audio file."""
    if not __debug__:
        raise RuntimeError("optimized_python")
    import r3_bw as b
    b.check()
    root = b.ROOT
    require(OUT.resolve() == root/OUT and OUT.parent.resolve(strict=True) == root/"runs")
    tech = {}
    for p, expected in (
        (Path("r3_bw.py"), "ef132158eb86765b8994d155c1e4adbad908fb0b9e4e3ab82a59065c74c3637a"),
        (Path("r3_domain.py"), "36d6b07307b9668a386620baf672bb2635f77179993e6d38056399b254972368"),
        (Path("r3_lengthaudit.py"), "bf2500cfefe329138481f4c33ae992eba4fb163a89be95cc82bc52866c4b4064"),
        (Path("adapt.py"), "582eb99ce38ac53941bc7b3ed71a0274381f94f18f32bb3408498dc83af59e9a"),
        (Path(__file__), None),
    ):
        require(p.resolve(strict=True) == root/p.name)
        b.d.verified(p, expected)
        tech[p.name] = b.la.sha(p)
    require(Path(b.__file__).resolve() == root/"r3_bw.py")
    seen, eligible = _exposed(b)
    unique, funnel = _collect(b, seen, eligible)
    rows, stats = _sample(unique)
    summary = _summary(unique, rows, stats, funnel)
    summary.update(tech=tech, seen_sha256=sha(pack(sorted(seen))),
                   inputs={k.name: v for k, v in b.CONSTS.items()})
    return rows, summary


def _publish(summary):
    OUT.mkdir(mode=0o700, exist_ok=True)
    require(not OUT.is_symlink() and OUT.resolve() == OUT.absolute())
    target = OUT/"summary.json"
    raw = pack(summary)
    require(not target.is_symlink())
    if not target.exists():
        tmp = OUT/f".summary.{os.getpid()}.part"
        with tmp.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, target)
        finally:
            tmp.unlink()
    require(not target.is_symlink() and target.is_file() and target.read_bytes() == raw)
    print("[PolarPool]", summary["decision"], summary["selected"], summary["known_pair_upper"],
          summary["witness_count"], sha(raw), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["check"]:
        raise SystemExit("usage: python -Bu r3_polar_pool.py check")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.umask(0o077)
    sys.dont_write_bytecode = True
    try:
        _publish(rebuild()[1])
    except Exception as exc:
        # Never include exception arguments, row paths, source text or metadata in logs.
        raise SystemExit("[PolarPool] stopped: " + type(exc).__name__) from None
