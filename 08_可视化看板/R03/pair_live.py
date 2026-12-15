"""Build immutable server3 listening rounds from predictions/paired_live.json.

Run locally with python -B -X utf8 pair_live.py. The input contains paired
predictions for prefiltered non-call development clips. Only load() can supply
card metadata. No audio, feedback or prior model outputs enter the sampling.
"""
import hashlib
import json
import math
import os
import re
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

from pair2 import normal

SEED = "r03-paired-live-v1"
MODELS = {"guard51": "V5.1 保护版", "f1": "F1 · 4000 步"}
ROUNDS = {"z_live5": "交付实听 · 五句分歧", "z_live_all": "交付实听 · 其余分歧"}
FIELDS = ("pcm", "local", "ref", "source", "index", "seconds")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("paired_live.json 含重复字段或重复 PCM")
    return obj


def parse(raw):
    doc = json.loads(raw, object_pairs_hook=unique_object)
    if (not isinstance(doc, dict) or doc.keys() != {"freeze", "models", "items"}
            or not isinstance(doc["items"], dict) or not isinstance(doc["models"], dict)
            or doc["models"].keys() != MODELS.keys()):
        raise ValueError("paired_live.json 结构不符")
    for h in (doc["freeze"], *doc["models"].values(), *doc["items"]):
        if not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h):
            raise ValueError("来源、模型或 PCM 指纹无效")
    for pair in doc["items"].values():
        if (not isinstance(pair, dict) or pair.keys() != MODELS.keys()
                or not all(isinstance(s, str) for s in pair.values())):
            raise ValueError("两版预测必须各有一条字符串")
    return doc


def cues(a, b):
    # Only changed spans count. These hints rank cards, never label feedback.
    changes = "".join(a[i:j] + b[k:l] for op, i, j, k, l in
                      SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
                      if op != "equal")
    found = set()
    if any(c in "不没无未勿莫别甭弗毋冇呒唔朆" for c in changes):
        found.add("否定")
    if any(c.isnumeric() or c in "两俩仨半几" for c in changes):
        found.add("数字")
    if any(c in "侬伊渠佢伢恁咱啥咋嘞噶咾咯呒" for c in changes):
        found.add("土话")
    return found


def select(cards, hints):
    # Aim for six seconds per clip, adapting to time already spent. A new
    # source is worth a 5 s deviation, a cue 3 s and a fresh cue another 2 s.
    remaining = sorted(cards, key=lambda pcm: sha((SEED + pcm).encode()))
    count = min(5, len(remaining))
    chosen, sources, covered = [], set(), set()
    budget = 6 * count
    for left in range(count, 0, -1):
        target = budget / left

        def cost(pcm):
            row = cards[pcm]
            seconds = row["seconds"]
            return (abs(seconds - target) + 2 * max(0, seconds - 9)
                    - 5 * (row["source"] not in sources)
                    - 3 * bool(hints[pcm]) - 2 * bool(hints[pcm] - covered))

        pick = min(remaining, key=cost)
        remaining.remove(pick)
        chosen.append(pick)
        sources.add(cards[pick]["source"])
        covered.update(hints[pick])
        budget -= cards[pick]["seconds"]
    return {"z_live5": chosen, "z_live_all": remaining}


def build(raw, whitelist):
    doc = parse(raw)
    cards, hints = {}, {}
    for row in whitelist.values():
        pcm = row["pcm"]
        if pcm not in doc["items"]:
            continue
        pair = doc["items"][pcm]
        a, b = normal(pair["guard51"]), normal(pair["f1"])
        if a == b:
            continue
        if pcm in cards:
            raise ValueError("白名单中存在重复 PCM")
        if any(len(s) > 125 for s in pair.values()):
            raise ValueError("分歧稿超过 server3 的 125 字上限，未截断")
        if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError("白名单时长无效")
        cards[pcm] = {k: row[k] for k in FIELDS}
        hints[pcm] = cues(a, b)

    fingerprint = sha(raw)
    provenance = dict(seed=SEED, prediction=fingerprint, freeze=doc["freeze"],
                      models=doc["models"], weights=sha(encode(doc["models"])),
                      matched_rows_sha256=sha(encode(cards)))
    result = {}
    ids = set(whitelist)
    for key, pcms in select(cards, hints).items():
        if not pcms:  # server3 requires at least one row per published round.
            continue
        rows = []
        for pcm in pcms:
            digest = sha(encode([SEED, key, fingerprint, pcm]))
            ident = digest[:24]
            if ident in ids:
                raise ValueError("题号冲突")
            ids.add(ident)
            pair = doc["items"][pcm]
            left, right = ("guard51", "f1") if int(digest[-1], 16) % 2 else ("f1", "guard51")
            rows.append(dict(cards[pcm], id=ident, a=pair[left], b=pair[right],
                             model_a=MODELS[left], model_b=MODELS[right]))
        result[key] = dict(key=key, name=ROUNDS[key], rows=rows, **provenance)
    return result


def publish(folder, result):
    # Check both destinations first, including a round that would now be empty.
    pending = {}
    for key in ROUNDS:
        path = folder / (key + ".json")
        data = encode(result[key]) if key in result else None
        if path.exists():
            if path.read_bytes() != data:
                raise FileExistsError(f"{path.name} 已存在且内容不同，拒绝覆盖")
        elif data is not None:
            pending[path] = data
    if not pending:
        return
    folder.mkdir(exist_ok=True)
    for path, data in pending.items():
        # server3 scans *.json live. Publish a complete file, without replacing
        # a concurrent writer's result. A rerun can finish an interrupted pair.
        temp = tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False)
        try:
            with temp:
                temp.write(data)
            try:
                os.link(temp.name, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise
        finally:
            Path(temp.name).unlink()


def main():
    from server3 import HERE, load

    raw = (HERE / "predictions" / "paired_live.json").read_bytes()
    result = build(raw, load())
    publish(HERE / "sets", result)
    for key in ROUNDS:
        rows = result.get(key, {}).get("rows", [])
        print(key, len(rows), "条", round(sum(r["seconds"] for r in rows), 2), "秒",
              len({r["source"] for r in rows}), "类来源")


if __name__ == "__main__":
    main()
