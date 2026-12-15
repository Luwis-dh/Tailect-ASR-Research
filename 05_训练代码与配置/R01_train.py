"""R01 single-GPU adaptation of local V5.1. No online dependencies or test reader.

Run from the project's remote root. See --help. The adapter is separate from
the immutable model. For decoding, call load_adapter(asr_wrapper, safetensors).
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import time
import traceback
import uuid
from collections import Counter, defaultdict, deque
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

ROOT = Path("/root/autodl-tmp")
BASE = ROOT / "Tailect_v5.1"
DATA = ROOT / "tiantai_ready_1214"
COUNTS = {"train": 129270, "validation": 6234}
SOURCES = {"magic", "luyin", "scene", "yubao_sentence", "yubao_vocabulary",
           "douyin", "ttrjs", "110_audio", "audio/110_audio"}
TAG = "language Tiantai<asr_text>"
PAUSE = False


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def atomic(path, obj):
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(encode(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_obj(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def source(audio):
    parts = Path(audio).relative_to(DATA / "audio").parts
    require(".." not in parts and len(parts) >= 2, "path")
    keys = set(parts[:-1]) & SOURCES
    require(len(keys) == 1, "source")
    k = keys.pop()
    if k == "110_audio":
        i = parts.index(k)
        if i > 0 and parts[i - 1] == "audio":
            k = "audio/110_audio"
    return k


def read_ids(path):
    if not path:
        return None
    raw = Path(path).read_text(encoding="utf-8-sig").strip()
    values = json.loads(raw) if raw.startswith("[") else list(map(int, raw.split()))
    require(values and all(type(v) is int and v > 0 for v in values), "ids")
    require(len(set(values)) == len(values), "duplicate_ids")
    return set(values)


def norm(s):
    return re.sub(r"[\W_]+", "", s.casefold())


def read_data(args):
    """No repacking. Index the original manifests by their one-based line numbers."""
    requested = set(args.sources.split(","))
    require(requested and requested <= SOURCES, "sources")
    require(args.allow_110 or not any("110" in k for k in requested), "110")
    # No grouped test evidence for these sources. Require a reviewed train allowlist.
    require(args.train_ids or not requested & {"110_audio", "yubao_vocabulary"},
            "review_holdout_first")
    allowed = SOURCES if args.allow_110 else {k for k in SOURCES if "110" not in k}
    val_keys, val_paths, seen = set(), set(), Counter()
    sets, counts, removed, hashes = {}, {}, Counter(), {}
    for split in ("validation", "train"):
        is_train = split == "train"
        path = DATA / (split + ".jsonl")
        ids = read_ids(args.train_ids if is_train else args.val_ids)
        rows, digest = [], hashlib.sha256()
        with path.open("rb") as f:
            for n, raw in enumerate(f, 1):
                digest.update(raw)
                if b"110_audio" in raw and not args.allow_110:
                    removed[split + "_110"] += 1
                    continue
                x = json.loads(raw)
                audio = x["audio"]
                k = source(audio)
                require(k in allowed, "unauthorized")
                require(x.get("split", split) == split, "split")
                if is_train and k not in requested:
                    continue
                text = x["text"]
                require(text.startswith(TAG) and text.count("<asr_text>") == 1, "tag")
                y = text[len(TAG):]
                require(y.strip() and "<|" not in y, "empty_or_control")
                key = norm(y)
                if not is_train:
                    val_keys.add(key)
                    val_paths.add(audio)
                if ids is not None and n not in ids:
                    continue
                if is_train:
                    require(audio not in val_paths, "overlap_audio")
                    if key in val_keys:
                        removed["train_validation_text"] += 1
                        continue
                rows.append((n, k, audio, y))
        require(n == COUNTS[split], "line_count")
        if ids is not None:
            require(max(ids) <= n, "ids_range")
        hashes[split] = digest.hexdigest()
        if is_train and args.text_cap:
            random.Random(args.seed + 9).shuffle(rows)
            kept = []
            for r in rows:
                key = norm(r[3])
                seen[key] += 1
                if seen[key] <= args.text_cap:
                    kept.append(r)
            removed["train_duplicate_text"] = len(rows) - len(kept)
            rows = kept
        if not is_train and args.val_n and args.val_n < len(rows):
            # Fixed per-source coverage is for diagnostics only. No train weighting.
            bins = defaultdict(list)
            for r in rows:
                bins[r[1]].append(r)
            rng = random.Random(args.seed + 1)
            for z in bins.values():
                rng.shuffle(z)
            rows = []
            while len(rows) < args.val_n:
                for k in sorted(bins):
                    if bins[k] and len(rows) < args.val_n:
                        rows.append(bins[k].pop())
        require(rows, "empty_split")
        sets[split] = rows
        counts[split] = dict(Counter(r[1] for r in rows))
        hashes[split + "_selected"] = hashlib.sha256(
            encode([r[0] for r in rows]).encode()).hexdigest()
    return sets, dict(counts=counts, removed=dict(removed), hashes=hashes)


class LowRank(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        require(isinstance(base, nn.Linear), "projection")
        self.base = base
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
        return self.base(x) + update * 2


def attach(wrapper, rank, layers):
    m = wrapper.model
    blocks = m.thinker.model.layers
    require(0 < layers <= len(blocks) and 0 < rank <= 128, "lora_config")
    m.requires_grad_(False).eval()
    for block in blocks[-layers:]:
        attn = block.self_attn
        for name in ("q_proj", "v_proj"):
            setattr(attn, name, LowRank(getattr(attn, name), rank))
    params = {n: p for n, p in m.named_parameters() if p.requires_grad}
    require(len(params) == layers * 4, "trainable_params")
    return params


@torch.no_grad()
def apply(params, weights):
    require(params.keys() == weights.keys(), "adapter_keys")
    for k, p in params.items():
        require(weights[k].shape == p.shape and torch.isfinite(weights[k]).all(), "adapter_value")
        p.copy_(weights[k])


def load_adapter(asr_wrapper, path, *, base_sha256=None):
    """Apply an unmerged adapter exactly once to a fresh Qwen3ASRModel wrapper."""
    with safe_open(str(path), framework="pt", device="cpu") as src:
        meta = src.metadata()
    require(meta["format"] == "R01-qv-scale2", "format")
    if base_sha256 is not None:
        require(meta["base_sha256"] == base_sha256, "base_hash")
    params = attach(asr_wrapper, int(meta["rank"]), int(meta["layers"]))
    apply(params, load_file(str(path), device="cpu"))
    asr_wrapper.model.eval().requires_grad_(False)
    return meta


def read_audio(row):
    path = Path(row[2])
    path.resolve(strict=True).relative_to((DATA / "audio").resolve())
    audio, sr = sf.read(path, dtype="float32")
    require(sr == 16000 and audio.ndim == 1 and 0 < len(audio) <= 30 * sr, "audio")
    require(np.isfinite(audio).all(), "nonfinite_audio")
    return audio


def collate(w, rows, language, device, dtype):
    p = w.processor
    tok = p.tokenizer
    eos, pad = tok.eos_token_id, tok.pad_token_id
    require((eos, pad) == (151645, 151643), "tokenizer")
    force = None if language == "auto" else language
    prefix = w._build_text_prompt("", force)
    waves = [read_audio(r) for r in rows]
    # Prefix and target are assembled as IDs to exclude all left padding, chat
    # markup and acoustic placeholders from the supervised region.
    z = p(text=[prefix] * len(rows), audio=waves, padding=True, truncation=False,
          return_tensors="pt")
    ids, masks = z["input_ids"], z["attention_mask"].bool()
    seq, targets = [], []
    for i, r in enumerate(rows):
        target = (TAG if force is None else "") + r[3]
        tail = tok.encode(target, add_special_tokens=False)
        require(tail and not {pad, eos, 151644, 151676, 151669, 151670}.intersection(tail),
                "target_special")
        tail = torch.tensor(tail + [eos], dtype=torch.long)
        head = ids[i][masks[i]]
        require((head == 151676).any() and (not force or head[-1].item() == 151704),
                "prompt")
        seq.append(torch.cat((head, tail)))
        targets.append(tail)
    width = max(map(len, seq))
    require(width <= 4096, "length_no_truncation")
    inputs = torch.full((len(rows), width), pad, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    for i, (all_ids, tail) in enumerate(zip(seq, targets)):
        inputs[i, -len(all_ids):] = all_ids
        labels[i, -len(tail):] = tail
        require(torch.equal(inputs[i][labels[i] != -100], tail), "alignment")
    require(not (labels == 151676).any() and (labels[:, -1] == eos).all(), "labels")
    batch = dict(input_ids=inputs.to(device), attention_mask=(inputs != pad).long().to(device),
                 input_features=z["input_features"].to(device=device, dtype=dtype),
                 feature_attention_mask=z["feature_attention_mask"].to(device))
    return batch, labels.to(device), sum(map(len, waves)) / 16000


def loss_batch(w, rows, language, device="cuda", dtype=torch.bfloat16):
    batch, labels, seconds = collate(w, rows, language, device, dtype)
    active = labels[:, 1:] != -100
    # The local ASR thinker projects *every* prefix position to 151936 logits.
    # Restrict the frozen lm_head to the hidden states immediately preceding
    # supervised targets. The hook is scoped to this call and never to generate().
    m = w.model.thinker
    def select(head, args):
        return (args[0][:, :-1][active],)
    hook = m.lm_head.register_forward_pre_hook(select)
    try:
        logits = m(**batch, use_cache=False).logits
    finally:
        hook.remove()
    y = labels[:, 1:][active]
    require(logits.ndim == 2 and logits.shape[0] == len(y), "head_projection")
    losses = F.cross_entropy(logits.float(), y, reduction="none")
    return losses, active.sum(1), seconds


def sample_at(rows, offset, size, seed, cache):
    """Seekable shuffled epochs. Restoring the update counter restores the stream."""
    result = []
    while size:
        epoch, pos = divmod(offset, len(rows))
        if cache.get("epoch") != epoch:
            order = list(range(len(rows)))
            random.Random(seed + epoch).shuffle(order)
            cache.update(epoch=epoch, order=order)
        n = min(size, len(rows) - pos)
        result.extend(rows[i] for i in cache["order"][pos:pos+n])
        size -= n
        offset += n
    return result
