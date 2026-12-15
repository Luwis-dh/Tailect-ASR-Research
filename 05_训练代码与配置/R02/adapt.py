"""R02 single-GPU adaptation of original Qwen3-ASR-1.7B, offline only. See --help.

Supply one-based row number allowlists, one ID per line or a JSON integer
array. Use load_adapter(fresh_asr_wrapper, checkpoint_dir_or_safetensors)
for decoding. A best_proxy is only a shortlist by validation body NLL.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import signal
import sys
import time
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
BASE = ROOT / "Qwen3-ASR-1.7B"
DATA = ROOT / "tiantai_ready_1214"
COUNTS = {"train": 129270, "validation": 6234}
SOURCES = {"magic", "luyin", "scene", "yubao_sentence", "yubao_vocabulary",
           "douyin", "ttrjs", "110_audio", "audio/110_audio"}
TAG = "language Tiantai<asr_text>"
PAUSE = False


class CheckError(ValueError):
    """Fixed, non-sensitive diagnostics safe to emit to the monitor."""


def require(ok, reason):
    if not ok:
        raise CheckError(reason)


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
    if os.name == "nt":
        return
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
    raw = Path(path).read_text(encoding="utf-8-sig").strip()
    require(raw, "empty_allowlist")
    values = json.loads(raw) if raw.startswith("[") else list(map(int, raw.split()))
    require(values and all(type(v) is int and v > 0 for v in values), "ids")
    require(len(set(values)) == len(values), "duplicate_ids")
    return set(values)


def norm(s):
    return re.sub(r"[\W_]+", "", s.casefold())


def read_data(args):
    """No repacking. Index the original manifests by their one-based line numbers."""
    allowed = SOURCES if args.allow_110 else {k for k in SOURCES if "110" not in k}
    requested = set(args.sources.split(",")) if args.sources else allowed
    require(requested and requested <= allowed, "sources_or_110_access")
    val_keys, val_paths, seen = set(), set(), Counter()
    sets, counts, removed, hashes = {}, {}, Counter(), {}
    for split in ("validation", "train"):
        is_train = split == "train"
        path = DATA / (split + ".jsonl")
        ids = read_ids(args.train_ids if is_train else args.val_ids)
        hashes[split + "_allowlist"] = hashlib.sha256(encode(sorted(ids)).encode()).hexdigest()
        rows, digest = [], hashlib.sha256()
        with path.open("rb") as f:
            for n, raw in enumerate(f, 1):
                digest.update(raw)
                if b"110_audio" in raw and not args.allow_110:
                    require(n not in ids, "110_in_allowlist_without_authorization")
                    removed[split + "_110"] += 1
                    continue
                if is_train and n not in ids:
                    continue
                x = json.loads(raw)
                audio = x["audio"]
                k = source(audio)
                require(k in allowed, "unauthorized")
                require(x.get("split", split) == split, "split")
                if is_train and k not in requested:
                    removed["train_sources"] += 1
                    continue
                text = x["text"]
                require(text.startswith(TAG) and text.count("<asr_text>") == 1, "tag")
                y = text[len(TAG):]
                require(y.strip() and "<|" not in y, "empty_or_control")
                key = norm(y)
                if not is_train:
                    val_keys.add(key)
                    val_paths.add(audio)
                if n not in ids:
                    continue
                if is_train:
                    require(audio not in val_paths, "overlap_audio")
                    # train membership does not depend on validation text.
                rows.append((n, k, audio, y))
        require(n == COUNTS[split], "line_count")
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
        for name in ("q_proj", "v_proj", "o_proj"):
            setattr(attn, name, LowRank(getattr(attn, name), rank))
    for block in m.thinker.audio_tower.layers[-8:]:
        attn = block.self_attn
        for name in ("q_proj","v_proj","out_proj"):
            setattr(attn,name,LowRank(getattr(attn,name),rank))
    for name in ("proj1","proj2"):
        a=m.thinker.audio_tower
        setattr(a,name,LowRank(getattr(a,name),rank))
    params = {n: p for n, p in m.named_parameters() if p.requires_grad}
    require(len(params) == (layers+8)*6+4, "trainable_params")
    return params


@torch.no_grad()
def apply(params, weights):
    require(params.keys() == weights.keys(), "adapter_keys")
    for k, p in params.items():
        require(weights[k].shape == p.shape and torch.isfinite(weights[k]).all(), "adapter_value")
        p.copy_(weights[k])


def load_adapter(asr_wrapper, path, *, base_sha256=None):
    """Apply an unmerged adapter exactly once to a fresh Qwen3ASRModel wrapper."""
    path = Path(path)
    if path.is_dir():
        path = path / "adapter.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as src:
        meta = src.metadata()
    require(meta["format"] == "R02-joint-scale2", "format")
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
    require(sr > 0 and audio.ndim in (1, 2) and 0 < len(audio) <= 30 * sr, "audio")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    require(0 < len(audio) <= 480000, "resampled_duration")
    require(np.isfinite(audio).all(), "nonfinite_audio")
    return audio


def fast_audio(w):
    # Qwen uses cu_seqlens for independent samples under FA2 only.
    import types
    t=w.model.thinker
    print('[BACKEND]',w.model.config._attn_implementation,t.config._attn_implementation,t.audio_tower.layers[0].self_attn.config._attn_implementation,t.model.layers[0].self_attn.config._attn_implementation)
    import flash_attn
    t.audio_tower.config._attn_implementation="flash_attention_2"
    for block in t.audio_tower.layers:
        block.self_attn.config._attn_implementation="flash_attention_2"
    require(t.audio_tower.layers[0].self_attn.config._attn_implementation=='flash_attention_2','fa2')
    def joint(self,input_features,feature_attention_mask=None,audio_feature_lengths=None):
        lens=feature_attention_mask.sum(-1).long()
        flat=input_features.permute(0,2,1)[feature_attention_mask.bool()].T.contiguous()
        return self.audio_tower(flat,feature_lens=lens).last_hidden_state
    t.get_audio_features=types.MethodType(joint,t)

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
    require(not (masks[:, :-1] & ~masks[:, 1:]).any(), "processor_not_left_padded")
    require(z["feature_attention_mask"].shape[1] == z["input_features"].shape[-1],
            "acoustic_padding")
    seq, targets = [], []
    for i, r in enumerate(rows):
        target = (TAG if force is None else "") + r[3]
        tail = tok.encode(target, add_special_tokens=False)
        require(tail and tail.count(151704) == int(force is None)
                and not {pad, eos, 151644, 151676, 151669, 151670}.intersection(tail),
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
    attention = (inputs != pad).long()
    expected = attention.cumsum(1) > masks.sum(1, keepdim=True)
    require(torch.equal(expected, labels != -100), "left_padding_alignment")
    batch = dict(input_ids=inputs.to(device), attention_mask=attention.to(device),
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
    block_size=FIXED_SIZE
    while size:
        epoch, pos = divmod(offset, len(rows))
        if cache.get("epoch") != epoch:
            order = list(range(len(rows)))
            random.Random(seed + epoch).shuffle(order)
            # Random blocks of similar duration, deterministic even after restart.
            buckets=defaultdict(list)
            for j in order:
                buckets[int(DUR[rows[j][0]]*1.6)].append(j)
            blocks=[];tail=[]
            for b in buckets.values():
                n=len(b)//block_size*block_size
                blocks.extend(b[i:i+block_size] for i in range(0,n,block_size))
                tail+=b[n:]
            blocks.extend(tail[i:i+block_size] for i in range(0,len(tail),block_size))
            random.Random(seed+epoch+89).shuffle(blocks)
            order=[i for b in blocks for i in b]
            cache.update(epoch=epoch, order=order)
        n = min(size, len(rows) - pos)
        result.extend(rows[i] for i in cache["order"][pos:pos+n])
        size -= n
        offset += n
    return result


def rng_state(cuda):
    kind, keys, index, has_gauss, gauss = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), index, has_gauss, gauss),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if cuda else None)


def restore_rng(rng):
    random.setstate(rng["python"])
    kind, keys, *rest = rng["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])


def restore(folder, signature, params, opt, sched):
    """Trusted job-only checkpoints. Never load a pickle supplied for inference."""
    sums = read_obj(folder / "checksums.json")
    require(set(sums) == {"adapter.safetensors", "state.pt"}, "checkpoint_files")
    for name, expected in sums.items():
        require(sha(folder / name) == expected, "checkpoint_digest")
    state = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
    require(state["signature"] == signature, "config_changed")
    apply(params, load_file(str(folder / "adapter.safetensors"), device="cpu"))
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    step = state["progress"]["step"]
    require(sched.last_epoch == step, "scheduler_step")
    if step:
        require(len(opt.state) == len(params), "optimizer_count")
        for p in params.values():
            entry = opt.state[p]
            require(int(entry["step"]) == step, "optimizer_step")
            for k in ("exp_avg", "exp_avg_sq"):
                require(entry[k].shape == p.shape and torch.isfinite(entry[k]).all(), "moment")
    restore_rng(state["rng"])
    return state["progress"]


def checkpoint(out, signature, meta, params, opt, sched, progress):
    """Save and really reload before publishing a pointer. Retain all prior steps."""
    step = progress["step"]
    root = out / "checkpoints"
    root.mkdir(exist_ok=True)
    target = root / f"step-{step:08d}"
    # A previous process might have exited between rename and pointer publication.
    if target.exists():
        target = root / (target.name + "-" + uuid.uuid4().hex[:8])
    tmp = root / (".writing-" + uuid.uuid4().hex)
    tmp.mkdir()
    cpu = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    save_file(cpu, str(tmp / "adapter.safetensors"), metadata={**meta, "step": str(step)})
    plain = {**progress, "source_seen": dict(progress["source_seen"])}
    state = dict(signature=signature, progress=plain, optimizer=opt.state_dict(),
                 scheduler=sched.state_dict(), rng=rng_state(next(iter(params.values())).is_cuda))
    torch.save(state, tmp / "state.pt")
    sums = {}
    for name in ("adapter.safetensors", "state.pt"):
        with (tmp / name).open("rb+") as f:
            os.fsync(f.fileno())
        sums[name] = sha(tmp / name)
    atomic(tmp / "checksums.json", sums)
    sync_dir(tmp)
    actual = restore(tmp, signature, params, opt, sched)
    require(actual == plain, "checkpoint_roundtrip")
    os.replace(tmp, target)
    sync_dir(root)
    pointer = dict(step=step, path=str(target.relative_to(out)), hashes=sums,
                   signature=signature, verified_reload=True)
    atomic(out / "latest.json", pointer)
    if progress["best_step"] == step:
        atomic(out / "best_proxy.json", dict(pointer, val_body_loss=progress["best"]))
    sync_dir(out)
    return str(target)


class Monitor:
    def __init__(self, out, total):
        self.out = out
        self.state = dict(step=0, total=total, loss=None, val_loss=None,
                          lr=None, sps=None, checkpoint=None)
        self.last = 0

    def emit(self, status, **extras):
        row = dict(self.state, ts=time.time(), status=status, **extras)
        self.last = row["ts"]
        with (self.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(encode(row) + "\n")
        atomic(self.out / "status.json", row)
        print("[METRIC]", encode(row), flush=True)


@torch.no_grad()
def validate(w, rows, args, monitor):
    # Keep body NLL separate. Language markers and EOS can dominate short clips.
    taglen = 0 if args.language != "auto" else len(
        w.processor.tokenizer.encode(TAG, add_special_tokens=False))
    stats = defaultdict(Counter)
    start = time.monotonic()
    monitor.emit("评估", evaluated=0, val_total=len(rows))
    for i in range(0, len(rows), args.val_batch):
        items = rows[i:i + args.val_batch]
        values, lengths, seconds = loss_batch(w, items, args.language)
        values = values.cpu()
        require(torch.isfinite(values).all(), "nonfinite_validation")
        for (_, k, _, _), vec in zip(items, values.split(lengths.tolist()), strict=True):
            body = vec[taglen:-1]
            require(len(body) > 0, "missing_body")
            for group in (k, "all"):
                stats[group].update(n=1, nll=vec.sum().item(), tokens=len(vec),
                                    body_nll=body.sum().item(), body_tokens=len(body),
                                    eos_nll=vec[-1].item())
        if time.time() - monitor.last >= 10:
            monitor.emit("评估", evaluated=i + len(items), val_total=len(rows))
    breakdown = {k: {**s, "loss": s["nll"] / s["tokens"],
                     "body_loss": s["body_nll"] / s["body_tokens"],
                     "eos_loss": s["eos_nll"] / s["n"]} for k, s in stats.items()}
    allrows = breakdown["all"]
    monitor.state.update(val_loss=allrows["loss"], val_body_loss=allrows["body_loss"])
    monitor.emit("评估", evaluated=len(rows), val_total=len(rows),
                 val_seconds=time.monotonic() - start, by_source=breakdown)
    return allrows["body_loss"]


def backward(w, rows, language, micro):
    nll, tokens, audio_s = 0.0, 0, 0.0
    for i in range(0, len(rows), micro):
        values, _, seconds = loss_batch(w, rows[i:i + micro], language)
        loss = values.sum()
        require(torch.isfinite(loss), "nonfinite_train")
        loss.backward()
        nll += loss.item()
        tokens += values.numel()
        audio_s += seconds
        del loss, values
    return nll / tokens, tokens, audio_s


def update(w, rows, args, params, opt, sched, progress, monitor):
    initial_rng = rng_state(True)
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            loss, tokens, audio_s = backward(w, rows, args.language, progress["micro"])
            break
        except torch.cuda.OutOfMemoryError:
            if progress["micro"] == 1:
                raise
            progress["micro"] = max(1, progress["micro"] // 2)
            monitor.emit("运行", event="microbatch_retry", micro=progress["micro"])
        # Re-run the exact same rows, no optimizer or scheduler advance on OOM.
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        restore_rng(initial_rng)
    for p in params.values():
        require(p.grad is not None, "missing_gradient")
        p.grad.div_(tokens)
    grad = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
    lr = opt.param_groups[0]["lr"]
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    progress["step"] += 1
    progress["samples"] += len(rows)
    progress["audio_s"] += audio_s
    progress["source_seen"].update(r[1] for r in rows)
    return loss, lr, float(grad), tokens, audio_s


def lr_factor(step, warmup, steps):
    if step < warmup:
        return (step + 1) / warmup
    fraction = min(1., (step - warmup) / max(1, steps - warmup))
    return 0.1 + 0.45 * (1 + math.cos(math.pi * fraction))


def pause_requested(out, args, step):
    return PAUSE or (out / "PAUSE").exists() or args.pause_at == step


def request_pause(signum, frame):
    global PAUSE
    PAUSE = True


def run(args, out, monitor):
    monitor.emit("运行", event="reload" if args.resume else "initializing")
    from qwen_asr import Qwen3ASRModel
    import inspect
    import transformers
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "bf16_cuda")
    require(torch.cuda.device_count() == 1, "one_visible_gpu_required")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    global DUR
    DUR={r[0]:r[2] for r in read_obj(Path('runs/R02_audit/train_private.json'))}
    sets, summary = read_data(args)
    rows, val = sets["train"], sets["validation"]
    base_files = sorted(x.name for x in BASE.iterdir() if x.suffix in ('.safetensors','.json','.txt'))
    require(len([s for s in base_files if s.endswith('.safetensors')])==2,'base_shards')
    base_hashes = {name: sha(BASE / name) for name in base_files}
    w = Qwen3ASRModel.from_pretrained(str(BASE), dtype=torch.bfloat16, device_map="cuda:0",
                                      local_files_only=True, attn_implementation="flash_attention_2")
    fast_audio(w)
    # Verify no information passes between utterances in the packed encoder.
    with torch.no_grad():
        a=torch.randn((2,128,453),device='cuda',dtype=torch.bfloat16)
        mask=(torch.arange(453,device='cuda')[None,:]<torch.tensor([328,453],device='cuda')[:,None]).long()
        joint=w.model.thinker.get_audio_features(a,mask)
        single=w.model.thinker.get_audio_features(a[:1],mask[:1])
        a[1].zero_()
        test=w.model.thinker.get_audio_features(a,mask)[:len(single)]
        sim=F.cosine_similarity(single.float(),joint[:len(single)].float(),dim=-1).mean().item()
        print('[ISOLATION]',sim,torch.equal(test,joint[:len(single)]))
        require(sim>0.99 and torch.equal(test,joint[:len(single)]),'cross_sample_attention')
    params = attach(w, args.rank, args.layers)
    opt = torch.optim.AdamW(params.values(), fused=True, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, args.warmup, args.steps))
    stable = {k: v for k, v in vars(args).items() if k not in ("resume", "pause_at")}
    config = dict(args=stable, data=summary, trainable=sum(p.numel() for p in params.values()),
                  base=base_hashes, script_sha256=sha(__file__), torch=str(torch.__version__),
                  python=sys.version, transformers=transformers.__version__,
                  backend={type(x).__name__: sha(inspect.getfile(type(x))) for x in
                           (w, w.processor, w.model, w.processor.feature_extractor)},
                  gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    signature = hashlib.sha256(encode(config).encode()).hexdigest()
    meta = dict(format="R02-joint-scale2", rank=str(args.rank), layers=str(args.layers),
                base_sha256=hashlib.sha256(encode(base_hashes).encode()).hexdigest(), signature=signature,
                language=args.language)
    monitor.emit("运行", event="loaded", trainable=config["trainable"],
                 train_n=len(rows), val_n=len(val), signature=signature)
    resumed_step = -1
    if args.resume:
        require(read_obj(out / "config.json") == config, "resume_config")
        latest = read_obj(out / "latest.json")
        folder = out / latest["path"]
        require(folder.resolve().parent == (out / "checkpoints").resolve(), "resume_path")
        require(read_obj(folder / "checksums.json") == latest["hashes"], "resume_hashes")
        progress = restore(folder, signature, params, opt, sched)
        require(progress["step"] == latest["step"], "resume_step")
        resumed_step = progress["step"]
        progress["source_seen"] = Counter(progress["source_seen"])
        monitor.state.update(step=progress["step"], checkpoint=str(folder))
        monitor.emit("运行", event="resumed", micro=progress["micro"])
    else:
        atomic(out / "config.json", config)
        progress = dict(step=0, samples=0, audio_s=0., micro=args.batch,
                        source_seen=Counter(), best=None, best_step=0, stale=0,
                        anchor=None, train_seconds=0.)
    cache, recent = {}, deque(maxlen=20)
    global FIXED_SIZE
    FIXED_SIZE = effective = args.batch * args.accum
    while True:
        step = progress["step"]
        done = step == args.steps or progress["stale"] >= args.patience
        pause = pause_requested(out, args, step)
        if step != resumed_step:
            evaluate = step % args.eval_every == 0 or step == args.steps
            if evaluate:
                value = validate(w, val, args, monitor)
                if progress["best"] is None or value < progress["best"]:
                    progress.update(best=value, best_step=step)
                if progress["anchor"] is None or value < progress["anchor"] - args.min_delta:
                    progress.update(anchor=value, stale=0)
                else:
                    progress["stale"] += 1
                done = step == args.steps or progress["stale"] >= args.patience
                pause = pause_requested(out, args, step)
            if evaluate or pause or (args.save_every and step % args.save_every == 0):
                path = checkpoint(out, signature, meta, params, opt, sched, progress)
                monitor.state.update(checkpoint=path)
                monitor.emit("运行", event="checkpoint_reloaded", best_proxy=progress["best_step"],
                             stale=progress["stale"], seen=progress["source_seen"])
        if done or pause:
            reason = "target_steps" if step == args.steps else ("proxy_patience" if done else "pause")
            monitor.emit("完成" if done else "暂停", event=reason,
                         samples=progress["samples"], audio_s=progress["audio_s"],
                         train_seconds=progress["train_seconds"], best_proxy=progress["best_step"],
                         seen=progress["source_seen"])
            return
        batch = sample_at(rows, progress["samples"], effective, args.seed, cache)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        loss, lr, grad, tokens, audio_s = update(w, batch, args, params, opt, sched, progress, monitor)
        elapsed = time.monotonic() - start
        progress["train_seconds"] += elapsed
        recent.append(elapsed)
        sps = effective * len(recent) / max(1e-9, sum(recent))
        monitor.state.update(step=progress["step"], loss=loss, lr=lr, sps=sps,
                             val_loss=None, val_body_loss=None)
        monitor.emit("运行", event="update", samples=progress["samples"],
                     epoch=progress["samples"] / len(rows), train_seconds=progress["train_seconds"],
                     tokens=tokens, audio_s=audio_s, seconds=elapsed, grad_norm=grad,
                     micro=progress["micro"], peak_alloc_MiB=torch.cuda.max_memory_allocated() / 2**20,
                     peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--train-ids", required=True)
    p.add_argument("--val-ids", required=True)
    p.add_argument("--allow-110", action="store_true")
    p.add_argument("--sources", help="Optional comma-separated subset of approved training sources")
    p.add_argument("--text-cap", type=int, default=0)
    p.add_argument("--language", choices=["auto", "Tiantai"], default="auto",
                   help="Tiantai supplies the metadata prefix as a fixed prompt")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=1214)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--warmup", type=int)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--val-batch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--min-delta", type=float, default=0.005)
    p.add_argument("--pause-at", type=int)
    p.add_argument("--resume", choices=["latest"])
    args = p.parse_args()
    if args.warmup is None:
        args.warmup = min(args.steps - 1, max(1, round(args.steps * 0.05)))
    require(min(args.batch, args.accum, args.val_batch, args.eval_every,
                args.patience, args.steps, args.lr) > 0, "invalid_args")
    require(0 <= args.warmup < args.steps and min(args.text_cap, args.save_every,
            args.weight_decay, args.min_delta) >= 0, "invalid_schedule")
    return args


def main():
    import fcntl
    args = options()
    os.umask(0o077)
    out = Path(args.out)
    out.resolve().relative_to((ROOT / "tt_asr_R01").resolve())
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    else:
        require((out / "latest.json").is_file(), "no_latest")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor = Monitor(out, args.steps)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(sig, request_pause)
        try:
            run(args, out, monitor)
        except Exception as exc:
            frame = exc.__traceback__
            while frame.tb_next and frame.tb_next.tb_frame.f_code.co_filename == __file__:
                frame = frame.tb_next
            import traceback
            traceback.print_exc()
            monitor.emit("失败", error=type(exc).__name__, line=frame.tb_lineno,
                         check=str(exc) if isinstance(exc, CheckError) else None)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


