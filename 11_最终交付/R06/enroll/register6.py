"""One waveform + standard written form -> one opt-in R06 sidecar."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import hashlib
import json
import math
import numpy as np
import torch
from torch.nn import functional as F
from scipy.signal import resample_poly
from cold6 import FORMAT, capture, digest, weights, SUPPORTS, RIVALS, read_sidecar


def release_engine(path):
    p = Path(path).resolve()
    cfg = json.loads((p / "model6.json").read_text(encoding="utf8"))
    if cfg["branch"] not in ("ordered", "lexical"):
        raise ValueError("Need the R06 lexical or ordered model")
    sys.path.insert(0, str(p))
    from runtime6 import Engine
    return Engine()


def crop(x, first=False):
    if x.ndim != 1 or not 3200 <= len(x) <= 160000 or not np.isfinite(x).all():
        raise ValueError("Expected a 0.2 to 10 second mono waveform at 16 kHz")
    env = np.sqrt(np.mean(np.pad(x, (0, -len(x) % 320)).reshape(-1, 320)**2, 1))
    i = np.flatnonzero(env > max(env.max() * .07, .0005))
    spans = [v for v in np.split(i, np.flatnonzero(np.diff(i) > 12) + 1) if len(v) >= 6]
    if not spans or (len(spans) > 1 and not first):
        raise ValueError("Need one clear word. For repeated readings, select the first with --first")
    a, b = int(spans[0][0]) * 320, (int(spans[0][-1]) + 1) * 320
    if not 3200 <= b - a <= 20000:
        raise ValueError("Expected one short word (0.2 to 1.25 s active audio)")
    return np.pad(x[a:b], 2400), (a, b)


def tempo(x, rate):
    return resample_poly(x, 100, rate).astype("float32")


@torch.no_grad()
def record(e, x):
    b = e.branch
    t = e.w.model.thinker
    w = e.w
    prompt = w._build_text_prompt("", e.cfg["lang"])
    z = w.processor(text=[prompt], audio=[x], padding=True, truncation=False,
                    return_tensors="pt").to(w.model.device).to(w.model.dtype)
    with capture(t) as layers:
        y = t.get_audio_features(z.input_features, z.feature_attention_mask)
    h = b.net.proj(torch.cat(layers, -1)).float()
    if int((z.input_ids == 151676).sum()) != len(y):
        raise ValueError("Unexpected Qwen-ASR audio token alignment")
    return h, y, z.input_ids[0].tolist()


@torch.no_grad()
def support_keys(net, tapes):
    # First and last frame are mostly padding. Match three sections of each positive.
    pos = torch.stack([F.normalize(F.adaptive_avg_pool1d(h[1:-1].T, 3).T)
                       for h, y, prompt in tapes[:SUPPORTS]])
    old = F.normalize(net.keys.float().reshape(-1, 3, 2048), dim=-1)
    near = torch.einsum("nkd,akd->na", old, pos).amax(-1).topk(RIVALS).indices
    return torch.cat([pos, old[near]]), near


def teach(t, tapes, bases, target):
    seqs = [prompt + target[:-1] for _, _, prompt in tapes]
    width = max(map(len, seqs))
    ids = torch.tensor([[151643] * (width - len(z)) + z for z in seqs], device=tapes[0][1].device)
    mask = (ids != 151643).long()
    pos, _ = t.get_rope_index(mask)
    with torch.no_grad():
        emb = t.get_input_embeddings()(ids)
    y = torch.cat([x[1] for x in tapes])
    labels = torch.tensor([target] * len(seqs), device=y.device).flatten()
    value = torch.nn.Parameter(y.new_zeros((3, y.size(1)), dtype=torch.float32))
    opt = torch.optim.AdamW([value], lr=.0018)
    ce = []
    # Only these three rows receive gradients. Old model and old lexical keys are frozen.
    for step in range(24):
        opt.param_groups[0]["lr"] = .0018 * (.55 + .45 * math.cos(math.pi * step / 24))
        audio = y + (bases @ value).to(y.dtype)
        z = emb.masked_scatter((ids == 151676).unsqueeze(-1), audio)
        states = t.model(inputs_embeds=z, attention_mask=mask, position_ids=pos, use_cache=False)[0]
        logits = t.lm_head(states[:, -len(target):].reshape(-1, states.size(-1))).float()
        nll = F.cross_entropy(logits, labels)
        loss = nll + 400 * value.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([value], 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            value.clamp_(-.035, .035)
        ce.append(round(float(nll.detach()), 5))
        del logits, loss, states
    return value.detach().cpu(), ce


def exclusive_save(state, out):
    path = Path(out)
    if path.exists():
        raise FileExistsError(path)
    # Create-only, same filesystem. An interrupted job cannot truncate another checkpoint.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="new6-", suffix=".pt", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        torch.save(state, temp)
        read_sidecar(temp, state["branch_sha256"])
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def register(e, waveform, text, out, *, first=False):
    if Path(out).exists():
        raise FileExistsError(out)
    if not (1 <= len(text) <= 8 and text.isalnum()):
        raise ValueError("Use a short standard written form, without punctuation")
    x, span = crop(waveform, first)
    tok = e.w.processor.tokenizer
    target = tok.encode(text, add_special_tokens=False)
    if not target or set(target) & set(tok.all_special_ids):
        raise ValueError("Invalid standard form")
    if getattr(e.w.model.thinker, "_enrolled6", False):
        raise ValueError("Train a fresh sidecar on the original branch")
    net = e.branch.net
    if not hasattr(net, "proj"):
        raise ValueError("Expected a Lexical branch")
    y = [x, tempo(x, 86), tempo(x, 114), np.pad(x, (4800, 8000)),
         np.pad(tempo(x, 95), (1600, 3200)), np.pad(tempo(x, 105), (3200, 1600))]
    e.w.model.eval().requires_grad_(False)
    net.eval().requires_grad_(False)
    tapes = [record(e, z) for z in y]
    keys, near = support_keys(net, tapes)
    bases = [weights(h, torch.zeros(len(h), dtype=torch.long, device=h.device), keys[None])[:, 0]
             for h, _, _ in tapes]
    strength = [round(float(z.sum(1).max()), 3) for z in bases]
    if strength[0] < .25:
        raise ValueError("Weak or ambiguous self-match; cannot register reliably")
    value, ce = teach(e.w.model.thinker, tapes, torch.cat(bases), target + [151645])
    state = dict(format=FORMAT, branch_sha256=digest(net), keys=keys.cpu(), value=value,
                 source_sha256=hashlib.sha256(x.tobytes()).hexdigest())
    exclusive_save(state, out)
    return dict(crop_samples=span, positive_gate=strength, competitors=near.tolist(),
                ce_first=ce[0], ce_last=ce[-1], value_rms=round(float(value.square().mean().sqrt()), 6),
                bytes=Path(out).stat().st_size, training_steps=len(ce))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--word", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--first", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Output exists. Please choose a new checkpoint path.")
    os.umask(0o077)
    torch.set_num_threads(2)
    e = release_engine(args.release)
    from engine import read_audio
    print(json.dumps(register(e, read_audio(args.audio), args.word, args.out, first=args.first),
                     ensure_ascii=False))
