"""Optional R06 lexical registration. Attach to an idle, already loaded Engine.
No text parsing, decoding hook or extra audio encoder. One request per Engine.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import types
import torch
from torch.nn import functional as F

FORMAT = "R06.cold.1"
WIDTH = 5
SUPPORTS = 3
RIVALS = 4
# Rows are temporal keys, not vocabulary token IDs.
SHAPES = {"keys": (SUPPORTS + RIVALS, 3, 2048), "value": (3, 2048)}


def digest(net):
    # Both Ordered and WordDialect use the same lexical network.
    h = hashlib.sha256()
    for name, t in sorted(net.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def read_sidecar(path, signature):
    path = Path(path)
    if path.stat().st_size > 512 * 1024:
        raise ValueError("Unexpected sidecar file size")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT or state.get("branch_sha256") != signature:
        raise ValueError("Sidecar format or lexical branch fingerprint mismatch")
    for key, shape in SHAPES.items():
        t = state[key]
        if t.shape != shape or t.dtype != torch.float32 or not torch.isfinite(t).all():
            raise ValueError(f"Invalid {key}")
    if state["value"].abs().max() > .04:
        raise ValueError("Unsafe residual")
    if (state["keys"].norm(dim=-1) - 1).abs().max() > .01:
        raise ValueError("Invalid key norm")
    return state


@contextmanager
def capture(thinker):
    frames = []
    handles = []
    try:
        for i in (15, 21):
            handles.append(thinker.audio_tower.layers[i].register_forward_hook(
                lambda m, a, o: frames.append(o[0])))
        yield frames
    finally:
        for hook in handles:
            hook.remove()


def groups(mask, size):
    n = mask.sum(-1).long()
    lens = (n % 100 + 7) // 8 + n // 100 * 13
    return torch.searchsorted(lens.cumsum(0), torch.arange(size, device=n.device), right=True)


def shift(x, ids, k):
    # Do not wrap last -> first frame even if there is only one utterance.
    t = torch.arange(len(x), device=x.device)
    valid = (t >= k) & (t - k < len(x)) & (ids == ids.roll(k))
    return x.roll(k, 0).masked_fill(~valid.reshape((-1,) + (1,) * (x.ndim - 1)), -2.0)


def peak(x, ids, sign):
    a = shift(x, ids, sign)
    for j in range(2, WIDTH + 1):
        a = torch.maximum(a, shift(x, ids, j * sign))
    return a


def weights(x, ids, keys):
    """Return a sparse (frames, words, 3) temporal basis after local competition."""
    words = len(keys)
    sim = (x.float() @ keys.flatten(0, 2).T).reshape(len(x), words, SUPPORTS + RIVALS, 3)
    triple = (peak(sim[..., 0], ids, 1) + sim[..., 1] + peak(sim[..., 2], ids, -1)) / 3
    pos = triple[..., :SUPPORTS].amax(-1)
    neg = triple[..., SUPPORTS:].amax(-1)
    confidence = (torch.minimum(pos - .64, pos - neg - .015) / .10).clamp(0, 1)
    # Evidence can extend only within the same utterance and only to locally similar frames.
    gate = torch.maximum(confidence, torch.maximum(peak(confidence, ids, 1), peak(confidence, ids, -1)))
    local = sim[:, :, :SUPPORTS].amax(2)
    gate = gate * ((local.amax(-1) - .36) / .28).clamp(0, 1)
    if words > 1:
        which = (gate + local.amax(-1) * .001).argmax(-1, keepdim=True)
        gate = torch.zeros_like(gate).scatter(1, which, gate.gather(1, which))
    return torch.softmax(local * 10, dim=-1) * gate[..., None]


class Extra:
    def __init__(self, engine, paths):
        self.branch = engine.branch
        self.t = engine.w.model.thinker
        if getattr(self.t, "_enrolled6", False):
            raise RuntimeError("Remove existing sidecars first")
        self.orig = self.t.get_audio_features
        self.net = self.branch.net
        if not hasattr(self.net, "proj") or not hasattr(self.net, "keys"):
            raise ValueError("R06 lexical or ordered branch required")
        signature = digest(self.net)
        if not paths:
            raise ValueError("Specify sidecar paths")
        states = [read_sidecar(p, signature) for p in paths]
        if len(set(s["source_sha256"] for s in states)) != len(states):
            raise ValueError("Duplicate recording")
        self.keys, self.value = (torch.stack([s[k] for s in states]).to(self.net.keys.device)
                                 for k in ("keys", "value"))
        self.calls = 0
        self.last = None

    def install(self):
        if getattr(self.t, "_enrolled6", False) or self.t.get_audio_features != self.orig:
            raise RuntimeError("Engine already changed")

        def attached(t, input_features, feature_attention_mask=None, audio_feature_lengths=None):
            if feature_attention_mask is None:
                raise ValueError("Missing audio frame boundaries")
            with capture(t) as layers:
                y = self.orig(input_features, feature_attention_mask=feature_attention_mask,
                              audio_feature_lengths=audio_feature_lengths)
            x = self.net.proj(torch.cat(layers, -1))
            ids = groups(feature_attention_mask, len(y))
            b = weights(x, ids, self.keys)
            self.calls += 1
            self.last = (ids.detach(), b.detach().sum(-1))
            delta = b.flatten(1) @ self.value.flatten(0, 1)
            return y + delta.to(y.dtype)

        self.method = types.MethodType(attached, self.t)
        self.t._enrolled6 = True
        self.t.get_audio_features = self.method
        return self

    def remove(self):
        if self.t.get_audio_features != self.method:
            raise RuntimeError("Remove in reverse order")
        self.t.get_audio_features = self.orig
        del self.t._enrolled6


def install(engine, *paths):
    return Extra(engine, paths).install()
