"""Compare the fixed sidecars with identical activation and neighbor-aware training.
Only the new 3 by 2048 rows are learned. Old checkpoints and release are read-only."""
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from cold6 import digest, install, read_sidecar, weights
from register6 import exclusive_save, record, tempo
from probe6 import ROOT, HERE, TARGETS, stimuli, crop, release_engine, norm, run, analyze
from freeze6 import PLAN, sha, inventory
from audit6 import main as audit

FIXED = "17bc7c6067f4b722672c9af59af7a41a829f2cd8fa95a648201fda5c3677733f"
OLD = HERE / "trial1"
NEW = PLAN.parent


def prepare(t, tape, keys, labels, roles):
    h, y, p = tape
    b = weights(h, torch.zeros(len(h), dtype=torch.long, device=h.device), keys[None])[:, 0]
    assert len(roles) == len(labels)
    return p, y, b, labels, roles


def loss_tokens(t, cases, value):
    seq = [prompt + target[:-1] for prompt, y, b, target, role in cases]
    width = max(map(len, seq))
    arr = lambda x: torch.tensor(x, device=value.device)
    ids = arr([[151643] * (width - len(s)) + s for s in seq])
    lab = arr([[-100] * (width - len(target)) + target for _, _, _, target, _ in cases])
    roles = arr([k for _, _, _, _, z in cases for k in z])
    mask = (ids != 151643).long()
    pos, _ = t.get_rope_index(mask)
    with torch.no_grad():
        emb = t.get_input_embeddings()(ids)
    y = torch.cat([r[1] for r in cases])
    b = torch.cat([r[2] for r in cases])
    x = y + (b @ value).to(y.dtype)
    inp = emb.masked_scatter((ids == 151676).unsqueeze(-1), x)
    out = t.model(inputs_embeds=inp, attention_mask=mask, position_ids=pos, use_cache=False)[0]
    take = lab != -100
    ce = F.cross_entropy(t.lm_head(out[take]).float(), lab[take], reduction="none")
    return ce, roles


def collect(e, g, sid, examples, plan, state, read_audio):
    keys = state["keys"].cuda()
    t = e.w.model.thinker
    encode = lambda z: e.w.processor.tokenizer.encode(norm(z), add_special_tokens=False)
    target = encode(g[sid]["text"])
    label = target + [151645]
    x, _ = crop(read_audio(g[sid]["audio"]), first=True)
    y = [x, tempo(x, 86), tempo(x, 114), np.pad(x, (4800, 8000)),
         np.pad(tempo(x, 95), (1600, 3200)), np.pad(tempo(x, 105), (3200, 1600))]
    solo = [prepare(t, record(e, z), keys, label, [0]*len(label)) for z in y]
    grouped = [[] for _ in range(12)]
    for i, kind, word, z, rate, carriers, j in examples:
        if i != sid or kind not in ("front", "middle", "back", "gap") or rate != 100:
            continue
        left = encode(carriers[0]) if kind != "front" else []
        right = encode(carriers[-1]) if kind != "back" else []
        labels = left + target + right + [151645]
        roles = [2]*len(left) + [1]*len(target) + [2]*len(right) + [3]
        grouped[j].append(prepare(t, record(e, z), keys, labels, roles))
    assert all(len(batch) == 4 for batch in grouped)
    return solo, grouped


def train(e, sid, contexts, state):
    solo, grouped = contexts
    t = e.w.model.thinker
    value = torch.nn.Parameter(torch.zeros((3, 2048), dtype=torch.float32, device="cuda"))
    opt = torch.optim.AdamW([value], lr=.0018)
    with torch.no_grad():
        prior = [loss_tokens(t, solo + batch, value)[0] for batch in grouped]
    trace = []
    for step in range(24):
        k = step % len(grouped)
        opt.param_groups[0]["lr"] = .0018 * (.55 + .45 * math.cos(math.pi * step / 24))
        ce, roles = loss_tokens(t, solo + grouped[k], value)
        # Regressions on teacher-forced neighbor tokens pay an additional one-sided penalty.
        original = ce[roles == 0].mean()
        target = ce[roles == 1].mean()
        guard = (ce[roles == 2] - prior[k][roles == 2]).relu().mean()
        adjacent = ce[roles == 2].mean()
        eos = ce[roles == 3].mean()
        loss = (original + .7*target + 2*guard + .25*adjacent + .10*eos
                + 400*value.square().mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([value], 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            value.clamp_(-.035, .035)
        trace.append([round(float(x.detach()), 5) for x in (original, target, guard, adjacent, eos)])
    path = NEW / f"extra{sid}.pt"
    exclusive_save(dict(state, value=value.detach().cpu()), path)
    assert torch.equal(read_sidecar(path, state["branch_sha256"])["keys"], state["keys"])
    return dict(trace=trace, rms=round(float(value.detach().square().mean().sqrt()), 6),
                gate_train=sum(float(x[2].max()) > 0 for b in grouped for x in b))


def examples_for(g, plan, mode, read_audio):
    cases = []
    maps = {}
    for sid in TARGETS:
        ids = plan[mode][str(sid)]
        generated, selections = stimuli(g, ids, read_audio)
        assert set(selections[sid]["ids"]) == set(ids)
        maps[sid] = selections[sid]
        cases.extend(z for z in generated if z[0] == sid)
    cases.sort(key=lambda x: len(x[3]))
    return cases, maps


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def report(label, before, after, cases, mapping):
    out = analyze(cases, before, after, mapping)
    directory = NEW / label
    directory.mkdir(mode=0o700)
    path = directory / "probe.json"
    save(path, out)
    audit(path)
    print(label, json.loads((directory / "whole.json").read_text())["all"])
    print(label, "others", dict(out["stats"]["other"]))


def main():
    torch.cuda.set_per_process_memory_fraction(.4)
    torch.set_num_threads(2)
    torch.manual_seed(606060)
    tic = time.time()
    if sha(PLAN) != FIXED or any(NEW.glob("extra*.pt")):
        raise ValueError("Plan mismatch or a previous guarded model exists")
    p = json.loads(PLAN.read_text())
    g = inventory()
    for j, h in p["hashes"].items():
        assert g[int(j)]["sha"] == h
    for sid in TARGETS:
        assert sha(OLD / f"extra{sid}.pt") == p["baseline"][str(sid)]
    print("[SEALED]", FIXED)
    e = release_engine(ROOT / "release")
    from engine import read_audio
    e.w.model.eval().requires_grad_(False)
    e.branch.net.eval().requires_grad_(False)
    signature = digest(e.branch.net)
    development, development_map = examples_for(g, p, "learn", read_audio)
    results = {}
    for sid in TARGETS:
        state = read_sidecar(OLD / f"extra{sid}.pt", signature)
        context = collect(e, g, sid, development, development_map, state, read_audio)
        stats = train(e, sid, context, state)
        results[sid] = stats
        print("[GUARD]", sid, stats["gate_train"], stats["rms"], round(time.time() - tic, 3))
    del development
    save(NEW / "training.json", results)
    cases, mapping = examples_for(g, p, "test", read_audio)
    examples = [x[:4] for x in cases]
    before, t = run(e, examples)
    print("[OFF]", len(examples), t)
    new_records = []
    for name, directory in (("plain", OLD), ("protected", NEW)):
        ext = install(e, *(directory / f"extra{sid}.pt" for sid in TARGETS))
        try:
            after, t = run(e, examples, ext)
        finally:
            ext.remove()
        new_records.append(after)
        report(name, before, after, cases, mapping)
        print("[ON]", name, t)
    assert [z["gate"] for z in new_records[0]] == [z["gate"] for z in new_records[1]]
    report("paired", new_records[0], new_records[1], cases, mapping)
    assert signature == digest(e.branch.net)
    print("[DONE]", round(time.time() - tic, 3), torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    os.umask(0o077)
    main()
