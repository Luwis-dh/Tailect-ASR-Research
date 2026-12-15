"""O02. Frozen R02, original allowlisted magic training rows only.

No learning, no validation access, no retrieval. A pair of different reader IDs
is one script-level unit. A held-out donor tests attributions on both matched
and mismatched inputs. All identifying fields remain in memory.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

os.environ.update(TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch
import torch.nn.functional as F
import r3_order_count as o
from r3_order_count import check

ROOT = o.ROOT
RELEASE = ROOT / "Tiantai_ASR_R02"
TAGS = (4, 8, 14)
LO, HI = 22, 72
MAX_TAIL = 36
EPS = .02
START = time.monotonic()
PAUSE = False
SCHEMA = 2


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, obj):
    q = p.with_suffix(".tmp")
    with q.open("w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(q, p)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def report(stage, **kw):
    status = dict(stage=stage, ts=time.time(), elapsed_s=round(time.monotonic()-START, 2), **kw)
    print("[O02]", json.dumps(status, sort_keys=True, allow_nan=False), flush=True)
    return status


def pause(*args):
    global PAUSE
    PAUSE = True


@dataclass(frozen=True)
class Recording:
    line: int
    voice: int
    path: Path
    raw: str
    key: str
    seconds: float
    seen: bool


def allowlist(r02):
    folder = r02/"runs/R02_audit"
    rows = [int(x) for x in (folder/"train.ids").read_text().split()]
    check(rows == sorted(set(rows)) and digest(rows) == o.ALLOW_SHA, "train_ids")
    allowed = set(rows)
    times, people, speakers = {}, {}, {}
    for n, item in enumerate(o.train_metadata(folder/"train_private.json"), 1):
        if n not in allowed:
            continue
        check(item[0] == n and float(item[2]) > 0, "metadata")
        times[n] = float(item[2])
        if item[1] in o.QUERY_SOURCES:
            who = o.speaker(item[5], people)
            if who and item[1] == "magic":
                speakers[n] = who
    check(n == 129270 and allowed == times.keys(), "incomplete_metadata")
    seen = o.prior_membership(allowed, times, read(r02/"runs/R02_C1/lineage.json"))
    check(o.TRAIN.resolve() == o.TRAIN and sha(o.TRAIN) == o.TRAIN_SHA, "manifest")
    metadata = []
    bank = defaultdict(list)
    with o.TRAIN.open("rb") as f:
        for n, line in enumerate(f, 1):
            if n not in speakers:
                continue
            row = json.loads(line)
            path = Path(row["audio"])
            check(row.get("split", "train") == "train" and
                  "magic" in path.relative_to(o.TRAIN.parent/"audio").parts[:-1] and
                  row["text"].startswith(o.TAG) and row["text"].count("<asr_text>") == 1,
                  "magic_source")
            raw = row["text"][len(o.TAG):]
            key, widths = o.script(raw)
            if not key:
                continue
            who = speakers[n]
            metadata.append((key, widths, who, times[n], n in seen))
            bank[who].append(Recording(n, who, path, raw, key, times[n], n in seen))
    check(n == 129270 and len(metadata) == 85905, "O01_population")
    return metadata, bank


def candidates(r02):
    magic, bank = allowlist(r02)
    docs, donors = o.group_docs(magic, False)
    multi = [d for d in docs if d.mask.bit_count() >= 2]
    D = {}
    for n in range(1, 6):
        D.update(o.count_d(multi, donors, n, o.count_c(docs, n))[0])
    cases = []
    for doc in multi:
        pair = o.choose_pair(doc, D)
        if pair and o.controls(doc, donors, *pair)[1].bit_count() >= 2:
            check(len(doc.voices) == 2, "O01_readers")
            cases.append((doc, pair))
    check(len(D) == 3864 and len(cases) == 214, "O01_not_reproduced")
    cases.sort(key=lambda x: digest(["O02-v1", x[0].text]))
    report("O01_reproduced", scripts=len(cases), D=len(D))
    return cases, bank, D


def pieces(tok, rec):
    """Stable Unicode boundaries, including byte-fallback token sequences."""
    ids = tok.encode(rec.raw, add_special_tokens=False)
    if not 3 <= len(ids) <= MAX_TAIL or set(ids) & {151676,151643,151644,151645,151704,151669,151670}:
        return None
    def decode(t):
        return tok.decode(t, clean_up_tokenization_spaces=False, skip_special_tokens=False)
    if decode(ids) != rec.raw:
        return None
    # A boundary in a multi-token Unicode code point is never eligible.
    boundaries = defaultdict(list)
    for i in range(len(ids)+1):
        s = decode(ids[:i])
        if rec.raw.startswith(s) and "\ufffd" not in s:
            key = o.normalize(s)
            if rec.key.startswith(key):
                boundaries[len(key)].append(i)
    def locate(word):
        first = rec.key.index(word)
        for i in reversed(boundaries.get(first, [])):
            for j in boundaries.get(first + len(word), []):
                if j > i and o.normalize(decode(ids[i:j])) == word:
                    return list(range(i, j))
        return None
    return ids, locate


def pair_targets(doc, official, D, readers):
    """Try the original O01 pair first, then prespecified exact-boundary sensitivity."""
    words = [(i,t) for n in range(1,6) for i,t in doc.parts(n) if t in D]
    seed = hashlib.sha256(("R03-order|"+doc.text).encode()).digest()[:8]
    random.Random(int.from_bytes(seed, "big")).shuffle(words)
    exact = [(i,t) for i,t in words if all(p[1](t) for p in readers)]
    choices = [official]
    for j, (x,a) in enumerate(exact):
        for y,b in exact[j+1:]:
            if y >= x+len(a)+2:
                choices.append((a,b))
            if x >= y+len(b)+2:
                choices.append((b,a))
    for pair in choices:
        items = []
        for ids, locate in readers:
            u,v = map(locate, pair)
            if not u or not v or max(u) >= min(v):
                break
            other = sorted(set(range(len(ids))) - set(u) - set(v))
            if len(other) < 2:
                break
            items.append((ids, (u, v, other)))
        if len(items) == 2:
            return pair, items
    return None


def count_frames(seconds):
    hops = math.ceil(round(seconds*16000)/160)
    return int(13*(hops//100) + ((hops % 100)+7)//8)


def donors(rec, pool, pair, blocked):
    # Closest valid same-reader held-out mismatch. It is NOT a patch donor.
    unique = {}
    for r in pool:
        if r.key in blocked or not (.8*rec.seconds <= r.seconds <= 1.25*rec.seconds):
            continue
        if any(w in r.key for w in pair) or count_frames(r.seconds) < max(TAGS):
            continue
        if r.key not in unique or abs(r.seconds-rec.seconds) < abs(unique[r.key].seconds-rec.seconds):
            unique[r.key] = r
    options = sorted(unique.values(), key=lambda r:(abs(r.seconds-rec.seconds), r.line))
    if len(options) < 4:
        return None
    wrong = next((r for r in options if LO <= count_frames(r.seconds) <= HI), None)
    if not wrong:
        return None
    other = [r for r in options if r != wrong]
    random.Random(1202 + rec.line).shuffle(other)
    return [rec, wrong, *other[:3]]


def wave(rec):
    import soundfile as sf
    import soxr
    check(rec.path.resolve(strict=True).is_relative_to((o.TRAIN.parent/"audio").resolve()), "path")
    x,sr = sf.read(rec.path, dtype="float32", always_2d=True)
    check(sr > 0 and 0 < len(x) <= 30*sr and np.isfinite(x).all(), "audio")
    y = x.mean(1)
    if x.shape[1] > 1 and y.std() < .12*x.std():
        y = x[:,x.std(axis=0).argmax()]
    if sr != 16000:
        y = soxr.resample(y, sr, 16000)
    check(abs(len(y)/16000-rec.seconds) < .1, "duration_drift")
    return y


def duplicate(a, b):
    """High global cross-correlation at any shift, channel polarity, or near-identical envelope."""
    from scipy.signal import correlate
    def center(x):
        y = x.astype(np.float64) - x.mean()
        return y / max(np.sqrt((y*y).sum()), 1e-12)
    def envelope(x):
        edges = np.linspace(0, len(x), 161).astype(int)
        energy = np.diff(np.r_[0.,np.cumsum(x.astype(np.float64)**2)][edges])
        return center(np.log(1.e-9 + energy))
    if abs((envelope(a)*envelope(b)).sum()) >= .985:
        return True
    return float(np.abs(correlate(center(a), center(b), method="fft")).max()) >= .80


def audit_waves(groups):
    x = [[wave(r) for r in group] for group in groups]
    for group in x:
        for i,v in enumerate(group):
            n = count_frames(len(v)/16000)
            if v.std() < 1.e-5 or (i < 2 and not LO <= n <= HI) or n < max(TAGS):
                return "bad_length_or_silent"
            if any(duplicate(v,w) for w in group[:i]):
                return "duplicate_in_controls"
    if duplicate(x[0][0], x[1][0]):
        return "duplicate_readers"
    return None


def plan(cases, bank, D, tok, limit):
    # For a speaker and a normalized text keep one recording, never a second take as evidence.
    by_text = defaultdict(list)
    for who in {v for d,_ in cases for v in d.voices}:
        for rec in bank[who]:
            if LO <= count_frames(rec.seconds) <= HI:
                by_text[(who,rec.key)].append(rec)
    rejected = Counter()
    available = []
    for doc, official in cases:
        voices = sorted(doc.voices)
        choices = [by_text[(v,doc.text)] for v in voices]
        if any(not v for v in choices):
            rejected["outside_frame_budget"] += 1
            continue
        records = [min(v,key=lambda r:digest(["O02-one-reading",r.line])) for v in choices]
        readers = [pieces(tok,rec) for rec in records]
        if not all(readers):
            rejected["unsupported_tokens_or_length"] += 1
            continue
        target = pair_targets(doc, official, D, readers)
        if target is None:
            rejected["no_exact_pair"] += 1
            continue
        pair, bodies = target
        available.append((pair != official, records, pair, bodies))
    available.sort(key=lambda x:x[0])
    hits = []
    blocked = {d.text for d,_ in cases}
    for alt, records, pair, bodies in available:
        if len(hits) == limit:
            break
        groups = []
        pending = set()
        for rec in records:
            group = donors(rec, bank[rec.voice], pair, blocked|pending)
            if not group:
                break
            groups.append(group)
            pending.update(r.key for r in group[1:])
        if len(groups) < 2:
            rejected["not_four_unique_donors"] += 1
            continue
        reason = audit_waves(groups)
        if reason:
            rejected[reason] += 1
            continue
        blocked.update(pending)
        hits.append((alt, groups, pair, bodies))
    signature = digest([(alt, [[r.line for r in g] for g in groups], pair, bodies)
                        for alt, groups, pair, bodies in hits])
    summary = dict(plan_sha=signature, O01_scripts=len(cases), exact_O01_available=sum(not a[0] for a in available),
                   alternative_only_available=sum(a[0] for a in available), selected=len(hits),
                   alternative_selected=sum(h[0] for h in hits), rejected=dict(rejected),
                   not_processed_after_budget=len(cases)-len(hits)-sum(rejected.values()))
    return hits, summary


def load_model():
    from qwen_asr import Qwen3ASRModel
    import flash_attn  # noqa: F401
    model = RELEASE/"model"
    metadata = read(RELEASE/"MODEL.json")
    check(metadata["adapter"] == "381d237960c159adf89d14a66a012520c09c6bd03122b70bceb0cf6efac062ec" and
          digest(metadata["model"]) == "1c7382032e51cd7e795d3009a67aa97cbf0dcfb9427a8973de60d9d183657a0f",
          "R02_receipt")
    check(not (model/"model.safetensors").exists() and
          all(sha(model/k)==v for k,v in metadata["model"].items()), "R02_hash")
    wrapper = Qwen3ASRModel.from_pretrained(str(model), dtype=torch.bfloat16, device_map="cuda:0",
                                            local_files_only=True, attn_implementation="flash_attention_2")
    wrapper.model.eval().requires_grad_(False)
    tower = wrapper.model.thinker.audio_tower
    for part in (tower, *(b.self_attn for b in tower.layers)):
        part.config._attn_implementation = "flash_attention_2"
    return wrapper, metadata["adapter"]


@dataclass
class Audio:
    prefix: list
    frames: torch.Tensor
    energy: np.ndarray


def energy_profile(y, frames):
    # 100 mel hops per second, 13 encoded frames: 12 x 8 hops and a 4-hop tail.
    k = np.arange(frames+1)
    edges = np.minimum(len(y), 160*(100*(k//13)+8*(k%13)))
    check(np.all(np.diff(edges)>0) and edges[-1]==len(y), "energy_edges")
    power = np.diff(np.r_[0.,np.cumsum(y.astype(np.float64)**2)][edges])/np.diff(edges)
    return {w: 10*np.log10(1e-10+np.convolve(power,np.ones(w)/w,"valid")) for w in TAGS}


def encode(wrapper, waves):
    prompt = wrapper._build_text_prompt("", "Tiantai")
    xs = [np.pad(x,(0,(-len(x))%160)) for x in waves]
    batch = wrapper.processor(text=[prompt]*len(xs), audio=xs, padding=True, truncation=False,
                              sampling_rate=16000, return_tensors="pt")
    prefixes = [i[m.bool()].tolist() for i,m in zip(batch["input_ids"],batch["attention_mask"])]
    mask = batch["feature_attention_mask"].bool()
    lens = mask.sum(-1).long()
    check(lens.tolist()==[len(x)//160 for x in xs], "no_truncation")
    flat = batch["input_features"].transpose(1,2)[mask].T.contiguous().to(device="cuda",dtype=torch.bfloat16)
    tower = wrapper.model.thinker.audio_tower
    feats = tower(flat, feature_lens=lens.cuda()).last_hidden_state
    counts = [p.count(151676) for p in prefixes]
    check(feats.ndim==2 and len(feats)==sum(counts) and
          counts==[count_frames(len(x)/16000) for x in waves], "feature_lengths")
    return [Audio(p, f, energy_profile(y, len(f))) for p,f,y in zip(prefixes,feats.split(counts),waves)]


def check_encoder(wrapper):
    a = np.sin(np.arange(32711)*.07).astype("float32")*.1
    b = np.cos(np.arange(53456)*.09).astype("float32")*.05
    x = encode(wrapper,[a,b])[0]
    y = encode(wrapper,[a,np.roll(b,1800)])[0]
    z = encode(wrapper,[a])[0]
    check(torch.equal(x.frames,y.frames) and x.prefix==z.prefix and
          F.cosine_similarity(x.frames.float(),z.frames.float(),dim=-1).mean().item()>.99,
          "packed_audio_isolation")


def variants(source, donors_audio, windows):
    """Return full-length audio embeddings for (donor, start, width), or None for clean."""
    baseline = source.frames
    out = baseline.unsqueeze(0).repeat(len(windows),1,1)
    for i,item in enumerate(windows):
        if item is None:
            continue
        donor, pos, width = item
        other = donors_audio[donor]
        j = int(np.argmin(np.abs(other.energy[width]-source.energy[width][pos])))
        out[i,pos:pos+width] = other.frames[j:j+width]
    return out


def nll(thinker, emb, target):
    # Standard unpadded 3-axis RoPE from the thinker. No KV reuse across interventions.
    mask = torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device)
    positions,_ = thinker.get_rope_index(mask)
    state = thinker.model(inputs_embeds=emb,attention_mask=mask,position_ids=positions,
                          use_cache=False,return_dict=True)[0]
    width = target.numel()
    embeddings = state[:,-width-1:-1].reshape(-1,state.shape[-1])
    y = target.repeat(len(emb))
    ll = []
    for i,chunk in enumerate(embeddings.split(256)):
        logits = thinker.lm_head(chunk)
        ll.append(F.cross_entropy(logits.float(),y[i*256:i*256+len(chunk)],reduction="none"))
    return torch.cat(ll).reshape(-1,width)


class Score:
    def __init__(self, thinker, source, others, body, batch, verify):
        self.thinker = thinker
        self.source, self.others = source, others
        self.batch, self.verify = batch, verify
        ids, regions = body
        self.regions = regions
        self.rows = 0
        all_ids = torch.tensor(source.prefix+ids, device=source.frames.device)
        self.target = all_ids[-len(ids):]
        self.pos = source.prefix.index(151676)
        check(source.prefix[-1]==151704 and source.prefix[self.pos:self.pos+len(source.frames)] ==
              [151676]*len(source.frames) and len(all_ids)<=160, "token_frame_alignment")
        self.seq = thinker.get_input_embeddings()(all_ids[None,:])
        self.calls = 0

    def raw(self, patches):
        x = self.seq.repeat(len(patches),1,1)
        x[:,self.pos:self.pos+len(self.source.frames)] = variants(self.source,self.others,patches)
        result = nll(self.thinker,x,self.target)
        if self.verify:
            # Native thinker's full logits on the clean sample verify shift and RoPE.
            check(patches[0] is None, "sanity_prefix")
            mask = torch.ones_like(x[:1,:,0],dtype=torch.long)
            logits = self.thinker(inputs_embeds=x[:1],attention_mask=mask,use_cache=False).logits
            k = len(self.target)
            test = F.cross_entropy(logits[0,-k-1:-1].float(),self.target,reduction="none")
            single = nll(self.thinker,x[:1],self.target)[0]
            check(torch.allclose(single,test,rtol=.005,atol=.04) and
                  torch.allclose(single,result[0],rtol=.06,atol=.30), "native_alignment")
            self.verify = False
        self.rows += len(patches)
        self.calls += 1
        return result

    def __call__(self, patches):
        scores = torch.cat([self.raw(patches[i:i+self.batch]) for i in range(0,len(patches),self.batch)])
        a = scores.float().cpu().numpy().astype(float)
        check(np.isfinite(a).all(), "finite_scores")
        return np.stack([a[:,r].mean(axis=1) for r in self.regions],axis=1)


def grid(n):
    check(LO <= n <= HI, "grid_bounds")
    out = []
    for width in TAGS:
        out.extend((i,width) for i in sorted(set(range(0,n-width+1,3))|{n-width}))
    return out


def adjacent(a,b):
    return max(a[0],b[0]) < min(a[0]+a[1], b[0]+b[1])


def comparable(src, best, proportion, rng):
    start, width = best
    curve = src.energy[width]
    pos = int(np.clip(round(len(src.frames)*proportion-width*.5),0,len(curve)-1))
    # Uniform draws within a +/-3 dB band. Include the selected location and
    # overlap to avoid an artificially weak random baseline. Fall back to nearest.
    dist = np.abs(curve-curve[start])
    pool = np.flatnonzero(dist<=3).tolist()
    if len(pool)<3:
        pool = np.argsort(dist, kind="stable")[:3].tolist()
    controls = rng.sample(pool,3)
    return [(start,width),(pos,width),*((k,width) for k in controls)]


def relative(arr, original):
    drop = arr-original
    return drop[...,:2]-drop[...,2:3]


def win(x):
    return .5 + .5*float(int(x>EPS)-int(x<-EPS))


def intervene(src, score, proportions, seed):
    rng = random.Random(seed)
    locs = grid(len(src.frames))
    search = score([None]+[(d,i,w) for d in (0,1) for i,w in locs])
    clean = search[0]
    discovery = relative(search[1:],clean).reshape(2,len(locs),2)
    top = np.argmax(discovery.mean(axis=0),axis=0)
    windows = [locs[j] for j in top]
    controls = [comparable(src,w,p,rng) for w,p in zip(windows,proportions)]
    held = score([(2,i,w) for ws in controls for i,w in ws])
    effects = relative(held,clean).reshape(2,5,2)
    check(len(score.regions)==3, "neutral_region")
    metrics = []
    stable = []
    for k,obs in enumerate(controls):
        hit,position = effects[k,:2,k]
        baseline = effects[k,2:,k].mean()
        independent = [locs[int(np.argmax(discovery[d,:,k]))] for d in (0,1)]
        consistently_positive = min(discovery[:,top[k],k])>EPS
        success = (consistently_positive and all(adjacent(peak,windows[k]) for peak in independent)
                   and hit>EPS and hit>baseline+EPS)
        stable.append(bool(success))
        i,w = obs[0]
        ed = src.energy[w]
        metrics.append(dict(loc=hit, prop=position, random=baseline, loc_prop=hit-position,
                            loc_random=hit-baseline, win_prop=win(hit-position), win_random=win(hit-baseline),
                            stable=float(success), clean=clean[k], frames=w, identical_prop=float(obs[0]==obs[1]),
                            random_dB=float(np.mean([abs(ed[j]-ed[i]) for j,_ in obs[2:]])),
                            prop_dB=float(abs(ed[obs[1][0]]-ed[i]))))
    a,b = windows
    order = .5 if adjacent(a,b) else float(a[0]<b[0])
    result = {k: float(np.mean([d[k] for d in metrics])) for k in metrics[0]}
    result.update(order=order if all(stable) else .5, ungated_order=order,
                  tie=float(not all(stable) or order==.5), overlap=float(order==.5),
                  both_stable=float(all(stable)))
    return result


def one_script(wrapper, case, batch, voice_idx, verify):
    alt, groups, pair, bodies = case
    readers = []
    for group,body in zip(groups,bodies):
        rec = group[0]
        clips = encode(wrapper,[wave(r) for r in group])
        props = [(rec.key.index(w)+len(w)/2)/len(rec.key) for w in pair]
        reader = dict(voice=voice_idx[rec.voice], seen=rec.seen, rows=0, batches=0,
                      mismatch_abs_ratio=abs(group[1].seconds/rec.seconds-1))
        for name,source in zip(("matched","mismatch"),clips[:2]):
            score = Score(wrapper.model.thinker,source,clips[2:],body,batch,verify)
            reader[name] = intervene(source,score,props,rec.line+17017)
            reader["rows"] += score.rows
            reader["batches"] += score.calls
            verify = False
        readers.append(reader)
    return dict(alternative=alt, readers=readers, multi_char=sum(len(w)>1 for w in pair))


MAIN = ("order", "win_prop", "win_random")
ALL = (*MAIN, "ungated_order", "loc_prop", "loc_random", "loc", "random", "prop", "clean",
       "stable", "both_stable", "tie", "overlap", "frames", "identical_prop", "random_dB", "prop_dB")


def paired(records, include=lambda r:True):
    x = []
    for doc in records:
        readers = [r for r in doc["readers"] if include(r)]
        if readers:
            x.append(np.mean([[[r[c][name] for name in ALL] for c in ("matched","mismatch")]
                              for r in readers],axis=0))
    return np.asarray(x,dtype=float)


def stats(records, include=lambda r:True, ci=False):
    x = paired(records,include)
    if not len(x):
        return dict(scripts=0)
    a,b = x[:,0,:], x[:,1,:]
    out = dict(scripts=len(x),readings=sum(include(r) for doc in records for r in doc["readers"]))
    for key,z in (("matched",a),("mismatch",b),("delta",a-b)):
        out[key] = {name:round(float(col.mean()),6) for name,col in zip(ALL if ci else MAIN,z.T)}
        if ci:
            # Same paired script draws for matched, mismatched and difference.
            rng = np.random.default_rng(120206)
            draws = rng.integers(len(z),size=(10000,len(z)))
            low,high = np.quantile(z[draws].mean(axis=1),[.025,.975],axis=0)
            out[key+"_95"] = {name:[round(float(l),6),round(float(h),6)]
                              for name,l,h in zip(ALL,low,high)}
    return out


def aggregate(records):
    if not records:
        return dict(gate=False, reasons=["empty"], scripts=0)
    readers = [r for doc in records for r in doc["readers"]]
    voices = sorted(set(r["voice"] for r in readers))
    main = stats(records,ci=True)
    original = stats([d for d in records if not d["alternative"]])
    supplemental = stats([d for d in records if d["alternative"]])
    by_voice = [stats(records,lambda r:r["voice"]==v) for v in voices]
    loo = [stats(records,lambda r:r["voice"]!=v) for v in voices]
    reasons = []
    if len(records) < 24:
        reasons.append("fewer_than_24_scripts")
    for key in MAIN:
        if main["matched_95"][key][0]<=.5:
            reasons.append("matched_not_above_chance_"+key)
        if main["delta_95"][key][0]<=0:
            reasons.append("not_above_mismatched_"+key)
        if any(not row["scripts"] or row["delta"][key]<=0 for row in loo):
            reasons.append("unstable_leave_one_reader_id_out_"+key)
    if main["delta_95"]["ungated_order"][0]<=0:
        reasons.append("ungated_order_not_above_mismatched")
    if any(main["matched_95"][k][0]<=0 for k in ("loc_prop","loc_random")):
        reasons.append("mean_attribution_not_above_position_or_energy")
    if len(voices)<2:
        reasons.append("no_reader_replication")
    if original["scripts"]>=12 and any(original["delta"][k]<=0 for k in MAIN):
        reasons.append("original_pair_direction")
    return dict(gate=not reasons,reasons=reasons,primary=main,original_pair=original,
                boundary_supplement=supplemental,
                two_multi_char=stats([d for d in records if d["multi_char"]==2]),
                seen_recording=stats(records,lambda r:r["seen"]),
                unseen_recording=stats(records,lambda r:not r["seen"]),
                reader_ids=len(voices),per_reader=by_voice,leave_one_reader_out=loo,
                mean_abs_mismatch_duration_ratio=np.mean([r["mismatch_abs_ratio"] for r in readers]).item(),
                accounting=dict(rows=sum(r["rows"] for r in readers),lm_batches=sum(r["batches"] for r in readers)),
                interpretation="Training intervention on 2 reader labels per normalized script. "
                "Intervals condition on the reader pool. They do not validate spoken word order, "
                "semantic equivalence, unseen-speaker behavior, or translation accuracy.")


@torch.inference_mode()
def run(args):
    import fcntl
    os.umask(0o077)
    check(1<=args.scripts<=48 and 1<=args.batch<=48, "bounded_budget")
    check(args.r02.resolve()==ROOT/"tt_asr_R01", "R02_project")
    dest = args.work
    check(dest.resolve().is_relative_to(ROOT) and not dest.is_symlink() and
          dest.name.startswith("R03_O02"), "work_directory")
    dest.mkdir(exist_ok=True,parents=True)
    lock = (dest/"job.lock").open("a+")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGUSR1,pause)
    signal.signal(signal.SIGTERM,pause)
    torch.set_num_threads(1)
    torch.manual_seed(1202)
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA_bf16")
    check(sha(Path(o.__file__))=="80aada8999697886c52d12d5b45d29aa8643c154c653257cb2e80d3317c127df",
          "O01_script_changed")
    upper = 4*args.scripts*(1+2*len(grid(HI))+10)
    report("start", max_LM_rows=upper, max_real_encodes=10*args.scripts)
    cases,bank,D = candidates(args.r02)
    model,adapter = load_model()
    check_encoder(model)
    hits,selection = plan(cases,bank,D,model.processor.tokenizer,args.scripts)
    voices = sorted(set(g[0].voice for _,groups,_,_ in hits for g in groups))
    idx = {v:i for i,v in enumerate(voices)}
    del cases,bank,D
    config = dict(schema=SCHEMA, O02_sha=sha(Path(__file__)), O01_sha=sha(Path(o.__file__)),
                  train=o.TRAIN_SHA, allow=o.ALLOW_SHA, R02=adapter, batch=args.batch, max_scripts=args.scripts,
                  max_LM_rows=upper, windows=list(TAGS), stride=3, min_frames=LO, max_frames=HI, eps=EPS,
                  bootstrap_draws=10000, bootstrap_seed=120206, population=selection,
                  mismatch="closest disjoint same-ID script, duration ratio 0.8–1.25",
                  controls="three additional disjoint same-ID scripts without either term, no control script reuse",
                  gate="CI lower matched > 0.5 and matched-mismatch > 0 on order and both win rates, "
                  "raw order difference and both mean held-out advantages positive at lower bound, "
                  "positive leave-one-ID-out and original-pair direction, >=24 normalized scripts",
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    report("selected",**selection,reader_ids=len(voices))
    conf = dest/"config.json"
    checkpoint = dest/"resume.private.json"
    if conf.exists():
        check(read(conf)==config,"resume_configuration_changed")
    else:
        check(not checkpoint.exists(),"orphan_checkpoint")
        save(conf,config)
    state = read(checkpoint) if checkpoint.exists() else dict(config=digest(config),records=[],elapsed=0.)
    check(state["config"]==digest(config) and len(state["records"])<=len(hits),"checkpoint")
    records = state["records"]
    previous_s = state["elapsed"]
    begin = len(records)
    t0 = time.monotonic()
    for i in range(begin,len(hits)):
        if PAUSE or (dest/"PAUSE").exists():
            save(dest/"progress.json",report("paused",completed=len(records),target=len(hits)))
            return
        records.append(one_script(model,hits[i],args.batch,idx,i==begin))
        elapsed = time.monotonic()-t0
        state["elapsed"] = previous_s+elapsed
        save(checkpoint,state)
        rows = sum(r["rows"] for d in records[begin:] for r in d["readers"])
        save(dest/"progress.json",report("running",completed=len(records),target=len(hits),
             session_rows=rows,rows_per_s=round(rows/elapsed,2),
             eta_s=round(elapsed*(len(hits)-i-1)/(i+1-begin)),
             peak_MiB=round(torch.cuda.max_memory_allocated()/2**20)))
    out = aggregate(records)
    check(out.get("accounting",{}).get("rows",0)<=upper,"over_budget")
    out.update(config=config,estimate_compute_s=round(state["elapsed"],2),
               session_s=round(time.monotonic()-START,2),peak_MiB=round(torch.cuda.max_memory_allocated()/2**20))
    save(dest/"support.json",out)
    save(dest/"progress.json",report("finished",completed=len(records),target=len(hits),
                                     gate=out["gate"], reasons=out["reasons"]))


@torch.inference_mode()
def selfcheck():
    from types import SimpleNamespace
    torch.set_num_threads(1)
    torch.manual_seed(1202)
    check(len(grid(HI))==max(len(grid(n)) for n in range(LO,HI+1)),"upper_bound")
    def rec(i,key="甲乙商店丙丁花朵戊己",voice=1):
        return Recording(i,voice,Path("."),key,key,3.,True)
    class Tok:
        def encode(self,s,**kw):
            return [1]+[ord(c) for c in s[4:]]
        def decode(self,ids,**kw):
            return "".join("甲乙商店" if i==1 else chr(i) for i in ids)
    # A byte/token that spans the word and its neighbors must never be assigned to it.
    body = pieces(Tok(),rec(2))
    check(body[1]("商店") is None and body[1]("花朵")==[3,4], "boundary")
    pool = [rec(i,k) for i,k in enumerate(["别的","花朵","别的","别处","海上","河边","保留","月亮"])]
    group = donors(rec(22),pool,("花朵","商店"),{"保留"})
    check(len(group)==5 and len({r.key for r in group})==5 and
          all(r.key not in {"花朵","保留"} for r in group[1:]), "distinct_controls")
    rng = np.random.default_rng(334)
    x = rng.normal(size=36377)
    check(duplicate(x,-1.4*np.pad(x,(330,0))) and not duplicate(x,rng.normal(size=40000)),
          "wave_duplicate")
    src = Audio([151676]*39+[151704],torch.zeros((39,6)),energy_profile(np.ones(48000),39))
    other = Audio(src.prefix,torch.ones_like(src.frames),src.energy)
    out = variants(src,[other],[None,(0,9,4)])
    check(not out[0].any() and out[1].sum()==24 and not src.frames.any(), "fixed_length")
    class Thinker:
        def __init__(self):
            self.lm_head = torch.nn.Linear(6,21)
        def get_rope_index(self,mask):
            return mask,None
        def get_input_embeddings(self):
            return lambda ids: (ids[:,:,None]%7).float().expand(-1,-1,6)
        def model(self,inputs_embeds,**kw):
            return (torch.cumsum(inputs_embeds,1),)
        def __call__(self,inputs_embeds,**kw):
            return SimpleNamespace(logits=self.lm_head(self.model(inputs_embeds)[0]))
    fn = Score(Thinker(),src,[other]*3,([1,2,3,4],([0],[1],[2,3])),4,True)
    check(fn([None,(0,9,4)]).shape==(2,3), "nll_native")
    class Synthetic:
        regions = [[0],[1],[2]]
        def __init__(self,order=True):
            self.order = order
        def __call__(self,patches):
            def effect(p):
                if p is None:
                    return [0.,0.,0.]
                _,i,w = p
                a,b = (6,27) if self.order else (27,6)
                return [float(i==a and w==4)+.2,float(i==b and w==4)+.2,.2]
            return np.array([effect(p) for p in patches])
    m = intervene(src,Synthetic(),(.40,.60),123)
    w = intervene(src,Synthetic(False),(.40,.60),123)
    check(m["order"]==1 and w["order"]==0 and m["win_prop"]==1 and m["loc"]==1,
          "held_out_order")
    def item(voice,wrong):
        return dict(voice=voice,seen=True,rows=10,batches=1,mismatch_abs_ratio=.01,matched=m,mismatch=wrong)
    def scripts(wrong):
        return [dict(alternative=False,multi_char=2,readers=[item(v,wrong) for v in (1,2)])]*24
    check(not aggregate(scripts(m))["gate"], "position_only_rejected")
    check(not aggregate(scripts(w))["gate"], "high_mismatch_attribution_rejected")
    null = {key:(.5 if key in ("order","ungated_order","win_prop","win_random") else 0.) for key in m}
    check(aggregate(scripts(null))["gate"], "synthetic_signal_gate")
    check(not aggregate(scripts(null)[:12])["gate"],"too_few")
    report("synthetic_pass", max_rows_48=48*4*(1+2*len(grid(HI))+10))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selfcheck",action="store_true")
    p.add_argument("--scripts",type=int,default=48)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--work",type=Path,default=Path("runs/R03_O02"))
    p.add_argument("--r02",type=Path,default=ROOT/"tt_asr_R01")
    args = p.parse_args()
    return selfcheck() if args.selfcheck else run(args)


if __name__ == "__main__":
    main()
