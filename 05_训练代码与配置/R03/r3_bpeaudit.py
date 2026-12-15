"""B01. CPU-only train-internal BPE intervention support audit. No waveform or model.
No arguments for other corpora or input paths. --selfcheck uses synthetic bytes only.
This script does not create a lexicon or save any individual data.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import unicodedata

ROOT = Path('/root/autodl-tmp')
JOB = ROOT/'tt_asr_R01'
BASE = ROOT/'Qwen3-ASR-1.7B'
DATA = ROOT/'tiantai_ready_1214'
TRAIN_SHA = 'f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b'
ALLOW_SHA = '97b52e82d7115cf6f258309c6d1c9f3bd7ac49bf5f3a5cf6bd1e612ab5e4842e'
TAG = 'language Tiantai<asr_text>'
LONG = ('magic', 'scene')
SHORT = LONG + ('yubao_sentence',)
SEED = 73061
MAX_ROWS = 6144
MAX_REPEAT = 8
BOUND = 151643
HAN = re.compile(r'[\u4e00-\u9fff]+')
MINIMUM = dict(paired_rows=3840, reserved_adv=48, yubao_adv=12, first_adv=12,
               absent_adv=8, net_types=8)
START = time.monotonic()


class AuditError(ValueError):
    pass


def check(ok, code):
    if not ok:
        raise AuditError(code)


def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, allow_nan=False,
                                     sort_keys=True).encode('utf8')).hexdigest()


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def log(stage, **counts):
    print('[B01]', stage, round(time.monotonic()-START, 2),
          json.dumps(counts, sort_keys=True), flush=True)


def norm(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text.casefold()) if c.isalnum())


def reserved(key):
    # Exclude matching entire scripts across ALL sources in a future reset run.
    return (1 <= len(key) <= 5 and HAN.fullmatch(key) is not None and
            int.from_bytes(hashlib.sha256(('B01-query-v1|' + key).encode()).digest()[:4], 'big') % 5 == 0)


def byte_decoder():
    # GPT2/Qwen ByteLevel alphabet. Individual symbols need not span complete UTF-8 code points.
    regular = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    inverse = {chr(x): x for x in regular}
    for x in range(256):
        if x not in regular:
            inverse[chr(len(inverse) - len(regular) + 256)] = x
    check(len(inverse) == 256, 'byte_alphabet')
    return inverse


class Codec:
    def __init__(self, token):
        self.token = token
        self.fast = token.backend_tokenizer
        self.decoder = byte_decoder()
        self.fast.no_padding()
        self.fast.no_truncation()

    @lru_cache(maxsize=131072)
    def encode(self, text):
        return tuple(self.fast.encode(text, add_special_tokens=False).ids)

    @lru_cache(maxsize=65536)
    def raw(self, idx):
        if not 0 <= idx < BOUND:
            return None
        s = self.fast.id_to_token(idx)
        if not s or any(c not in self.decoder for c in s):
            return None
        return bytes(self.decoder[c] for c in s)

    def decoded(self, ids):
        return self.fast.decode(list(ids), skip_special_tokens=False)


def grid(codec, text, ids):
    """Map byte offsets to complete token boundaries. No use of decoded partial tokens."""
    offsets = {0: 0}
    start = 0
    raw = text.encode()
    for pos, idx in enumerate(ids):
        p = codec.raw(idx)
        if not p or not raw.startswith(p, start):
            return None
        start += len(p)
        offsets[start] = pos + 1
    if start != len(raw) or codec.decoded(ids) != text:
        return None
    return offsets


def charbytes(text):
    out = [0]
    for c in text:
        out.append(out[-1] + len(c.encode()))
    return out


def spans(text):
    # Raw contiguous script only. Never match over punctuation removed by normalization.
    for m in HAN.finditer(text):
        for i in range(m.start(), m.end()):
            for j in range(i+1, min(i+3, m.end())+1):
                yield i, j, text[i:j]


def candidates(codec, text, ids, boundaries, stats):
    """Only split ONE independently decodable Han token. The prefix and suffix must be untouched.
    Alternative tokenizations are additive labels of the same text, never audio cuts.
    """
    cp = charbytes(text)
    inverses = {a: i for i, a in enumerate(cp)}
    token_bytes = list(boundaries)
    opts = []
    for k, (p, r) in enumerate(zip(token_bytes, token_bytes[1:])):
        if p not in inverses or r not in inverses:
            stats['byte_fragment_token'] += 1
            continue
        i, h = inverses[p], inverses[r]
        word = text[i:h]
        if not (2 <= len(word) <= 6 and HAN.fullmatch(word)):
            continue
        stats['compound_token'] += 1
        for split in range(i+1, min(i+3, h-1)+1):
            left, right = text[i:split], text[split:h]
            u, v = codec.encode(left), codec.encode(right)
            replacement = u + v
            if not u or not v or not 2 <= len(replacement) <= 3:
                stats['expansion_outside_budget'] += 1
                continue
            inner = grid(codec, word, replacement)
            if (inner is None or len(left.encode()) not in inner or
                    not set(inner) <= set(charbytes(word))):
                stats['split_byte_blocked'] += 1
                continue
            if codec.encode(text[:i]) != ids[:k]:
                stats['prefix_changed'] += 1
                continue
            if not (ids[k] != u[0] and codec.encode(text[:split]) == ids[:k] + u):
                stats['prefix_changed'] += 1
                continue
            # No re-encoding of the rest. The preceding prefix sees exactly the old IDs.
            other = ids[:k] + replacement + ids[k+1:]
            if grid(codec, text, other) is None:
                stats['decode_rejected'] += 1
                continue
            opts.append((k, left, replacement))
    return opts


def edited(ids, option):
    k, _, replacement = option
    return ids[:k] + replacement + ids[k+1:]


def freeze(codec, long_rows, max_rows=MAX_ROWS, max_repeat=MAX_REPEAT):
    """The pool and controls are determined by long texts only. Uniform random order over scripts."""
    rows = sorted(long_rows)
    random.Random(SEED).shuffle(rows)
    representatives = {}
    for i in rows:
        key = norm(long_rows[i])
        if 8 <= len(key) <= 50:
            representatives.setdefault(key, i)
    stats = Counter()
    eligible = []
    occur = Counter()
    natural = Counter()
    for i in representatives.values():
        text = long_rows[i]
        ids = codec.encode(text)
        offsets = grid(codec, text, ids)
        if offsets is None:
            stats['canonical_rejected'] += 1
            continue
        eligible.append(i)
        cp = charbytes(text)
        forms, matched = set(), set()
        for a, b, q in spans(text):
            forms.add(q)
            s = offsets.get(cp[a])
            t = offsets.get(cp[b])
            if s is not None and t is not None and ids[s:t] == codec.encode(q):
                matched.add(q)
        occur.update(forms)
        natural.update(matched)
    rng = random.Random(SEED + 1)
    plan = {}
    used = Counter()
    for i in eligible:
        stats['paired_search_rows'] += 1
        text = long_rows[i]
        ids = codec.encode(text)
        opts = candidates(codec, text, ids, grid(codec, text, ids), stats)
        if len(opts) < 2:
            continue
        stats['multi_option_rows'] += 1
        # Priority goes to fragments repeatedly visible in long texts but mostly
        # absorbed by BPE. Never consult a short answer, held set, or model output.
        options = [v for v in opts if occur[v[1]] >= 2 and natural[v[1]] * 2 <= occur[v[1]]
                   and used[v[1]] < max_repeat]
        rng.shuffle(options)
        options.sort(key=lambda v: (used[v[1]], natural[v[1]] / occur[v[1]]))
        for c in options:
            alternatives = [d for d in opts if d[0] != c[0] and d[1] != c[1] and len(d[2]) == len(c[2])]
            if not alternatives:
                continue
            # Prefer a comparable prefix length without choosing the same original token.
            distance = min(abs(d[0]-c[0]) for d in alternatives)
            d = rng.choice([d for d in alternatives if abs(d[0]-c[0]) <= distance + 2])
            check(edited(ids, c) != edited(ids, d), 'same_intervention')
            plan[i] = (c, d)
            used[c[1]] += 1
            break
        if len(plan) == max_rows:
            break
    stats.update(dict(long_rows=len(rows), long_distinct=len(representatives), long_usable=len(eligible),
                      paired_rows=len(plan), target_fragments=len(used),
                      control_fragments=len(set(d[1] for c, d in plan.values())),
                      added_tokens=sum(len(c[2])-1 for c, d in plan.values()),
                      different_width=sum(len(c[1]) != len(d[1]) for c, d in plan.values()),
                      c_at_start=sum(c[0]==0 for c,d in plan.values()),
                      d_at_start=sum(d[0]==0 for c,d in plan.values())))
    return plan, eligible, dict(stats)


def queries(codec, rows):
    # Called only AFTER the two training interventions have been frozen.
    groups = defaultdict(set)
    excluded = []
    for i, (source, text) in rows.items():
        q = norm(text)
        if reserved(q):
            excluded.append(i)
        if source not in SHORT or not (1 <= len(q) <= 5 and HAN.fullmatch(q)):
            continue
        groups['short'].add(q)
        if reserved(q):
            groups['reserved_short'].add(q)
        u = codec.encode(q)
        v = codec.encode(text)
        bounds = grid(codec, q, u)
        if not (text.startswith(q) and u and v[:len(u)] == u and
                bounds is not None and grid(codec, text, v) is not None):
            groups['raw_prefix_or_bytes_differ'].add(q)
            continue
        if not set(bounds) <= set(charbytes(q)):
            groups['fragmented_target'].add(q)
            continue
        if len(q) > 3:
            continue
        groups['eligible'].add(q)
        if reserved(q):
            groups['reserved'].add(q)
            groups['reserved_' + source].add(q)
            groups['reserved_width_' + str(len(q))].add(q)
    return groups, excluded


def inspect(codec, rows, plan, groups, excluded):
    """Count distinct edited documents per short answer. No phrase leaves this function."""
    keys = {q: codec.encode(q) for q in groups['eligible']}
    details = {q: Counter() for q in keys}
    blocked = set(excluded)
    check(not blocked.intersection(plan), 'reserved_fit')
    rejected = 0
    for i, (src, text) in rows.items():
        if i in blocked:
            continue
        hits = [(a, b, q) for a, b, q in spans(text) if q in keys]
        if not hits:
            continue
        ids = codec.encode(text)
        offsets = grid(codec, text, ids)
        if offsets is None:
            rejected += 1
            continue
        cp = charbytes(text)
        variants = {}
        if i in plan:
            for tag, opt in zip(('c', 'd'), plan[i]):
                alt = edited(ids, opt)
                grid2 = grid(codec, text, alt)
                check(grid2 is not None, 'variant_bytes')
                variants[tag] = (alt, grid2)
        flags = defaultdict(set)
        for a, b, q in hits:
            s, t = cp[a], cp[b]
            key = keys[q]
            left = offsets.get(s)
            right = offsets.get(t)
            f = flags[q]
            f.add('surface')
            if a == 0:
                f.add('sentence_start')
            same = (left is not None and right is not None and ids[left:right] == key)
            if same:
                f.add('native_path')
            if left is None:
                f.add('left_crossed')
                continue
            if ids[:left] != codec.encode(text[:a]):
                f.add('left_retokenized')
                continue
            f.add('stable_left')
            if same:
                f.add('stable_full')
                if a == 0:
                    f.add('stable_initial')
            first = ids[left] == key[0]
            if first:
                f.add('first_hit')
            if not same:
                f.add('later_gap' if first else 'first_gap')
            for tag, (seq, m) in variants.items():
                begin, end = m.get(s), m.get(t)
                restored = begin is not None and end is not None and seq[begin:end] == key
                if same and not restored:
                    f.add(tag + '_path_lost')
                if begin != left or seq[:left] != ids[:left]:
                    if restored and not same:
                        f.add(tag + '_changed_prefix_gain')
                    continue
                if restored and not same:
                    f.add(tag + '_gain')
                    f.add(tag + ('_later' if first else '_first'))
                    if a == 0:
                        f.add(tag + '_initial')
        for q, current in flags.items():
            details[q].update(current)
    def report(group):
        total = Counter()
        for q in group:
            c = details[q]
            total.update(c.keys())
            if c['c_gain'] > c['d_gain']:
                total['c_adv'] += 1
                if not c['native_path']:
                    total['absent_adv'] += 1
                if not c['stable_initial']:
                    total['no_initial_native_adv'] += 1
            elif c['d_gain'] > c['c_gain']:
                total['d_adv'] += 1
            if c['c_first'] > c['d_first']:
                total['first_adv'] += 1
            if c['d_first'] > c['c_first']:
                total['d_first_adv'] += 1
            if c['stable_left'] and not c['stable_full']:
                total['stable_only_missing'] += 1
            if c['surface'] and not c['stable_left']:
                total['no_stable_left'] += 1
        total['types'] = len(group)
        return dict(total)
    tables = {g: report(groups[g]) for g in ('eligible', 'reserved', 'reserved_magic', 'reserved_scene',
                'reserved_yubao_sentence', 'reserved_width_1', 'reserved_width_2', 'reserved_width_3')}
    r = Counter(tables['reserved'])
    measured = dict(paired_rows=len(plan), reserved_adv=r['c_adv'],
                    yubao_adv=tables['reserved_yubao_sentence'].get('c_adv', 0),
                    first_adv=r['first_adv'], absent_adv=r['absent_adv'],
                    net_types=r['c_adv']-r['d_adv'])
    reasons = [k for k,v in MINIMUM.items() if measured[k] < v]
    return dict(coverage=tables, measured=measured, minimum=MINIMUM, stop_reasons=reasons,
                intervention_supported=not reasons, context_roundtrip_excluded=rejected)


def read_train():
    manifest = DATA/'train.jsonl'
    permit = JOB/'runs/R02_audit/train.ids'
    check(permit.resolve(strict=True) == permit and manifest.resolve(strict=True) == manifest, 'input_path')
    ids = [int(t) for t in permit.read_text(encoding='utf8').split()]
    check(len(ids)==125609 and ids==sorted(set(ids)) and digest(ids)==ALLOW_SHA, 'allowlist')
    take = set(ids)
    rows = {}
    h = hashlib.sha256()
    with manifest.open('rb') as f:
        for i, raw in enumerate(f, 1):
            h.update(raw)
            if i not in take:
                continue
            z = json.loads(raw)
            label = z['text']
            check(label.startswith(TAG) and label.count('<asr_text>') == 1 and
                  '<|' not in label and label[len(TAG):].strip(), 'label')
            parts = Path(z['audio']).relative_to(DATA/'audio').parts
            check('..' not in parts and len(parts) >= 2, 'audio_path')
            sources = set(parts[:-1]) & set(SHORT)
            check(len(sources) <= 1, 'source')
            rows[i] = (sources.pop() if sources else 'other', label[len(TAG):])
    check(i==129270 and set(rows)==take and h.hexdigest()==TRAIN_SHA, 'train_manifest')
    counts = Counter(src for src,t in rows.values())
    check([counts[k] for k in SHORT] == [87391,2240,1919], 'source_counts')
    return rows


def run():
    # Only these fixed locations are permitted. No manifest, path or text is echoed.
    check(Path.cwd().resolve()==JOB and BASE.resolve()==BASE, 'working_root')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false', CUDA_VISIBLE_DEVICES='', USE_TORCH='0')
    import transformers
    import tokenizers
    import resource
    from transformers import Qwen2TokenizerFast
    dest = JOB/'runs/R03_B01'
    check(dest.resolve()==dest, 'output_path')
    rows = read_train()
    log('authorized', count=len(rows))
    token = Qwen2TokenizerFast.from_pretrained(str(BASE), local_files_only=True)
    check(token.convert_tokens_to_ids('<|im_end|>')==151645 and
          token.convert_tokens_to_ids('<|endoftext|>')==151643, 'special_ids')
    hashes = {n:sha(BASE/n) for n in ('tokenizer.json','tokenizer_config.json','vocab.json','merges.txt',
                                      'added_tokens.json','special_tokens_map.json') if (BASE/n).is_file()}
    check('tokenizer.json' in hashes or {'vocab.json','merges.txt'} <= set(hashes), 'tokenizer_files')
    codec = Codec(token)
    long_rows = {i:text for i,(k,text) in rows.items() if k in LONG and 8<=len(norm(text))<=50}
    plan, eligible, stats = freeze(codec, long_rows)
    for i in eligible[::131]:
        text = long_rows[i]
        check(tuple(token.encode(text, add_special_tokens=False)) == codec.encode(text), 'tokenizer_parity')
    pinned = digest(sorted(plan.items()))
    log('intervention_frozen', paired_rows=len(plan), eligible=len(eligible))
    groups, excluded = queries(codec, rows)
    summary = inspect(codec, rows, plan, groups, excluded)
    check(pinned==digest(sorted(plan.items())), 'plan_mutation')
    summary.update(schema='B01_v1', train_sha256=TRAIN_SHA, allow_sha256=ALLOW_SHA,
                   tokenizer_sha256=digest(hashes), tokenizer_files=hashes, script_sha256=sha(__file__),
                   tokenizer_version=tokenizers.__version__, transformers_version=transformers.__version__,
                   seed=SEED, max_rows=MAX_ROWS, max_repeat=MAX_REPEAT, schedule_sha256=pinned,
                   reserved_sha256=digest(sorted(excluded)), reserved_recordings=len(excluded),
                   short_type_counts={k:len(s) for k,s in sorted(groups.items())}, plan=stats,
                   seconds=round(time.monotonic()-START,3),
                   peak_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1))
    dest.mkdir(mode=0o700, exist_ok=True)
    out = dest/'support.json'
    temp = dest/'.support.tmp'
    with temp.open('x',encoding='utf8') as f:
        json.dump(summary,f,ensure_ascii=True,sort_keys=True,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    try:
        if out.exists():
            check(not out.is_symlink() and out.is_file(), 'output_type')
            previous = json.loads(out.read_text(encoding='utf8'))
            core = lambda obj:{k:v for k,v in obj.items() if k not in ('seconds','peak_MiB')}
            check(core(previous)==core(summary), 'prior_summary_differs')
        else:
            os.link(temp,out)
    finally:
        temp.unlink()
    log('done', supported=summary['intervention_supported'], measured=summary['measured'],
        stop_reasons=summary['stop_reasons'])


def selfcheck():
    class Fake:
        """Greedy synthetic vocabulary, including a character formed from two byte fragments."""
        def __init__(self):
            raw = ['甲乙', '丁戊', '异形', '甲乙丙'] + list('甲乙丙丁戊己庚辛壬癸开头形，。')
            self.v = [q.encode() for q in raw] + ['异'.encode()[:2], '异'.encode()[2:]]
            self.dy = {t:k for k,t in enumerate(self.v)}
            self.prefix_bug = False
            self.inv = {v:k for k,v in byte_decoder().items()}
            self.backend_tokenizer = self
        def no_padding(self): pass
        def no_truncation(self): pass
        def encode(self, text, add_special_tokens=False):
            left = text.encode()
            ids = []
            if self.prefix_bug and text=='甲乙丙':
                ids = [3]
                left = b''
            while left:
                k = next(j for j, v in enumerate(self.v) if j != 3 and left.startswith(v))
                ids.append(k)
                left = left[len(self.v[k]):]
            from types import SimpleNamespace
            return SimpleNamespace(ids=ids)
        def id_to_token(self, idx):
            return ''.join(self.inv[b] for b in self.v[idx])
        def decode(self, ids, skip_special_tokens):
            return b''.join(self.v[i] for i in ids).decode('utf8')

    check(len(byte_decoder())==256 and set(byte_decoder().values())==set(range(256)), 'byte_map')
    codec = Codec(Fake())
    text = '甲乙丙丁戊己庚辛壬癸'
    ids = codec.encode(text)
    base = grid(codec, text, ids)
    opts = candidates(codec, text, ids, base, Counter())
    check(len(opts)==2 and [z[1] for z in opts]==['甲','丁'], 'candidates')
    for c in opts:
        variant = edited(ids,c)
        check(grid(codec,text,variant) and codec.decoded(variant)==text and
              variant[:c[0]]==ids[:c[0]] and len(variant)==len(ids)+1, 'changed_text')
    check(grid(codec,text,(BOUND,)) is None, 'forbidden_token')
    broken = Codec(Fake())
    broken.token.prefix_bug = True
    stats = Counter()
    check(len(candidates(broken, text, ids, base, stats))==1 and stats['prefix_changed']==1,
          'prefix_sensitivity')
    s = '异形'
    stat = Counter()
    q = codec.encode(s)
    check(not candidates(codec,s,q,grid(codec,s,q),stat) and stat['split_byte_blocked']==1,
          'interior_utf8')
    check(grid(codec,'异',codec.encode('异')) and len(codec.encode('异'))==2, 'byte_fragment')
    data = {1:text, 2:'开头'+text, 3:text+'。'}
    plan, _, row = freeze(codec, data)
    check(len(plan)==2 and row['long_distinct']==2, 'distinct')
    check(freeze(codec,dict(reversed(list(data.items()))))[0]==plan,'seed')
    groups = defaultdict(set)
    groups['eligible'] = groups['reserved'] = {'甲','乙','丙丁','丁'}
    test = inspect(codec,{1:('magic',text)}, {1:(opts[0],opts[1])}, groups, [])
    t = test['coverage']['reserved']
    check(t['left_crossed']==1 and t['first_gap']==2 and t['later_gap']==1 and
          t['c_first']==1 and t['d_later']==1 and t['c_initial']==1, 'causal_counts')
    check(not test['intervention_supported'], 'tiny_pass')
    key = next(chr(i) for i in range(0x4e00,0x4f00) if reserved(chr(i)))
    check(reserved(norm(key + '。')) and not reserved(key*8), 'reserve')
    alt = {1:('yubao_sentence','异'),2:('scene','甲。'),3:('magic','乙，丙')}
    q, _ = queries(codec,alt)
    check('异' in q['fragmented_target'] and '甲' in q['eligible'] and '乙丙' not in q['eligible'],
          'query_suffix')
    check('甲' not in json.dumps(test, ensure_ascii=False), 'sensitive_output')
    try:
        inspect(codec,{1:('magic',text)},plan,groups,[1])
    except AuditError as e:
        check(str(e)=='reserved_fit','reserve_reason')
    else:
        raise AuditError('leak_guard')
    print('[B01 PASS] byte boundaries, exact text, causal prefix, paired controls, isolation, redaction')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--selfcheck', action='store_true')
    opts = parser.parse_args()
    os.umask(0o077)
    if opts.selfcheck:
        selfcheck()
    else:
        try:
            run()
        except Exception as exc:
            print('[B01 FAILED]', type(exc).__name__,
                  str(exc) if type(exc) is AuditError else 'check_stage', file=sys.stderr, flush=True)
            raise SystemExit(2)
