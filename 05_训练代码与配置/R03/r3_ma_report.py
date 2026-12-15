"""Read-only MA01 aggregate audit. Run with python -B r3_ma_report.py."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
DIGEST = 'c2f15becf2e1cb2c389f42211da79ec9b2318f7ec5375318c5195900b4916dfc'
TAGS = ('new', 'vcontrol', 'bcontrol', 'r02')
LONG = ('plain', 'pause', 'twice')
RATE = 16000
KEY = {'present': 'P', 'uncertain': 'U', 'possible_loss': 'L',
       'short_exact': 'E', 'short_unresolved': 'S'}
GAP = round(.08 * RATE)


def check(value, name):
    if not value:
        raise ValueError(name)


def order(items):
    c = Counter(items)
    check(c.keys() <= KEY.keys(), 'unhandled label')
    return '/'.join(str(c[k]) for k in KEY)


def sample(s):
    return round(s * RATE)


def geometry(plan, key, sizes):
    """Reconstruct all sample positions from the single-request timings."""
    offsets, groups = [], defaultdict(list)
    stream = plan['stream'][key]
    cuts = [(sample(a), sample(b)) for a, b, _ in stream['cuts']]
    check(cuts[0][0] == 0 and all(x[1] == y[0] for x, y in zip(cuts, cuts[1:])), 'cuts')
    pos = 0
    for i, size in enumerate(sizes):
        if i:
            pos += GAP
        offsets.append((i, 0, pos, pos + size))
        pos += size
        if i in plan['targets'] and key != 'plain':
            pos += GAP
            if key == 'twice':
                offsets.append((i, 1, pos, pos + size))
            pos += size
    check(pos == cuts[-1][1] == sample(stream['seconds']), 'stream length')
    check([[i, c] for i, c, _, _ in offsets] == stream['positions'], 'positions')
    for j, (i, copy, a, b) in enumerate(offsets):
        gap = min((0 if a < x < b else min(abs(a-x), abs(b-x))) for _, x in cuts[:-1])
        cross = any(a < x < b for _, x in cuts[:-1])
        zone = 'cross' if cross else 'near' if gap <= RATE / 2 else 'away'
        check(zone == stream['zone'][j], 'zone')
        groups[zone].append(j)
        groups['all'].append(j)
        if i in plan['targets']:
            groups['second' if copy else 'before_slot'].append(j)
        if i-1 in plan['targets']:
            groups['after_slot'].append(j)
        if i in (0, len(sizes)-1):
            groups['ends'].append(j)
    print(key, 'units, start and end seconds, copy marked +')
    print(' '.join(f'{i:02}{"+" if c else ""}={a/RATE:.3f}-{b/RATE:.3f}' for i,c,a,b in offsets))
    return groups


def audit_content(report, basis, plan, geom, common, comparison, short):
    part = report['content'][basis]
    solo = report['content']['solo_ref']
    ref = basis == 'ref'
    sources = defaultdict(list)
    first = {}
    for key in LONG:
        stream = part['stream'][key]
        pos = plan['stream'][key]['positions']
        labels = stream['labels']
        check(len(labels) == len(pos), 'label length')
        groups = {g: dict(Counter(labels[j] for j in js)) for g, js in geom[key].items()}
        check(groups == stream['groups'], 'group mismatch')
        first[key] = f = [v for v, (_, copy) in zip(labels, pos) if not copy]
        check(f == stream['first_occurrence'], 'first occurrence')
        print(basis, key, 'all', order(labels), 'first', order(f),
              'loss', [i for i, v in enumerate(f) if KEY[v] == 'L'],
              'post', ''.join(KEY[f[i+1]] for i in plan['targets']),
              'tail', ''.join(KEY[x] for x in f[-8:]), 'short audio', ''.join(KEY[f[i]] for i in short))
        if ref:
            shared = Counter(v for v, (i, _) in zip(labels, pos) if i in common)
            check(dict(shared) == comparison[key][report['tag']], 'common')
            print('retained from solo', order(v for i, v in enumerate(f) if KEY[solo[i]] == 'P'),
                  'newly supported', [i for i,v in enumerate(f) if KEY[solo[i]] != 'P' and KEY[v] == 'P'],
                  'cross/near/away', [order(labels[j] for j in geom[key].get(g, ()))
                                      for g in ('cross', 'near', 'away')])
        for i in plan['targets']:
            r = stream['repeats'][str(i)]
            n = sum(1 for j, _ in pos if i == j)
            kept = sum(1 for (j, _), v in zip(pos, labels) if i == j and KEY[v] == 'P')
            check(n == r['expected'] and kept == r['supported'] and r['usable'], 'repeat count')
            check(r['both'] == (kept == 2 and r['count_capped'] >= 2), 'repeat support')
            sources[i].append((r['count_capped'], kept))
    cases = []
    for i, ((p, a), (z, b), (t, c)) in sources.items():
        if max(p, z) >= 2:
            result = 'cue_repeated_in_control'
        elif not (a and b):
            result = 'not_stable_when_single'
        elif t >= 2 and c == 2:
            result = 'both_supported'
        else:
            raise ValueError('new repeat outcome in locked receipt')
        cases.append(dict(unit=i, outcome=result))
        print(i, 'cue/support pairs', sources[i], result)
    check(cases == part['repeat_cases'] and Counter(c['outcome'] for c in cases) == part['repeats'], 'repeat')
    def paired(left, right, indices):
        return dict(Counter(left[i] + '>' + right[i] for i in indices))
    indices = range(plan['n'])
    changes = dict(all_pause=paired(first['plain'], first['pause'], indices),
                   after_pause=paired(first['plain'], first['pause'], [i+1 for i in plan['targets']]))
    if ref:
        changes['solo_to_plain'] = paired(solo, first['plain'], indices)
    check(changes == part['paired'], 'paired')
    print('unit / solo + three first labels' if ref else 'unit / three first labels')
    print(' '.join(f'{i:02}=' + (KEY[solo[i]] if ref else '') +
                   ''.join(KEY[first[k][i]] for k in LONG) for i in indices))


def main():
    raw = (ROOT/'06_实验记录/R03/MA01.json').read_bytes()
    check(sha256(raw).hexdigest() == DIGEST, 'MA01 digest')
    d = json.loads(raw)
    check(sha256(HERE.with_name('r3_marathon7.py').read_bytes()).hexdigest() == d['binding']['script'],
          'runner digest')
    models, plan, comp = d['models'], d['plan'], d['comparison']
    check(set(models) == set(TAGS) and d['binding']['protocol'] == 'MA01', 'versions')
    check(Counter(plan['order']) == plan['source'], 'sources')
    solo = [f'solo{i:02}' for i in range(plan['n'])]
    sizes = [sample(models['new']['records'][k]['audio_s']) for k in solo]
    short = [i for i, size in enumerate(sizes) if size <= 2*RATE]
    common = {i for i in range(len(solo)) if all(m['content']['solo_ref'][i] == 'present' for m in models.values())}
    check(len(common) == comp['common_solo_ref_n'], 'intersection')
    print('solo seconds', sum(sizes)/RATE, 'short audio', short, 'common', sorted(common), 'order', list(KEY.values()))
    geom = {k: geometry(plan, k, sizes) for k in LONG}
    exceptions = set()
    for tag in TAGS:
        m = models[tag]
        records = m['records']
        check(set(records) == set(solo).union(LONG) and m['attempt'] == len(m['loads']) == 1, 'requests')
        print('\n', tag, 'solo', order(m['content']['solo_ref']), 'load', m['loads'])
        check(Counter(m['content']['solo_ref']) == m['content']['solo_ref_counts'], 'solo count')
        for basis in ('ref', 'isolated'):
            audit_content(m, basis, plan, geom, common, comp['on_common_solo_ref'], short)
        for k, r in records.items():
            cuts = plan['stream'][k]['cuts'] if k in LONG else [[0, sizes[int(k[4:])]/RATE, False]]
            seg = r['segments']
            check(r['complete'] and not r['error'] and not r['issues'] and not r['undelivered_s']
                  and r['received_through_s'] == r['audio_s'] and r['pending_segment'] is None, 'completion')
            check(len(seg) == r['expected'] == r['returned'] == len(cuts), 'segment count')
            check(abs(r['rtf'] - r['elapsed_s']/r['audio_s']) <= .00001, 'rtf')
            check(max(s['wall_s'] for s in seg) == r['longest_returned_s']
                  and seg[0]['delivery_gap_s'] == r['first_result_s'], 'timing')
            for j, (s, (a, b, flag)) in enumerate(zip(seg, cuts)):
                check(s['j'] == j and sample(s['start_s']) == sample(a) and sample(s['end_s']) == sample(b)
                      and s['cliff'] == flag, 'span')
                check(s['status'] == 'ok' and not s['empty'] and not s['incomplete_check'], 'status')
                if s['first_stop'] or s['wall_s'] >= 5:
                    exceptions.add((k, j))
                    print('exception', k, j, s)
            if k in LONG:
                print(k, 'first/elapsed/rtf/max_segment/index/gap/last',
                      r['first_result_s'], r['elapsed_s'], r['rtf'], r['longest_returned_s'],
                      max(seg, key=lambda s:s['wall_s'])['j'], max(s['delivery_gap_s'] for s in seg),
                      seg[-1]['wall_s'])
        for keys in (solo, LONG):
            spans = [s for k in keys for s in records[k]['segments']]
            times = [records[k]['elapsed_s'] for k in keys]
            print(len(keys), 'requests, duration/total/median/max', sum(records[k]['audio_s'] for k in keys),
                  sum(times), median(times), max(times), 'segments/marks/parts', len(spans),
                  sum(s['marked'] for s in spans), sum(s['used_parts'] for s in spans))
        for field in ('peak_gpu_mib','reserved_gpu_mib','peak_rss_mib'):
            check(m[field] == max(s[field] for r in records.values() for s in r['segments']), field)
            print(field, m[field])
    check(exceptions == {(v['job'], v['j']) for v in comp['exceptional_segments']}, 'exceptions')
    print('MA01 aggregate checks passed.')


if __name__ == '__main__':
    main()
