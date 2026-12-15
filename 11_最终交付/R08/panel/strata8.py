"""Pre-registered supplementary sensitivity masks. No predictions needed, no changes to primary manifest."""
from score8 import *
from group8 import json8
from statistics import median
from aliases8 import lookup
from collections import Counter,defaultdict
def lookup8():
    d=defaultdict(set)
    for name,table in lookup().items():
        for head,candidates in table.items():
            names={head}
            for x in candidates:
                if x==head:continue
                if CJK.fullmatch(x):names.add(x)
                else:d[head].add(x)
            for w in names:d[w]|=names-{w}
    return d
def lexsplit(bag,key):
    marked={}
    threshold=float(median(d['min_char_rows'] for d in bag.values()))
    for w,d in bag.items():
        labels={'all'}
        if not d['folded']:labels.add('no_fold')
        if not d['alternative']:labels.add('no_alias')
        if not d['folded'] and not d['alternative']:labels.add('no_fold_or_alias')
        if not d['dev']:labels.add('no_dev')
        if d['restricted'] and not (d['dev'] or d['folded'] or d['alternative']):labels.add('restricted')
        labels.add('below_median' if d['min_char_rows']<threshold else 'median_or_above')
        n=d['min_char_rows']
        labels.add('under20' if n<20 else 'from20to99' if n<100 else 'at_least100')
        labels.add('short' if len(w)<=2 else 'long')
        if len(w)>=3:
            labels.add('all_bigrams' if d['all_pairs'] else 'some_bigrams' if d['any_pairs'] else 'no_bigrams')
            labels.add('prefix_or_suffix_seen' if d['edge_seen'] else 'both_edges_absent')
        labels.add('listed_alternative' if d['listed'] else 'no_listed_alternative')
        if key=='core':labels.add(d['kind'])
        if key=='cut':labels.add('daily_character' if d['kind']=='daily' else 'no_daily_character')
        marked[w]=sorted(labels)
    return threshold,marked
def assignments(part,meta):
    name=bankname(part)
    bins=defaultdict(set)
    for mode,key in [('new',name),('factory','factory')]:
        for w,d in meta[key].items():
            for label in d['masks']:
                if mode=='factory' and label not in ('all','no_fold_or_alias','no_dev','below_median','median_or_above'):continue
                bins[mode+'/'+label].add(w)
    return dict(sorted(bins.items()))
def counts8(part,meta):
    seeds,gold=mappings(part)
    frame,subsets=corpus(part,gold,set(seeds))
    ev=contexts(part,seeds,gold);groups=assignments(part,meta)
    allsec=sum(r['sec'] for r in frame)
    data={}
    for label,ws in groups.items():
        if label.startswith('factory/'):
            tuples=[(j,w,z['group']) for j,z in enumerate(gold) for w in z['factory'] if w in ws]
        else:tuples=[(j,w,g) for j,w,g in ev['all'] if w in ws]
        by=Counter(w for j,w,g in tuples)
        held=[(j,w,g) for j,w,g in ev['different_held'] if w in ws]
        if part=='phone' and len({j for j,w,g in tuples})<5:continue
        data[label]=dict(terms=len(ws),positive_types=len(by),events=len(tuples),
                         one_event_types=sum(n==1 for n in by.values()),
                         max_events=max(by.values(),default=0),
                         equivalent_types=q8(len(tuples)**2,sum(n*n for n in by.values())),
                         rows=len({j for j,w,g in tuples}),blocks=len({g for j,w,g in tuples}),
                         held=len(held),held_words=len({w for j,w,g in held}),held_blocks=len({g for j,w,g in held}),
                         directed_negatives=sum(bool(r['target']&ws) for r in frame))
    return dict(denominators=data,n=len(gold),seconds=round(allsec,4),blocks=len({r['group'] for r in frame}))
def make():
    from variants8 import chars8
    from reread8 import parse8,raw_norm
    expected,learned,aug,dev,act,val,raw,words=parse8()
    texts=[raw_norm(r[3]) for r in act]
    assert all(texts[j]==expected[t[0]]['ref'] for j,t in enumerate(act))
    body='\n'.join(texts)
    assert not any(w in body for bag in words.values() for w in bag)
    devsets=dict(ctc_dev=[z['ref'] for z in rows(Path('R06/panel/dev.gold.jsonl'))],
                 asr_dev=[raw_norm(z[3]) for z in val],
                 reference_dev=[z['ref'] for z in rows(Path('R08/sets/source.jsonl'))])
    devtext={k:'\n'.join(v) for k,v in devsets.items()}
    aliases=lookup8()
    freq=Counter()
    for t in texts:freq.update(set(t))
    tables={k:v for k,v in chars8().items() if '-' in k}
    assert len(tables)==2
    bodies={k:body.translate(t) for k,t in tables.items()}
    prior={z['id'] for z in learned}
    out={};summary={}
    for key,bag in words.items():
        if key in ('core','cut','reserve'):
            flags=json.load(open(ROOT8/(key+'.aliases.private.json')))
            evidence={z['word']:z['kind'] for z in rows(ROOT8/(key+'.evidence.jsonl'))}
        else:flags={};evidence={}
        meta={};e=Counter(n=len(bag))
        for w in sorted(bag):
            pairs=[w[j:j+2] in body for j in range(len(w)-1)]
            forms=aliases[w]
            old=flags.get(w,{})
            v=dict(kind=evidence.get(w,key),restricted=old.get('no_fixed_contact',False),
                   min_char_rows=min(freq[c] for c in w),median_char_rows=median(freq[c] for c in w),
                   all_pairs=bool(pairs) and all(pairs),any_pairs=any(pairs),
                   edge_seen=len(w)>=3 and (w[:-1] in body or w[1:] in body),
                   listed=bool(forms),alternative=any(re.search(rx,body) for rx in forms),
                   folded=any(w.translate(t) in bodies[k] for k,t in tables.items()),
                   dev=any(w in t for t in devtext.values()))
            for k in ('listed','alternative','folded','dev'):e[k]+=int(v[k])
            for k,t in devtext.items():e[k]+=int(w in t)
            if v['folded']:
                match=[]
                for i,z in expected.items():
                    if any(w.translate(t) in z['ref'].translate(t) for t in tables.values()):
                        match.append(i)
                e['fold_rows']+=len(match);e['fold_new_training']+=sum(i not in prior for i in match)
                e['fold_contiguous']+=sum(any(w.translate(t) in expected[i]['text'].translate(t) for t in tables.values()) for i in match)
            meta[w]=v
        cut,marked=lexsplit(meta,key)
        for w,d in meta.items():d['masks']=marked[w]
        out[key]=meta;summary[key]=dict(**e,median_min_char_rows=cut,types=Counter(s for d in meta.values() for s in d['masks']))
    assert summary['cut']['folded']==1 and summary['cut']['fold_rows']==2 and summary['cut']['fold_new_training']==summary['cut']['fold_contiguous']==2
    assert summary['core']['types']['restricted']==13 and summary['cut']['types']['restricted']==30
    print('[MASK]',{k:(z['n'],z['alternative'],z['folded'],z['median_min_char_rows'],z['types']['no_fold_or_alias']) for k,z in summary.items()})
    panels={p:counts8(p,out) for p in SCOPE}
    for p,z in panels.items():
        print('[VOLUME]',p,{k:(v['terms'],v['events'],v['held']) for k,v in z['denominators'].items() if k in ('new/no_fold_or_alias','new/restricted','new/below_median','new/median_or_above')})
    report=dict(forms=summary,panels=panels,mask_sha=json8('strata8.private.json',out))
    print('[DONE]',json8('strata8.json',report))
if __name__=='__main__':
    try:make()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
