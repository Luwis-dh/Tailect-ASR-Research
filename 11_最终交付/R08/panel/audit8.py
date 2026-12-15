"""Secondary audit. Independently check actual audio, references, candidate exposure and split intersections."""
from seeds8 import *
from wave8 import examine,verify_algorithm
from rules8 import *
def phase8():
    x=prep(True);m,g,sp,audio,learn,voice,block,past,pcms=map(x.get,('m','g','sp','audio','learn','voice','block','past','pcms'))
    prior=exposures(x)
    parts=['core','general','cut','reserve']
    labels={k:rows(ROOT8/(k+'.gold.jsonl')) for k in parts}
    inputs={k:rows(ROOT8/(k+'.inputs.jsonl')) for k in parts}
    evidence={k:rows(ROOT8/(k+'.evidence.jsonl')) for k in parts if k!='general'}
    seeds={k:{z['word']:z['origin'] for z in ev} for k,ev in evidence.items()}
    words=set(w for k in seeds for w in seeds[k]);assert len(words)==197
    alllex=oldwords()|words
    assert len(alllex)==275
    seedids={i for k in seeds for i in seeds[k].values()}
    qids={z['origin'] for k in labels for z in labels[k]}
    assert len(seedids)==197 and len(qids)==sum(map(len,labels.values())) and not seedids&qids
    allids=seedids|qids
    more=rows(ROOT8/'augment.jsonl')
    ai={z['id'] for z in more}; assert len(ai)==len(more)==40670
    assert ai==set(map(int,open(ROOT8/'augment.ids')))
    assert not ai&(allids|learn|prior)
    assert all(i<offset and i in sp and g[i] in voice for i in ai)
    assert all(gid(g,z['id'])==z['group'] and m[z['id']][4]==z['ref'] and z['audio']==audio[z['id']] and m[z['id']][3]==z['sha'] for z in more)
    assert all(not any(w in m[i][4] for w in alllex) for i in ai)
    assert all(not any(w in m[i][4] for w in words) for i in learn)
    assert not allids&block
    held={i for i in sp if g[i] not in voice}
    assert not held&(learn|ai)
    knownrefs={z['word']:z for z in rows(ROOT8/'core.refs.jsonl')}
    for part,ww in seeds.items():
        src=rows(ROOT8/(part+('.refs.jsonl' if part=='core' else '.source.jsonl')))
        for z in src:
            i=ww[z['word']]
            assert z['audio']==audio[i] and z['id']==sid(part,i)
            if part=='core':assert z['word']==m[i][4]
            else:assert z['ref']==m[i][4] and z['ref'][z['a']:z['b']]==z['word']
    crop=Path('R08/core')
    cutref=rows(crop/'cut.refs.jsonl');cutinfo=rows(crop/'cut.audit.jsonl');sources=rows(ROOT8/'cut.source.jsonl')
    assert sha(crop/'cut.refs.jsonl')=='fe4d4c01c49abf29ce08d057ee84edad2345175c98c5537deadab26b05fa6e68'
    quality=Counter();maxerr=0.
    for z,v,a in zip(cutref,cutinfo,sources,strict=True):
        assert z['id']==v['id']==a['id'] and z['word']==a['word']
        w=z['word']; i=seeds['cut'][w]
        assert v['source_sha']==sha(Path(audio[i])) and v['sha256']==sha(Path(z['audio']))
        x0=sound(audio[i],m[i][3])
        left,right=v['samples'];y,sr=sf.read(z['audio'],dtype='float32')
        assert sr==16000 and 3200<=len(y)==right-left<=160000
        diff=float(np.max(np.abs(y-x0[left:right])))
        maxerr=max(diff,maxerr);assert diff<=1./32768
        qc=signal_audit(y)
        quality['strict_seed_signal']+=int(qc['eligible']);quality['ctc_oov']+=bool(v['unseen'])
        quality['shorter_400ms']+=qc['seconds']<.4
        assert 3200<=len(y)<=160000 and qc['span']>=.08 and qc['peak']>.001
    print('[AUDIT] CTC crops',len(cutref),quality,'max PCM diff',maxerr,flush=True)
    hist=defaultdict(set)
    hist['earlier']=block
    hist['new_training']=ai|learn
    for k in labels:hist[k]={v['origin'] for v in labels[k]}
    for k in seeds:hist[k+'_seed']=set(seeds[k].values())
    crossed={}
    for k,ww in seeds.items():
        contacts={}
        for src,ii in hist.items():
            if src.startswith(k):continue
            found={w:sum(w in m[i][4] for i in ii) for w in ww}
            contacts[src]=[sum(v>0 for v in found.values()),sum(found.values())]
        touched=[w for w in ww if any(w in m[i][4] for src,ii in hist.items() if src not in ('earlier','new_training') and not src.startswith(k) for i in ii)]
        touched_older=[w for w in ww if any(w in m[i][4] for i in block)]
        crossed[k]=dict(contact=contacts,crossed=len(touched),no_earlier=len(ww)-len(touched_older),uncrossed=len(ww)-len(touched))
        print('[AUDIT] word exposure',k,crossed[k],flush=True)
    # Use all licensed non-test records as an acoustic reference inventory; only permitted train IDs and validation, never the test split.
    all_seen=block|ai
    hist_text={m[i][4] for i in ai}|past; hist_pcm={m[i][3] for i in ai}|pcms
    assert not {m[i][3] for i in allids}&hist_pcm and not {m[i][4] for i in allids}&hist_text
    # Recheck near scripts using full rapidfuzz search and construct independent containment indices.
    grams=defaultdict(list)
    for t in sorted(hist_text):
        for k in range(len(t)-5):grams[t[k:k+6]].append(t)
    def contain(t):
        if len(t)<6:return False
        if any(t in s for s in grams[t[:6]]):return True
        return any(t[a:b] in hist_text for a in range(len(t)-5) for b in range(a+6,len(t)+1))
    history=list(hist_text);seen_text=[];stats=Counter()
    for j,i in enumerate(sorted(allids)):
        t=m[i][4]
        stats['near80']+=bool(process.extractOne(t,history,scorer=L.normalized_similarity,score_cutoff=.8))
        stats['contain6']+=contain(t)
        stats['within_near']+=any(collide(t,u) for u in seen_text)
        seen_text.append(t)
        if j%500==0:print('[SCRIPT]',j,len(allids),flush=True)
    print('[SCRIPT]',stats,flush=True)
    assert not any(stats.values())
    exposure={}
    for k in labels:
        who=seeds['core' if k=='general' else k]
        fs={g[i] for i in who.values() if i in sp}
        foreign={g[i] for d,v in seeds.items() if d!='reserve' for i in v.values() if i in sp}
        e=Counter()
        for z,a in zip(labels[k],inputs[k],strict=True):
            i=z['origin'];t=m[i][4];s=m[i][1]
            assert a['id']==z['id']==aid(k,i) and a['audio']==audio[i] and set(a)=={'audio','id'}
            assert t==z['ref'] and s==z['source'] and m[i][3]==z['pcm']
            assert gid(g,i)==z['group'] and z['known']==(i in sp) and z['seen_learn']==(g[i] in voice)
            assert (z['novel_voice']==(i in held))
            assert set(z['positive'])=={w for w in who if w in t}
            assert set(z['factory'])=={w for w in SOLO if w in t}
            assert not z['target'] or z['target'] not in allowed8(t,set(who)|SOLO)
            if z.get('lure'):assert z['lure'] in t
            e['rows']+=1;e['held_rows']+=i in held;e['seen_rows']+=g[i] in voice;e['unknown_rows']+=i not in sp
            for w in z['positive']:
                j=who[w]
                relation='unverified' if i not in sp or j not in sp else 'different' if g[i]!=g[j] else 'same_id' if rawid(audio[i])==rawid(audio[j]) else 'linked'
                assert relation==z['relations'][w]['relation']
                e['pairs']+=1;e['relation_'+relation]+=1
                e['new_target_group']+=i in held and relation=='different'
                e['unseen_bank_group']+=i in held and relation=='different' and g[i] not in fs
                e['unseen_all_seeds_group']+=i in held and relation=='different' and g[i] not in foreign
                e['unseen_bank_group_and_lexical']+=i in held and relation=='different' and g[i] not in fs and w in LEXICAL
        exposure[k]=e
        print('[SPEAKER]',k,e,flush=True)
    fixed=dict(text=stats,rows=len(allids),queries=len(qids),references=len(seedids),newtrain=len(ai),known_learn=15195,historical=len(block),blocked_ids=len(all_seen),blocked_text=len(hist_text),blocked_pcm=len(hist_pcm),cross=crossed,voice=exposure,cuts=dict(n=len(cutref),signal=quality,max_difference=maxerr))
    json8('audit8.json',fixed)
    print('[METADATA] done',flush=True)
    return x,allids
def signals():
    verify_algorithm()
    x,ii=phase8()
    m,audio=x['m'],x['audio']
    allsign={i:(audio[i],m[i][3]) for i in m if '110' not in m[i][1]}
    for z in rows(Path('R04/natural/gold.jsonl')):
        if z['id'].startswith('long_train-'):allsign[z['id']]=(z['audio'],z['pcm'])
    def total(st):return dict(linked=len(st),queries=len({k[0] for k in st}),earlier=len({k[0] for k in st if k[1] in x['block']}))
    info,within,where=examine({i:allsign[i] for i in ii},allsign)
    hits=dict(internal=total(within),external=total(where),signal=info)
    print('[REUSE]',hits,flush=True)
    json8('wave8.json',hits)
    details=[dict(a=k[0],b=k[1],shift=k[2],kind=k[3],n=len(v)) for d in (within,where) for k,v in d.items()]
    lines8('wave8.private.jsonl',details)
    print('[DONE] review contacts before final lock')
if __name__=='__main__':
    try:signals()
    except Exception as ex:
        import traceback
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
