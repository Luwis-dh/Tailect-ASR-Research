"""R08 internal call regression. Runs on the authorized host only with no GPU.
Never log private records. The project lead may retrieve phone.json (aggregate counts only).
No call recording, hypothesis, transcript, ID, group key, or score delta table leaves this host."""
from phone_meta8 import *
from seeds8 import *
from wave8 import examine,verify_algorithm
import traceback,sys
from rules8 import allowed8
def muted_error(ex):
    print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)],flush=True)
def family(src,path):
    # Folder identifies a candidate source family in A only. B is a single folder and cannot represent one person.
    p=Path(path)
    if src=='110_audio':return 'A:'+h(str(p.parent))
    nums=re.findall(r'\d+',p.stem)
    return 'B:'+h(str(int(nums[-1])//30)) if nums else 'B:unknown'
def label(a):return a and str(a) not in ('unknown','UNK','None','未知','default','0')
def main():
    verify_algorithm()
    x=prep(True)
    m,g,learn,block,audio,voice=map(x.get,('m','g','learn','block','audio','voice'))
    calls=callmeta()
    train=calls['train'];long=calls['long_train']
    assert len(long)==54
    permit={i for i in train if i in m and i<offset}
    assert len(permit)==30469
    seen={family(m[i][1],audio[i]) for i in learn if m[i][1] in CALLS}
    old={family(m[i][1],audio[i]) for i in block if m[i][1] in CALLS}
    full={family(m[i][1],audio[i]) for i in m if m[i][1] in CALLS}
    people={str(m[i][5]) for i in learn if m[i][1] in CALLS and label(m[i][5])}
    known_scans={str(m[i][5]) for i in m if m[i][1] in CALLS and label(m[i][5])}
    aug=rows(ROOT8/'augment.jsonl')
    assert all(z['src']=='magic' for z in aug)
    corpus={m[i][4] for i in m}
    corpus_pcm={m[i][3] for i in m}
    seen_text={m[i][4] for i in block}|{z['ref'] for z in aug}
    seen_pcm={m[i][3] for i in block}|{z['sha'] for z in aug}
    for fn in ['core','cut','reserve','general']:
        for r in rows(ROOT8/(fn+'.gold.jsonl')):
            seen_text.add(r['ref']);seen_pcm.add(r['pcm'])
    for z in rows(Path('R04/natural/gold.jsonl')):
        if z['id'].startswith('long_train-'):
            seen_text.add(norm(z['ref']));seen_pcm.add(z['pcm'])
    seen_near=near_check(seen_text)
    full_near=near_check(corpus)
    refs=rows(ROOT8/'core.refs.jsonl');words={z['word'] for z in refs}
    reject={z['word'] for p in ('cut','reserve') for z in rows(ROOT8/(p+'.source.jsonl'))}
    assert len(reject)==144 and len(words)==53
    plan={};rejects=Counter();count=Counter()
    def meta(i,split,kind):
        src,d,pcm,t,speaker,flags,file=calls[split][i]
        assert src in CALLS and file.startswith('/root/autodl-tmp/tiantai_ready_1214/audio/')
        group=family(src,file);known=src=='110_audio' and label(speaker)
        positive=sorted(w for w in words if w in t)
        factory=sorted(w for w in SOLO if w in t)
        idx='z'+h('r08p|'+split+'|'+str(i))[:20]
        raw=dict(id=idx,audio=file)
        evidence=dict(id=idx,part='phone',origin=i,source=src,sec=d,pcm=pcm,ref=t,split=split,f1_schedule=split=='train',
             known=False,group=h('r8phone'+group)[:20],seen_learn=group in seen,novel_voice=False,known_actor=bool(known),actor_seen=bool(known and str(speaker) in people),
             actor_historical=bool(known and str(speaker) in known_scans),family_seen=group in full,prior_family=group in old,
             sparse=len(t)/d<.75,restored='full_utterance_restored' in flags,cohort=kind,
             target=None,lure=None,positive=positive,factory=factory,relations={w:dict(relation='unverified',seed_type='lexical' if w in LEXICAL else 'phrase') for w in positive})
        return raw,evidence
    for i,r in long.items():
        src,d,pcm,t,actor,flags,file=r
        assert d>30
        if pcm in corpus_pcm|seen_pcm or t in corpus or t in seen_text:rejects['long_identical']+=1;continue
        if len(t)<4:rejects['long_too_short']+=1;continue
        if any(w in t for w in reject):rejects['long_other_term']+=1;continue
        a,b=meta(i,'long_train','long')
        b.update(near_learn=seen_near(t),near_authorized=full_near(t))
        if b['near_learn'] or b['near_authorized']:b['cohort']='long_near'
        elif b['sparse']:b['cohort']='long_sparse'
        if any(collide(t,z[1]['ref']) for z in plan.values()):rejects['long_internal']+=1;continue
        plan[('long_train',i)]=a,b
    print('[LONG] contacts',len(plan),Counter(y['cohort'] for a,y in plan.values()),rejects,flush=True)
    candidates=defaultdict(list)
    for i in sorted(permit-block):
        src,d,pcm,t,actor,flags,file=train[i]
        if pcm in seen_pcm or t in seen_text or len(t)<8 or not 2<=d<=30 or not .75<=len(t)/d<=7.5:continue
        if any(w in t for w in reject):continue
        if any(w in t for w in words):kind='title'
        elif any(w in t for w in SOLO):kind='factory'
        elif d>=12:kind='longer'
        else:kind='mixed'
        a,b=meta(i,'train',kind)
        if src=='110_audio' and b['prior_family']:continue
        if seen_near(t):continue
        b.update(near_learn=False,near_authorized=None)
        candidates[src,kind].append((i,a,b))
    print('[PHONE] availability',sorted((k,len(z)) for k,z in candidates.items()),flush=True)
    # Fixed priority and no model outputs. Up to one clip per likely family within the short panel.
    used={z['group'] for _,z in plan.values()};ss={z['ref'] for _,z in plan.values()}
    def order(u):
        i,a,b=u
        return b['actor_seen'],b['prior_family'],ranksha('prng',i)
    # Preselect some extras so an acoustic collision cannot induce hand-picked replacements.
    for cat,limit in [('title',18),('factory',40),('longer',32),('mixed',52)]:
        for src in sorted(CALLS):
            k=0
            for i,a,b in sorted(candidates[src,cat],key=order):
                if b['group'] in used or any(collide(b['ref'],t) for t in ss):continue
                plan['train',i]=a,b;used.add(b['group']);ss.add(b['ref'])
                k+=1
                if k>=limit:break
    signals={(split,i):(r[-1],r[2]) for split,d in calls.items() for i,r in d.items() if split!='train' or i in permit}
    obs={k:signals[k] for k in plan}
    print('[SIGNAL] starting selected',len(obs),'reference corpus',len(signals),flush=True)
    signal,within,where=examine(obs,signals)
    flags={k[0] for k in within}|{k[0] for k in where}
    print('[SIGNAL]',signal,'removed',len(flags),flush=True)
    final={}
    for k,(a,b) in plan.items():
        if k in flags:continue
        if k[0]=='long_train':final[k]=(a,b)
    # Preserve held 54 only when no evidence of acoustic reuse. The irregular subset is reported separately.
    goals={'title':18,'factory':26,'longer':16,'mixed':12}
    for cat,target in goals.items():
        for src in sorted(CALLS):
            selected=0
            for k,(a,b) in plan.items():
                if k in flags or k in final or b['source']!=src or b['cohort']!=cat:continue
                final[k]=(a,b);selected+=1
                if selected==target or len(final)>=200:break
    if len(final)<196:
        for k,(a,b) in sorted(plan.items(),key=lambda row:ranksha('supplement',row[0])):
            if k in flags or k in final:continue
            final[k]=(a,b)
            if len(final)>=196:break
    assert len(final)<=200
    print('[SELECTED]',len(final),Counter(z['cohort'] for a,z in final.values()),flush=True)
    pairs=[d for _,d in sorted(final.items(),key=lambda row:ranksha('phone-order',row[0]))]
    inputs=[r for r,y in pairs];gold=[y for r,y in pairs]
    assert all(a['id']==z['id'] and set(a)=={'id','audio'} for a,z in pairs)
    assert len({z['id'] for z in gold})==len({z['pcm'] for z in gold})==len({z['ref'] for z in gold})==len(gold)
    def summary(g):
        return dict(n=len(g),sec=round(sum(z['sec'] for z in g),3),chars=sum(len(z['ref']) for z in g),
                    sparse=sum(z['sparse'] for z in g),near=sum(z['near_learn'] for z in g),f1=sum(z['f1_schedule'] for z in g),
                    full_restored=sum(z['restored'] for z in g),factory=sum(len(z['factory']) for z in g),
                    new=sum(len(z['positive']) for z in g),actors=sum(z['known_actor'] for z in g),actor_seen=sum(z['actor_seen'] for z in g),
                    actor_history=sum(z['actor_historical'] for z in g),family_seen=sum(z['family_seen'] for z in g),
                    earlier_family=sum(z['prior_family'] for z in g),same_learn_block=sum(z['seen_learn'] for z in g),max_sec=max([z['sec'] for z in g],default=None))
    report=dict(all=summary(gold),sources={s:summary([z for z in gold if z['source']==s]) for s in sorted(CALLS)},
                strata={s:summary([z for z in gold if z['cohort']==s]) for s in sorted({z['cohort'] for z in gold})},
                long=summary([z for z in gold if z['split']=='long_train']),filters=rejects,signal=signal,excluded_wave=len(flags),
                files={'phone.inputs.jsonl':lines8('phone.inputs.jsonl',inputs),'phone.gold.jsonl':lines8('phone.gold.jsonl',gold)})
    json8('phone.json',report)
    print('[DONE] phone aggregate',report['all'],report['long'],report['files'],flush=True)
if __name__=='__main__':
    try:main()
    except Exception as err:
        muted_error(err);raise SystemExit(1)
