"""Final simultaneous, on-host signal audit after quarantine. All call records remain private."""
from phone8 import *
from wave8 import examine
def joint():
    x=prep(True)
    m,g,audio,learn,block=map(x.get,('m','g','audio','learn','block'))
    calls=callmeta();moved=rows(ROOT8/'phone.gold.jsonl');paired=rows(ROOT8/'phone.inputs.jsonl')
    source={i:(audio[i],z[3]) for i,z in m.items()}
    for z in rows(Path('R04/natural/gold.jsonl')):
        if z['id'].startswith('long_train-'):
            source[('long_train',int(z['id'].split('-')[1]))]=(z['audio'],z['pcm'])
    for s in ('long_train','long_validation'):
        for i,d in calls[s].items():source[s,i]=d[-1],d[2]
    assert len({i for i in source if type(i)==tuple and i[0]=='long_train'})==158
    assert len(m)==len({k for k in source if type(k)==int})==131843
    targets={}
    for part in ['core','general','cut','reserve']:
        for z in rows(ROOT8/(part+'.gold.jsonl')):targets[z['origin']]=part
        if part!='general':
            for z in rows(ROOT8/(part+'.evidence.jsonl')):targets[z['origin']]=part+'_source'
    assert len(targets)==2230
    calls_seen={i for i,v in m.items() if v[1] in CALLS}
    assert not (set(targets)&calls_seen)
    # Intermediate source labels in older aggregate reports may include the query itself.
    # Exclude it here, separately count prior actors and prior training families and exposures.
    old_actors={str(m[i][5]) for i in calls_seen&block if label(m[i][5])}
    actor_counts=Counter(str(m[i][5]) for i in calls_seen if label(m[i][5]))
    family_counts=Counter(family(m[i][1],audio[i]) for i in calls_seen)
    all_actors=defaultdict(Counter)
    totalgroups=defaultdict(set)
    for y,a in zip(moved,paired,strict=True):
        split,i=y['split'],y['origin']
        z=calls[split][i];src,d,pcm,ref,actor,flags,file=z
        key=i if split=='train' else (split,i)
        assert source[key]==(file,pcm) and key not in targets
        assert ref==y['ref'] and a['audio']==file and a['id']==y['id']
        assert src in CALLS and i in calls[split] and key not in block
        targets[key]='phone_'+split
        # Label availability is a weak provenance indicator, not caller identity.
        available=src=='110_audio' and bool(label(actor))
        assert y['known_actor']==available
        for cat in ['all',split,y['cohort']]:
            reused=actor_counts[str(actor)]>int(split=='train')
            family_reused=family_counts[family(src,file)]>int(split=='train')
            q=all_actors[cat]
            q.update(rows=1,known_labels=int(available),prior_label=int(available and str(actor) in old_actors),
                     repeated_label=int(available and reused),other_same_family=family_reused,previous_family=y['prior_family'],
                     training_family=y['seen_learn'],training_actor=y['actor_seen'],
                     training_contact=y['actor_seen'] or y['seen_learn'],restored=y['restored'])
            totalgroups[cat].add(y['group'])
    for k in all_actors:all_actors[k]['groups']=len(totalgroups[k])
    assert len(targets)==2426
    items={i:source[i] for i in targets}
    assert len(items)==len(set(p for a,p in items.values()))
    pre={p for i,(a,p) in source.items() if i not in targets}
    assert not pre&set(p for a,p in items.values())
    schedule=json.load(open('runs/R03_F1/schedule.json'))
    singles={z[1][0] for z in schedule if z[0]=='single'}
    assert singles=={i for x,ids,*rest in schedule for i in ids}=={i for i in m if i<offset}
    exposure=Counter(v for i,v in targets.items() if i in singles)
    count=Counter(targets.values())
    print('[FINAL] targets',len(targets),count,'inventory',len(source),'prior',exposure,'source contacts',all_actors['all'],flush=True)
    info,inside,external=examine(items,source)
    out=dict(rows=len(items),inventory=len(source),exact_pcm=0,sets=count,
             blocks=all_actors,F1_exposure=exposure,F1_schedule=len(schedule),signal=info)
    print('[FINAL] external',info['external'],'internal',info['internal'],flush=True)
    if inside or external:
        print('[ALERT]',Counter(targets[k[0]] for d in [inside,external] for k in d))
        raise RuntimeError('unexpected unresolved signal contact')
    print('[DONE]',json8('joint8.json',out),flush=True)
if __name__=='__main__':
    try:joint()
    except Exception as ex:
        muted_error(ex)
        raise SystemExit(1)
