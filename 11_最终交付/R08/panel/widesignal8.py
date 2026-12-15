"""Verify audio provenance for each pending support, positive, and matched negative on the authorized host."""
from widepool8 import *
from phone_meta8 import callmeta
from wave8 import examine,verify_algorithm
def planfiles():
    x=prep(True)
    m=x['m'];audio=x['audio']
    plan=json.load(open(ROOT8/'wideplan.private.json'))
    entries={}
    for z in plan['terms']:
        part=z['part']
        entries[z['origin']]=part+'_source'
        for j in z['positive']:entries[j]=part+'_positive'
        for j,k in z['negative']:entries[k]=part+'_negative'
    assert len(entries)==sum(1+len(z['positive'])+len(z['negative']) for z in plan['terms'])
    files={i:(audio[i],a[3]) for i,a in m.items()}
    for z in rows(Path('R04/natural/gold.jsonl')):
        if z['id'].startswith('long_train-'):files[('long_train',int(z['id'].split('-')[1]))]=(z['audio'],z['pcm'])
    cc=callmeta()
    for s in ('long_train','long_validation'):
        for i,d in cc[s].items():files[s,i]=d[-1],d[2]
    assert len(files)==132001
    target={i:files[i] for i in entries}
    fp={p for _,p in target.values()}
    assert len(fp)==len(target)
    other=Counter(p for i,(fn,p) in files.items() if i not in target)
    same={i for i,(f,p) in target.items() if p in other}
    print('[INVENTORY]',len(files),'target',len(entries),'copies',len(same),flush=True)
    verify_algorithm()
    info,inside,outside=examine(target,files)
    flags=same|{k[0] for k in inside}|{k[0] for k in outside}
    stats=dict(same_pcm=len(same),flagged=len(flags),roles=Counter(entries[i] for i in flags),signal=info,
               inventory=len(files),counts=Counter(entries.values()),plan_sha=sha(ROOT8/'wideplan.private.json'))
    print('[CHECK]',stats,flush=True)
    json8('wideflags.private.json',sorted(flags))
    print('[DONE]',json8('widesignal8.json',stats),flush=True)
if __name__=='__main__':
    try:planfiles()
    except Exception as ex:failed8(ex);raise SystemExit(1)
