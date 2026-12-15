"""Aggregate exposure to the historical R03_F1 schedule and R03 locked partition.
Read only run metadata, authorized train/validation mappings and earlier assignment lists.
"""
from group8 import *
import contextlib,io,traceback
def check():
    with contextlib.redirect_stdout(io.StringIO()):
        x=prep(True)
        m,g,sp,learn,four,short,old,r05,r03=setup()
    source=Path('runs/R03_F1')
    schedule=json.loads((source/'schedule.json').read_text())
    run=json.loads((source/'status.json').read_text());latest=json.loads((source/'latest.json').read_text())
    assert sha(source/'schedule.json')==json.loads((source/'config.json').read_text())['data']['schedule']
    assert latest['step']==run['step']==run['total']==4000
    assert run['samples']==len(schedule)==128000
    planned={z[1][0] for z in schedule if z[0]=='single'}
    assert planned=={i for i in m if i<offset}
    lock={offset+int(i) for i in open('runs/R03_partition/lock.ids')}
    reserve={key(z['id']) for z in rows(P/'reserve.inputs.jsonl')}
    census={z['id'] for p in Path('R06').glob('census_*.wav.json') for z in json.load(open(p))}
    entries={key(z['id']) for z in rows(P/'entries.inputs.jsonl')}
    other={z['id'] for z in rows(P.parent/'learn.jsonl') if z['id'] in m}
    prev=other|four|short|reserve|census|old|r03|entries|r05
    bypath={v:k for k,v in x['audio'].items()}
    def overview(s):
        return dict(unique_ids=len(s),validation=len(s-planned),in_schedule=len(s&planned),in_lock=len(s&lock),
                    in_previous=len(s&prev),lock_first_added=len(s&lock-prev))
    panels={}
    for name in ('fresh','foil','cold','coldold','stress'):
        r=rows(D/(name+'.inputs.jsonl'))
        ids={bypath[z['audio']] for z in r}
        assert len(ids)==len(r)
        panels[name]=overview(ids)
    current={}
    for name in ('core','general','cut','reserve'):
        ids={z['origin'] for z in rows(ROOT8/(name+'.gold.jsonl'))}
        current[name]=overview(ids)
        if name!='general':
            ids={z['origin'] for z in rows(ROOT8/(name+'.evidence.jsonl'))}
            current[name+'_support']=overview(ids)
    for name in ('wideA','wideB'):
        items=rows(ROOT8/(name+'.evidence.private.jsonl'))
        if all('origin' in r for r in items):
            current[name+'_support']=overview({r['origin'] for r in items})
        rr=rows(ROOT8/(name+'.gold.private.jsonl'))
        if all('origin' in r for r in rr):
            current[name]=overview({r['origin'] for r in rr})
    info=dict(run_steps=run['step'],latest_step=latest['step'],schedule_items=len(schedule),seen_samples=run['samples'],
              train=len(planned),validation=len(m)-len(planned),previous=len(prev),R03_locked=len(lock),
              lock_missing_pre_R07=len(lock-prev),excluded_R08=len(x['block']),strict_pool=overview(set(x['strict'])),
              R07=panels,R08=current,schedule_digest=sha(source/'schedule.json'),status_digest=sha(source/'status.json'),
              latest_digest=sha(source/'latest.json'),lock_digest=sha(Path('runs/R03_partition/lock.ids')))
    print('[TRACE]',info)
    print('[DONE]',json8('trace8.json',info))
if __name__=='__main__':
    try:check()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
