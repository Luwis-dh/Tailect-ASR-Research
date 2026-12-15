"""Gold / blank / intentional traps and duplicate-ID tests only. Never runs a model."""
from score8 import *
import contextlib,io
from unittest import mock
import score8
def synthetic(part):
    seeds,g=mappings(part)
    words=set(seeds);universe=words|SOLO
    frame,areas=corpus(part,g,words)
    ev=contexts(part,seeds,g)
    truth=[];blank=[];danger=[]
    for z,r in zip(g,frame):
        timed=dict(state='原稿已有',start=0,end=.1)
        truth.append(dict(id=z['id'],text=z['ref'],hits=[dict(word=w,**timed) for w in sorted(r['raw'])],complete=True))
        blank.append(dict(id=z['id'],text='',hits=[]))
        trap=z.get('target') or next(iter(sorted(universe-r['allowed'])))
        danger.append(dict(id=z['id'],text=trap,hits=[dict(word=trap,reason='参与选字'),dict(word=trap,state='原稿已有'),dict(word=trap,state='保持原稿'),dict(word=trap,state='待听')]))
    true=pred8(g,truth[::-1],frame,universe)
    zero=pred8(g,blank,frame,universe)
    bad=pred8(g,danger,frame,universe)
    ix=areas['all']
    assert rowstats(frame,zero,zero,ix)['cer']==1 and rowstats(frame,zero,true,ix)['cer']==0
    for key in ['literal','expanded','accept','review','all_states']:
        tt,by=stats(frame,zero,true,ix,universe,key,True)
        assert tt['hit']==tt['n']==sum(len(r['raw']) for r in frame)
        assert tt['fp']==0 and not tt['unsupported']
        assert tt['won']==tt['hit'] and not tt['lost']
        assert sum(z['hit'] for z in by.values())==tt['n']
        zz=stats(frame,true,zero,ix,universe,key)
        assert zz['lost']==tt['hit'] and zz['hit']==0 and zz['precision'] is None
        dd=stats(frame,zero,bad,ix,universe,key)
        assert dd['target_hit']==dd['target']==sum(bool(z.get('target')) for z in g)
        assert dd['fp']==dd['unsupported']==len(g)
        assert dd['fp_per_row']==dd['fp_row_rate']==1
    assert stats(frame,zero,bad,ix,universe,'write')['fp']==len(g)
    if ev:
        table=levels(ev,zero,true)
        assert table['all']['literal']['macro']==1
        assert table['all']['literal']['recall']==1
        assert table['all']['accept']['recall']==1
        assert table['all']['write']['hit']==0
        assert table['all']['n']==sum(len(r['positive']) for r in g)
    for malformed in (blank[:-1],blank+[blank[0]],blank[:-1]+[blank[0]],blank[:-1]+[dict(id=g[-1]['id'],text='')]):
        try:pred8(g,malformed,frame,universe)
        except AssertionError:pass
        else:raise AssertionError('malformed input accepted')
    # Drive the complete multi-system output and verify JSON without serializing transcripts.
    fake=ROOT8/'test8.py'
    fake2=ROOT8/'score8.py'
    def intercept(fn):
        if fn==fake:return blank
        if fn==fake2:return truth
        return rows(fn)
    with mock.patch.object(score8,'rows',side_effect=intercept),contextlib.redirect_stdout(io.StringIO()):
        result,detail=score8.summary(part,['empty='+str(fake),'known='+str(fake2)],True)
    payload=json.dumps(result,allow_nan=False)
    assert '"id":' not in payload and '"text":' not in payload and '"ref":' not in payload
    if part=='phone':assert not detail
    else:assert len(detail['known']['changes'])==len(g)
    tab=result['models']['known']['areas']['all']
    assert tab['cer']==0 and tab['better']==len(g)
    assert tab['bank']['literal']['fp']==0 and tab['bank']['accept']['fp']==0
    assert tab['bank']['literal']['hit']==sum(len(r['raw']) for r in frame)
    assert tab['bank']['accept']['hit']==tab['bank']['literal']['hit']
    assert tab['bank']['write']['hit']==0
    assert tab['invalid_windows']==0
    print('[SIMULATED CHECK]',part,len(g),'pass',flush=True)
def check():
    for p in SCOPE:synthetic(p)
    assert assign8('来回去',{ '来回','回来'})=={'来回'}
    assert assign8('今天和明日',{'今天','明天'})=={'今天','明天'}
    assert counts(0,0,0)['f1'] is None and counts(1,0,0)['precision'] is None
    assert counts(2,1,1)['f1']==.5
    print('[DONE] no model or real hypothesis used',flush=True)
if __name__=='__main__':
    try:check()
    except Exception as e:
        print('[ERROR]',type(e).__name__,[v.lineno for v in traceback.extract_tb(e.__traceback__)])
        raise SystemExit(1)
