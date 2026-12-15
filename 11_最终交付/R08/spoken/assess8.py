"""Aggregate-only R08 residual media diagnostic; no audio, generation or model access.
verify mode uses three in-memory text controls. Production mode is for already frozen outputs.
"""
from pack8 import *
import argparse
import traceback
import math
from collections import Counter,defaultdict
import numpy as np

LOCK=SELF/'spoken8.sha256'
def integrity():
    lines=LOCK.read_text().splitlines()
    checked={}
    for line in lines:
        digest,path=line.split('  ',1)
        assert path not in checked and Path(path).is_file()
        assert sha(Path(path))==digest
        checked[path]=digest
    assert len(checked)>=14 and str(Path(__file__).resolve().relative_to(Path.cwd())) in checked
    return sha(LOCK)
def index():
    obj=json.load((SELF/'spoken.json').open())
    g=SELF/'spoken.gold.private.jsonl';a=SELF/'spoken.inputs.jsonl'
    assert sha(g)==obj['key_sha'] and sha(a)==obj['input_sha']
    gold=scorer.rows(g);inputs=scorer.rows(a)
    assert len(gold)==len(inputs)==len({z['id'] for z in gold})==len({z['audio'] for z in inputs})==obj['n']
    assert all(left['id']==right['id'] and set(right)=={'id','audio'} for left,right in zip(gold,inputs,strict=True))
    assert not any(z['positive'] for z in gold)
    wb=bank()
    frame,original=scorer.corpus('spoken',gold,wb)
    subsets={k:list(v) for k,v in original.items() if k in ('all','bank_absent','at_least_10s') or k.startswith(('source/','cohort/'))}
    subsets['strict5']=[j for j,z in enumerate(gold) if 'strict5' in z['checks']]
    subsets['strict4']=[j for j,z in enumerate(gold) if 'strict4' in z['checks']]
    subsets['strict3']=[j for j,z in enumerate(gold) if 'strict3' in z['checks']]
    subsets['8plus']=[j for j,z in enumerate(gold) if z['sec']>=8]
    assert all(len(ix)==obj['checks'][k]['n'] for k,ix in subsets.items())
    for n,z in enumerate(gold):
        assert not frame[n]['raw']&wb and frame[n]['raw']==set(z['factory'])
    return obj,gold,wb,frame,subsets
def runlength(text,ref):
    # A repeated phrase may be legitimate. We flag only a run missing in the reference.
    for n in range(1,9):
        k=5 if n==1 else 3
        p=r'(.{'+str(n)+r'})\1{'+str(k-1)+'}'
        if any(z[0] not in ref for z in re.finditer(p,text)):return True
    return False
def anomalies(gold,frame,current):
    flags=[]
    for g,r,z in zip(gold,frame,current,strict=True):
        t=z['text'];expected=g['ref']
        loop=runlength(t,expected)
        added=z['mentions']['literal']-r['allowed']
        severe=bool(z['blank'] or z['spike'] or loop)
        flags.append(dict(empty=bool(z['blank']),spike=bool(z['spike']),extra_repeat=loop,
                         surface_alarm=severe,unsupported=bool(added),
                         unsupported_factory=bool(added&scorer.SOLO),
                         unsupported_new=bool(added-scorer.SOLO),
                         semantic_proxy=bool(z['digits'] or z['neg']),
                         incomplete=z['complete'] is False,
                         bank_written_without_support=bool(z['mentions'].get('write',set())-r['allowed']),
                         new_written_without_support=bool((z['mentions'].get('write',set())-r['allowed'])-scorer.SOLO),
                         old_written_without_support=bool((z['mentions'].get('write',set())-r['allowed'])&scorer.SOLO)))
    return flags
def diagnostic(current,first,now,ix,tracked):
    data={}
    for label in first[0]:
        if 'written_without_support' in label and not tracked:continue
        a=[int(first[j][label]) for j in ix];b=[int(now[j][label]) for j in ix]
        z=dict(n=sum(b),rate=scorer.q8(sum(b),len(ix)))
        if 'written_without_support' not in label or 'write' in current[0]['mentions']:
            z.update(appeared=sum(y>x for x,y in zip(a,b)),resolved=sum(y<x for x,y in zip(a,b)))
        data[label]=z
    return data
def score(gold,wb,frame,subsets,base,now):
    old=anomalies(gold,frame,base);new=anomalies(gold,frame,now)
    areas={};paired={}
    tracked='write' in now[0]['mentions']
    for name,ix in subsets.items():
        if not ix:continue
        table=scorer.rowstats(frame,base,now,ix)
        table['indicators']=diagnostic(base,old,new,ix,tracked)
        for category,vocab in [('new',wb),('factory',scorer.SOLO),('bank',wb|scorer.SOLO)]:
            table[category]={}
            for mode in now[0]['mentions']:
                if name=='all':
                    metric,_=scorer.stats(frame,base,now,ix,vocab,mode,True)
                else:
                    metric=scorer.stats(frame,base,now,ix,vocab,mode)
                table[category][mode]=metric
        areas[name]=table
        if name in ('all','bank_absent','strict4','strict5','source/douyin','source/ttrjs'):
            blocks=[frame[i]['group'] for i in ix]
            # Serialization blocks reflect acquisition and script sorting, not actual speakers.
            paired[name]={'cer':scorer.bootstrap(blocks,[base[i]['err'] for i in ix],
                             [now[i]['err'] for i in ix],[frame[i]['chars'] for i in ix],'CER',k=5000)}
            for label in ('surface_alarm','unsupported','unsupported_factory'):
                paired[name][label]=scorer.bootstrap(blocks,[int(old[i][label]) for i in ix],
                    [int(new[i][label]) for i in ix],[1]*len(ix),'row rate',k=5000)
    return dict(areas=areas,paired=paired)
def controls():
    obj,gold,wb,frame,subsets=index()
    full=wb|scorer.SOLO;n=len(gold)
    text=[dict(id=z['id'],text=z['ref']) for z in gold]
    base=scorer.pred8(gold,text,frame,full)
    summary={}
    assert runlength('啊啊啊啊啊','啊啊') and runlength('甲乙甲乙甲乙','甲乙') and not runlength('哈哈哈哈哈','哈哈哈哈哈')
    for side in ('reference','empty','copy_bank'):
        if side=='reference':rows=text
        if side=='empty':rows=[dict(id=z['id'],text='',hits=[]) for z in gold]
        if side=='copy_bank':rows=[dict(id=z['id'],text=''.join(sorted(full)),hits=[dict(word=w,state='写入') for w in sorted(full)]) for z in gold]
        now=scorer.pred8(gold,rows,frame,full)
        out=score(gold,wb,frame,subsets,base,now)
        report=out['areas']['all']
        hit=report['factory']['literal']['hit']
        unsupported=report['bank']['literal']['unsupported']
        if side=='reference':
            assert report['cer']==0 and unsupported==0 and hit==obj['checks']['all']['literal_factory']
            assert report['indicators']['surface_alarm']['n']==0 and 'write' not in report['factory']
        elif side=='empty':
            assert report['cer']==1 and report['blank']==n and hit==0 and unsupported==0
        else:
            assert hit==obj['checks']['all']['literal_factory'] and report['spike']==n
            assert unsupported==sum(len(full-z['allowed']) for z in frame)
            assert report['bank']['write']['unsupported']==unsupported
            assert report['indicators']['old_written_without_support']['n']==n
        summary[side]=dict(rows=n,old_hit=hit,unsupported=unsupported,spike=report['spike'],blank=report['blank'])
        json.dumps(out,allow_nan=False)
    assert len(subsets)==len(obj['checks'])
    bad_inputs=(text[:-1],text+[text[0]],text[:-1]+[dict(id='unexpected',text='')],text[:-1]+[dict(text='',id=text[-1]['id'],hits=[])])
    for bad in bad_inputs:
        try:scorer.pred8(gold,bad,frame,full)
        except AssertionError:continue
        raise RuntimeError('incomplete or mixed input was not rejected')
    return dict(controls=summary,malformed_rejected=len(bad_inputs),no_asr=True)
def evaluate(methods):
    lock=integrity()
    obj,gold,wb,frame,subsets=index()
    summary=dict(part='spoken',bank='core',n=len(gold),new_pairs=0,factory_terms=len(scorer.SOLO),
                 input_sha=obj['input_sha'],seal=lock,models={})
    for request in methods:
        label,file=request.split('=',1)
        assert label not in summary['models'] and re.fullmatch('[A-Za-z0-9_.+-]+',label)
        rows=scorer.rows(Path(file))
        assert [r['id'] for r in rows]==[r['id'] for r in gold]
        now=scorer.pred8(gold,rows,frame,wb|scorer.SOLO)
        if not summary['models']:base=now;summary['base']=label
        report=score(gold,wb,frame,subsets,base,now)
        report['sha256']=sha(Path(file))
        summary['models'][label]=report
    return summary
def run():
    p=argparse.ArgumentParser()
    p.add_argument('methods',nargs='*');p.add_argument('--out',type=Path)
    a=p.parse_intermixed_args()
    if a.methods==['verify'] and a.out is None:
        ctl=controls()
        commit('controls.json',ctl)
        print(json.dumps(ctl,sort_keys=True,allow_nan=False))
        return
    if not a.methods or a.out is None:raise ValueError('requires methods with --out')
    result=evaluate(a.methods)
    body=json.dumps(result,ensure_ascii=True,allow_nan=False,separators=(',',':'))+'\n'
    with a.out.open('x') as f:f.write(body)
    print('[DONE]',len(result['models']),sha(a.out))
if __name__=='__main__':
    try:run()
    except Exception as ex:
        print('ERROR',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)

