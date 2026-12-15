"""Supplementary scoring on unchanged frozen predictions. No new search or decoding."""
from strata8 import *
import os,sys,traceback,math
MAIN='55c25bbf584e8268876d0b409f34c012946f88a68e90399342330a7e86e3da02'
CI={'new/all','new/no_fold_or_alias','new/restricted','new/below_median','new/median_or_above'}
def verify(extra=True):
    primary=ROOT8/'seal8.sha256'
    assert sha(primary)==MAIN;seal8(primary)
    if extra:seal8(ROOT8/'seal_extra8.sha256')
    agg=json.load(open(ROOT8/'strata8.json'))
    hidden=ROOT8/'strata8.private.json'
    assert agg['mask_sha']==sha(hidden)
    return agg,json.load(open(hidden))
def conf(group,ev,base,cur,mode):
    keys=[];old=[];new=[];block=[]
    for j,w,g in ev:
        keys.append(w);block.append(g)
        new.append(int(w in cur[j]['mentions'][mode]))
        if mode in base[j]['mentions']:old.append(int(w in base[j]['mentions'][mode]))
    wc=Counter(keys);hits=Counter(w for w,y in zip(keys,new) if y)
    r=dict(n=len(keys),words=len(wc),blocks=len(set(block)),hit=sum(new),recall=q8(sum(new),len(keys)),
           macro=avg(hits[w]/n for w,n in wc.items()))
    if old:
        gain=sum(a<b for a,b in zip(old,new));loss=sum(a>b for a,b in zip(old,new))
        r.update(gain=gain,loss=loss,net=gain-loss,delta=q8(gain-loss,len(old)))
        if group in CI and len(old)>=12:
            for k,ids in [('word',keys),('speaker_or_block',block)]:
                r['paired_'+k]=bootstrap(ids,old,new,np.ones(len(old),int),'micro recall',k=5000)
    return r
def score_group(part,group,ws,denom,frame,base,cur,all_ev,held_ev):
    result={}
    ii=range(len(frame))
    for mode in cur[0]['mentions']:
        met,_=stats(frame,base,cur,ii,ws,mode,True)
        assert met['n']==denom['events'] and met['macro']['words']==denom['positive_types']
        if 'unsupported_added' in met:
            met['unsupported_added_per100']=q8(met['unsupported_added']*100,len(frame))
            met['fp_added_per100']=q8(met['fp_added']*100,len(frame))
        if group.startswith('new/'):
            totals=conf(group,all_ev,base,cur,mode)
            assert met['hit']==totals['hit'] and met['n']==totals['n']
            if 'net' in met:assert met['net']==totals.get('net',0)
            for k in ('paired_word','paired_speaker_or_block'):
                if k in totals:met[k]=totals[k]
            if held_ev:
                met['held']=conf(group,held_ev,base,cur,mode)
                assert met['held']['n']==denom['held']
        result[mode]=met
    return result
def side(part,methods,simulate=False):
    agg,labels=verify(not simulate)
    seeds,gold=mappings(part);ws=set(seeds)
    assert ws==set(labels[bankname(part)]) and set(labels['factory'])==SOLO
    ev=contexts(part,seeds,gold);frame,subsets=corpus(part,gold,ws)
    cells=assignments(part,labels);amount=agg['panels'][part]
    assert amount['n']==len(gold)
    out=dict(part=part,original=MAIN,input_sha=sha(ROOT8/(part+'.inputs.jsonl')),
             metadata_sha=sha(ROOT8/'strata8.json'),n=len(gold),models={})
    raw_inputs=[]
    if simulate:
        raw_inputs.append(('silent',None,[dict(id=z['id'],text='',hits=[]) for z in gold]))
        raw_inputs.append(('declared',None,[dict(id=z['id'],text=z['ref'],hits=[dict(word=w,state='原稿已有') for w in sorted(r['raw'])]) for z,r in zip(gold,frame)]))
    else:
        out['supplement']=sha(ROOT8/'seal_extra8.sha256')
        for name in methods:
            label,fn=name.split('=',1)
            assert re.fullmatch('[A-Za-z0-9_.+-]+',label)
            raw_inputs.append((label,sha(Path(fn)),rows(Path(fn))))
    for label,signature,pred in raw_inputs:
        assert label not in out['models']
        cur=pred8(gold,pred,frame,ws|SOLO)
        if not out['models']:base=cur;out['base']=label
        model=dict(prediction_sha=signature,groups={})
        for key,denom in sorted(amount['denominators'].items()):
            sub=cells[key]
            a=[z for z in ev['all'] if z[1] in sub]
            b=[z for z in ev['different_held'] if z[1] in sub]
            if key.startswith('new/'):assert len(a)==denom['events'] and len(b)==denom['held']
            if part=='phone':assert denom['rows']>=5
            metrics=score_group(part,key,sub,denom,frame,base,cur,a,b)
            if simulate:
                for form,m in metrics.items():
                    got=label=='declared' and form!='write'
                    assert m['hit']==(m['n'] if got else 0) and m['fp']==m['unsupported']==0
                    assert m['macro']['words']==denom['positive_types']
                    if 'held' in m:assert m['held']['n']==denom['held'] and m['held']['hit']==(denom['held'] if got else 0)
            model['groups'][key]=metrics
        out['models'][label]=model
    return out
def run():
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=SCOPE+('verify',))
    p.add_argument('methods',nargs='*')
    p.add_argument('--out',type=Path)
    a=p.parse_intermixed_args()
    if a.part=='verify':
        assert not a.methods and a.out is None
        for part in SCOPE:
            z=side(part,[],True)
            payload=json.dumps(z,allow_nan=False)
            assert all(k not in payload for k in ('"id":','"audio":','"text":','"ref":'))
            print('[SIMULATED]',part,z['n'],len(z['models']['declared']['groups']),flush=True)
        return
    if not a.methods or a.out is None:raise ValueError('methods and output required')
    report=side(a.part,a.methods)
    with a.out.open('x') as f:json.dump(report,f,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=1)
    print('[DONE]',a.part,len(report['models']),sha(a.out),flush=True)
if __name__=='__main__':
    try:run()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
