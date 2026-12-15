"""Score unchanged complete acoustic matrices, rejecting missing, corrupt or collapsed responses."""
from widemetrics8 import *
import sys,argparse
def exact_sign(a,b):
    n=a+b
    return min(1.,2*sum(math.comb(n,k) for k in range(min(a,b)+1))/2**n) if n else 1.
def metric_arrays(d):
    n=len(d['sec']);o=np.ones(n)
    r={'raw_r1':(d['raw/rank']==1,o),'score_r1':(d['score/rank']==1,o)}
    if 'tp' in d:
        tp=d['tp'];fp=d['pos_fp']+d['neg_fp']
        r.update(recall=(tp,o),precision=(tp,tp+fp),f1=(2*tp,o+tp+fp),
                 fp_hour=(fp*3600,(d['sec']+d['neg_sec'])),negative_alarm_rate=(d['neg_fp']>0,o))
    return r
def interval(a):
    valid=a[np.isfinite(a)]
    return dict(draws=len(valid),ci=np.round(np.quantile(valid,[.025,.975]),8).tolist() if len(valid) else None)
def clustered(d,base):
    for tag in ('reference','person','teacher','slots'):assert np.array_equal(base[tag],d[tag])
    now=metric_arrays(d);old=metric_arrays(base)
    result={}
    for axis in ('reference','person','teacher'):
        labels,ix=np.unique(d[axis],return_inverse=True);n=len(labels)
        if n<2:continue
        rng=np.random.default_rng(88318)
        pick=rng.integers(0,n,size=(5000,n),dtype=np.int32)
        def boot(pair):
            a,b=pair
            num=np.bincount(ix,weights=a,minlength=n)[pick].sum(1)
            den=np.bincount(ix,weights=b,minlength=n)[pick].sum(1)
            return np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)
        values={}
        for metric,pair in now.items():
            current=boot(pair)
            entry=dict(estimate=q8(pair[0].sum(),pair[1].sum()),**interval(current))
            if metric in old:
                b=old[metric];v=boot(b)
                origin=q8(b[0].sum(),b[1].sum())
                delta=entry['estimate']-origin if entry['estimate'] is not None and origin is not None else None
                entry.update(delta=round(delta,8) if delta is not None else None,paired=interval(current-v))
            values[metric]=entry
        result[axis]=dict(groups=n,values=values)
    diff={}
    for key in ('raw_r1','score_r1','recall','negative_alarm_rate'):
        if key not in old or key not in now:continue
        a,b=old[key][0],now[key][0]
        gain=int((a<b).sum());loss=int((a>b).sum())
        diff[key]=dict(increased=gain,decreased=loss,net=gain-loss,independent_sign_p=round(exact_sign(gain,loss),8))
    return dict(blocks=result,events=diff)
def fold_report(st,first):
    d=pool([recorded(*q) for q in st])
    base=first if first is not None else d
    metrics=summarize(d)
    curve=curves(st,d)
    assert curve['full']['raw_r1']==metrics['all']['raw']['r1']
    assert curve['full']['score_r5']==metrics['all']['score']['r5']
    if 'tp' in d:
        assert curve['full']['accept']['fp_per_row']==metrics['all']['accept']['fp_per_row']
        assert curve['full']['accept']['precision']==metrics['all']['accept']['precision']
    out=dict(groups=metrics,all_candidates=global_pairs(st),curves=curve,uncertainty=clustered(d,base))
    if len(st)>1:
        checks={}
        for tag in ('terms_ordinary','terms_bounded','contextual_change','length2'):
            ix=d.get('label/'+tag)
            if ix is None or int(ix.sum())<12:continue
            checks[tag]=clustered({k:v[ix] for k,v in d.items()},{k:v[ix] for k,v in base.items()})
        out['uncertainty_groups']=checks
    return out,d
def replay():
    # Only synthetic scores. The held-out reference IDs never leave this process.
    st=[]
    rng=np.random.default_rng(81233)
    for part in FOLDS:
        g=wide_meta(part);n=len(g['qid']);m=len(g['rid'])
        a=rng.uniform(-.9,-.3,(n,m)).astype('f')
        a[g['pos'],g['col']]=.8
        def data(x,**kw):
            b=io.BytesIO()
            d=dict(qid=np.array(g['qid'])[::-1],rid=np.array(g['rid'])[::-1],raw=x[::-1,::-1])
            d.update(kw)
            np.savez(b,**d);b.seek(0);return b
        x,y,log=readmatrix(data(a),g)
        assert np.array_equal(x,a) and np.array_equal(y,a)
        z=a.copy();z[0,0]=np.nan
        for malformed in (data(z),data(a[:-1]),data(a,rid=np.array(g['rid'][:-1]+g['rid'][:1])),
                          data(a,qid=np.full(n,g['qid'][0])),data(a,qok=np.zeros(n,bool)),
                          data(np.zeros_like(a)),data(a,error=np.ones(n,bool)),data(a,score=z)):
            try:readmatrix(malformed,g)
            except (AssertionError,ValueError):pass
            else:raise AssertionError('malformed input accepted')
        st.append((g,x,y,.5))
        print('[SIMULATED]',part,x.shape,'ID and failure checks passed',flush=True)
    good,base=fold_report(st,None)
    assert good['groups']['all']['accept']['f1']==1 and good['groups']['all']['accept']['fp']==0
    assert good['all_candidates']['raw']['ap']==1
    assert all(v['raw_r1']==1 and v['accept']['fp_hour']==0 for v in good['curves'].values())
    alt=[]
    for g,a,b,c in st:
        z=a.copy();z[g['neg'],g['col']]=.9
        alt.append((g,a,z,c))
    trap,_=fold_report(alt,base)
    assert trap['groups']['all']['accept']['precision']==.5
    assert trap['groups']['all']['accept']['recall']==1
    assert trap['groups']['all']['accept']['negative_alarm_rate']==1
    assert trap['groups']['all']['score']['matched_win']==0
    assert trap['curves']['32']['accept']['negative_alarm_rate']<.2
    assert abs(ap8(np.array([True,False]),np.array([1.,1.]))-.5)<1e-8
    assert abs(exact_sign(6,0)-.03125)<1e-8
    all_ranks,_=fold_report([(g,a,b,None) for g,a,b,c in alt],base)
    assert 'accept' not in all_ranks['groups']['all']
    payload=json.dumps([good,trap,all_ranks],allow_nan=False)
    assert all(k not in payload for k in ('"id":','"audio":','"text":','"ref":'))
    print('[DONE] only synthetic score matrices used',flush=True)
def execute():
    p=argparse.ArgumentParser()
    p.add_argument('methods',nargs='*')
    p.add_argument('--out',type=Path)
    p.add_argument('--verify',action='store_true')
    args=p.parse_intermixed_args()
    if args.verify:
        assert not args.methods and not args.out
        replay();return
    assert args.methods and args.out is not None
    lock=ROOT8/'seal_wide8.sha256'
    seal8(ROOT8/'seal8.sha256');seal8(lock)
    seal8(ROOT8/'wideaudio.sha256');seal8(ROOT8/'widecuts.sha256')
    meta=[wide_meta(v) for v in FOLDS]
    baseline={};out=dict(seal=sha(lock),models={})
    for spec in args.methods:
        label,s=spec.split('=',1)
        assert re.fullmatch('[A-Za-z0-9_.+-]+',label) and label not in out['models']
        threshold,pathA,pathB=s.split(',')
        cut=None if threshold.lower()=='none' else float(threshold)
        assert cut is None or math.isfinite(cut)
        matrices=[];inputs=[];methods={}
        for p,fn,g in zip(FOLDS,[pathA,pathB],meta,strict=True):
            path=Path(fn);fp=sha(path)
            a,b,meta0=readmatrix(path,g)
            assert sha(path)==fp
            inputs.append(dict(fold=p,digest=fp,**meta0))
            matrices.append((g,a,b,cut))
        assert inputs[0]['score_present']==inputs[1]['score_present']
        if not out['models']:out['base']=label
        for key,v in [('wideA',matrices[:1]),('wideB',matrices[1:]),('pooled',matrices)]:
            result,data=fold_report(v,baseline.get(key))
            methods[key]=result
            if key not in baseline:baseline[key]=data
        out['models'][label]=dict(threshold=cut,sources=inputs,**methods)
        cur=methods['pooled']['groups']['all']
        print('[SCORE]',label,cur['events'],cur['raw']['top1'],cur.get('accept'),flush=True)
    with args.out.open('x') as f:json.dump(out,f,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=1)
    print('[DONE]',sha(args.out),flush=True)
if __name__=='__main__':
    try:execute()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[t.lineno for t in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
