"""Metric core for the two-fold acoustic-only trial. Rows stay intact across nested-bank checks."""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import io,json,re,math,hashlib,traceback
from score8 import q8,avg,counts,rows,sha,seal8,ROOT8
FOLDS=('wideA','wideB')
NEST=(32,64,128,'full')
def wide_meta(part):
    assert part in FOLDS
    q=rows(ROOT8/(part+'.inputs.jsonl'))
    labels=rows(ROOT8/(part+'.gold.private.jsonl'))
    refs=rows(ROOT8/(part+'.evidence.private.jsonl'))
    flags=json.load(open(ROOT8/'widelabels.private.json'))[part]
    qid=[v['id'] for v in q];rid=[v['id'] for v in refs]
    assert qid==[z['id'] for z in labels] and len(set(qid+rid))==len(qid)+len(rid)
    qi={k:i for i,k in enumerate(qid)};ri={k:i for i,k in enumerate(rid)}
    y=sorted(i for i,r in enumerate(labels) if r['target'])
    n=[qi[labels[i]['pair']] for i in y]
    col=[ri[labels[i]['target']] for i in y]
    assert sorted(y+n)==list(range(len(labels))) and set(col)==set(range(len(refs)))
    assert all(labels[i]['id']==labels[j]['pair'] and labels[i]['group']==labels[j]['group'] for i,j in zip(y,n))
    tags=sorted(set(s for g in flags.values() for s in g))
    arrays=dict(reference=np.array([rid[k] for k in col]),teacher=np.array([refs[k]['group'] for k in col]),
                person=np.array([labels[i]['group'] for i in y]),
                sec=np.array([labels[i]['sec'] for i in y]),neg_sec=np.array([labels[j]['sec'] for j in n]),
                slots=np.full(len(y),len(refs),int))
    for tag in tags:arrays['label/'+tag]=np.array([tag in flags[qid[i]] for i in y])
    return dict(qid=qid,rid=rid,pos=np.array(y),neg=np.array(n),col=np.array(col),arrays=arrays)
def permutation(value,expected):
    assert value.dtype.kind in ('U','S') and value.shape==(len(expected),)
    keys=[str(x) if value.dtype.kind=='U' else x.decode('ascii') for x in value]
    assert len(set(keys))==len(keys) and set(keys)==set(expected)
    loc={k:i for i,k in enumerate(keys)}
    return np.array([loc[k] for k in expected])
def readmatrix(path,meta):
    with np.load(path,allow_pickle=False) as data:
        assert {'qid','rid','raw'}<=set(data.files) and len(data.files)==len(set(data.files))
        qi=permutation(data['qid'],meta['qid']);ri=permutation(data['rid'],meta['rid'])
        for flag,sz in [('qok',len(qi)),('rok',len(ri))]:
            if flag in data.files:
                v=data[flag];assert v.shape==(sz,) and v.dtype==np.bool_ and v.all()
        for flag in ('error','silent','invalid','failure','failed'):
            if flag in data.files:
                v=data[flag];assert v.dtype==np.bool_ and not v.any()
        def aligned(name):
            z=data[name];assert z.dtype.kind=='f' and z.shape==(len(qi),len(ri)) and np.isfinite(z).all()
            return z[np.ix_(qi,ri)]
        a=aligned('raw')
        # A collapsed raw row/column cannot be used as valid evidence of acoustic discrimination.
        assert np.all(np.ptp(a.astype(float),axis=1)>0) and np.all(np.ptp(a.astype(float),axis=0)>0)
        b=aligned('score') if 'score' in data.files else a
        return a,b,dict(score_present='score' in data.files,reordered_queries=int((qi!=np.arange(len(qi))).sum()),
                         reordered_references=int((ri!=np.arange(len(ri))).sum()))
def pool(data):
    shared=set.intersection(*(set(t) for t in data))
    tags={k for t in data for k in t if k.startswith('label/')}
    return {k:np.concatenate([t[k] if k in t else np.zeros(len(t['sec']),bool) for t in data]) for k in sorted(shared|tags)}
def ap8(y,x):
    order=np.argsort(-x,kind='stable')
    a=y[order];v=x[order];n=int(a.sum())
    if not n:return None
    # Keep equal-score entries in a single threshold group.
    j=np.flatnonzero(np.r_[v[:-1]!=v[1:],True])
    hit=np.cumsum(a)[j]
    return float((np.diff(np.r_[0,hit])*(hit/(j+1))).sum()/n)
def global_pairs(st):
    flat={};out={};term=defaultdict(list);f=Counter()
    for m,a,b,cut in st:
        y=np.zeros(a.shape,bool);y[m['pos'],m['col']]=True
        for name,z in [('raw',a),('score',b)]:
            flat.setdefault(name,[]).append((y.ravel(),z.ravel()))
            for j in range(y.shape[1]):term[name].append(ap8(y[:,j],z[:,j]))
        if cut is not None:
            pred=b>=cut
            for j in range(y.shape[1]):
                ref=y[:,j];det=pred[:,j]
                q=counts(int(ref.sum()),int((ref&det).sum()),int((~ref&det).sum()))
                for mode in ('recall','precision','f1'):term[mode].append(q[mode])
    for name,v in flat.items():
        truth=np.concatenate([g for g,s in v]);x=np.concatenate([s for g,s in v])
        out[name]=dict(ap=round(ap8(truth,x),8),macro_ap=avg(term[name]),pairs=len(truth),
                       positive=int(truth.sum()),prevalence=q8(truth.sum(),len(truth)))
    if 'recall' in term:
        out['macro_detection']=dict(terms=len(term['recall']),precision_defined=sum(v is not None for v in term['precision']),
                                    **{k:avg(term[k]) for k in ('recall','precision','f1')})
    return out
def recorded(meta,a,b,cut):
    ix=meta['pos'];jx=meta['neg'];col=meta['col']
    d=dict(meta['arrays'])
    for name,z in [('raw',a),('score',b)]:
        gold=z[ix,col];neg=z[jx,col]
        # Count a tie against a true target in rank comparisons.
        d[name+'/rank']=(z[ix]>=gold[:,None]).sum(1)
        d[name+'/tied']=(z[ix]==gold[:,None]).sum(1)>1
        d[name+'/duel']=(gold>neg).astype(float)+.5*(gold==neg)
    if cut is not None:
        mark=b>=cut
        d.update(tp=mark[ix,col].astype(int),pos_fp=mark[ix].sum(1)-mark[ix,col].astype(int),
                 neg_fp=mark[jx].sum(1),same_target_fp=mark[jx,col])
    return d
def ranked(d,ii,name):
    r=d[name+'/rank'][ii];w=d['reference'][ii];slots=d['slots'][ii]
    denom=Counter(w);wins=Counter(w[r==1])
    t=dict(n=len(ii),top1=int((r==1).sum()),top5=int((r<=5).sum()),top10=int((r<=10).sum()),
           r1=avg(r==1),r5=avg(r<=5),r10=avg(r<=10),r1_chance=avg(1/slots),
           macro_r1=avg(wins[k]/v for k,v in denom.items()),median=float(np.median(r)),mrr=avg(1/r),
           tied=int(d[name+'/tied'][ii].sum()),matched_win=avg(d[name+'/duel'][ii]))
    return t
def describe(d,ii):
    n=len(ii);hours=(d['sec'][ii]+d['neg_sec'][ii]).sum()/3600
    out=dict(events=n,rows=n*2,terms=len(set(d['reference'][ii])),people=len(set(d['person'][ii])),
             teachers=len(set(d['teacher'][ii])),hours=round(float(hours),8))
    for k in ('raw','score'):out[k]=ranked(d,ii,k)
    if 'tp' in d:
        pos=d['pos_fp'][ii];neg=d['neg_fp'][ii];fp=int(pos.sum()+neg.sum())
        bad=int((pos>0).sum()+(neg>0).sum())
        r=counts(n,d['tp'][ii].sum(),fp)
        r.update(fp_hour=q8(fp,hours),fp_per_row=q8(fp,2*n),fp_rows=bad,fp_row_rate=q8(bad,2*n),
                 positive_fp=int(pos.sum()),negative_fp=int(neg.sum()),negative_alarm_rows=int((neg>0).sum()),
                 negative_alarm_rate=avg(neg>0),negative_fp_hour=q8(neg.sum()*3600,d['neg_sec'][ii].sum()),
                 paired_target_fp=int(d['same_target_fp'][ii].sum()))
        out['accept']=r
    return out
def summarize(d):
    cells={'all':describe(d,np.arange(len(d['sec'])))}
    for k,v in d.items():
        if k.startswith('label/') and v.any():cells[k[6:]]=describe(d,np.flatnonzero(v))
    return cells
def cyclic(v,k):
    n=v.shape[1]
    if n==k:return v.sum(axis=1,keepdims=True)
    # All n nested, label-independent circular windows, identical choices for every recording.
    a=np.cumsum(np.column_stack((np.zeros(len(v),int),v,v[:,:k-1])),axis=1)
    return a[:,k:]-a[:,:-k]
def curve_inputs(meta,a,b,cut,key):
    n=a.shape[1];k=n if key=='full' else key
    assert 1<=k<=n
    ip=meta['pos'];ine=meta['neg'];ci=meta['col'];jj=np.arange(len(ci))
    truth=np.zeros((len(ci),n),bool);truth[jj,ci]=True
    selected=cyclic(truth,k).astype(bool)
    assert np.all(selected.sum(1)==(1 if k==n else k))
    out=dict(window_width=k,windows=selected.shape[1])
    result={}
    for label,z in [('raw',a),('score',b)]:
        above=(z[ip]>=z[ip,ci][:,None])&~truth
        ranks=cyclic(above,k)+1
        for t in (1,5,10):
            result[label+'_r'+str(t)]=((ranks<=t)&selected).sum(1)/selected.sum(1)
        result[label+'_mrr']=(selected/ranks).sum(1)/selected.sum(1)
    if cut is not None:
        pred=b>=cut
        false=cyclic(pred[ip]&~truth,k)
        empty=cyclic(pred[ine],k)
        result.update(positive_fp=false.mean(1),negative_fp=empty.mean(1),
                      negative_alarm=(empty>0).mean(1),positive_alarm=(false>0).mean(1),
                      included=selected.mean(1),correct=selected.mean(1)*pred[ip,ci])
        if k<n:result['unknown_alarm']=((false>0)&~selected).sum(1)/(~selected).sum(1)
    return out,result
def curves(st,d):
    out={}
    for k in NEST:
        curves0=[curve_inputs(*r,k) for r in st]
        q={key:np.concatenate([v[key] for _,v in curves0]) for key in curves0[0][1]}
        summary=dict(designs=[t for t,b in curves0],events=len(d['sec']))
        summary.update({key:avg(z) for key,z in q.items() if key.startswith(('raw_','score_'))})
        if 'correct' in q:
            fp=q['positive_fp']+q['negative_fp']
            summary['accept']=dict(recall=q8(q['correct'].sum(),q['included'].sum()),
               precision=q8(q['correct'].sum(),(q['correct']+fp).sum()),mean_fp_events=round(float(fp.sum()),8),
               fp_hour=q8(fp.sum()*3600,(d['sec']+d['neg_sec']).sum()),fp_per_row=avg(fp/2),
               fp_row_rate=avg((q['negative_alarm']+q['positive_alarm'])/2),
               negative_alarm_rate=avg(q['negative_alarm']),unregistered_alarm_rate=avg(q['unknown_alarm']) if 'unknown_alarm' in q else None)
        out[str(k)]=summary
    return out
