"""Paired resampling of fixed speaker/source blocks or fixed target labels.
The full-bank ranks and recordings stay fixed under the word bootstrap.
"""
from hearmetrics8 import *
def div8(u,v):
    return np.divide(u,v,out=np.full_like(u,np.nan,dtype=float),where=v>0)
def band(y):
    z=y[np.isfinite(y)]
    if not len(z):return dict(draws=0,ci=None)
    return dict(draws=len(z),ci=np.round(np.quantile(z,[.025,.975]),8).tolist(),
                degenerate=bool(z.min()==z.max()),few_valid=bool(len(z)<.95*len(y)))
def weights8(n):
    rng=np.random.default_rng(88318)
    ix=rng.integers(0,n,size=(TRIALS,n),dtype=np.int32)
    counts0=np.zeros((TRIALS+1,n),dtype='d')
    np.add.at(counts0,(np.arange(TRIALS)[:,None],ix),1.)
    counts0[-1]=1.
    return counts0
def apweights(y,score,cluster,W):
    # At each distinct positive threshold, retain per-block counts of positives and all entries.
    # Equal-score positives and negatives enter the precision denominator in the same step.
    s=-score;levels=np.unique(s[y])
    n=len(levels);g=W.shape[1]
    if not n:return np.full(len(W),np.nan)
    rank=np.searchsorted(levels,s,side='left')
    codes=rank*g+cluster
    def counts0(c):
        return np.bincount(c,minlength=(n+1)*g)[:n*g].reshape(n,g).T.astype(float)
    pos=counts0(codes[y]);total=counts0(codes)
    yy=W@pos;cum=yy.cumsum(1);den=(W@total).cumsum(1)
    precision=np.divide(cum,den,out=np.zeros_like(cum),where=den>0)
    return div8((yy*precision).sum(1),cum[:,-1])
def gain(b,c):
    more=int(((~b)&c).sum());less=int((b&(~c)).sum())
    return dict(increased=more,decreased=less,net=more-less)
def change_events(base,d,i,j):
    z={}
    for k in RANKS:
        for r in (1,5):
            z[k+'_r'+str(r)]=gain(base.ranks[k][i,j]<=r,d.ranks[k][i,j]<=r)
    if base.marks is not None and d.marks is not None:
        z['hit']=gain(base.marks[i,j],d.marks[i,j])
    return z
def change_pairs(m,x,base,d):
    z=change_events(base,d,x.i,x.j)
    if base.marks is not None and d.marks is not None:
        fp0=x.eligible&base.marks&~m.y;fp1=x.eligible&d.marks&~m.y
        z['fp']=gain(fp0,fp1)
        z['unsupported']=gain(fp0&~m.allowed,fp1&~m.allowed)
        z['fp_rows']=gain(fp0.any(1),fp1.any(1))
        if len(x.empty) and (not m.private or len(x.empty)>=5):
            z['negative_alarm_rows']=gain(fp0[x.empty].any(1),fp1[x.empty].any(1))
    return z
def values8(m,d,i,j,axis,W,labels,x=None,aps=False):
    G=len(labels);word=axis=='word'
    def at(u,v):
        return np.searchsorted(labels,v if word else m.gid[u])
    ev=at(i,j)
    def blocks(where,v=None):
        return np.bincount(where,weights=v,minlength=G).astype(float)
    n=blocks(ev)
    ratios={};draws={}
    if len(i):
        for k in RANKS:
            ranks=d.ranks[k][i,j]
            for r in (1,5):ratios[k+'_r'+str(r)]=(blocks(ev,ranks<=r),n)
            ratios[k+'_mrr']=(blocks(ev,1./ranks),n)
        if d.marks is not None:
            tp=blocks(ev,d.marks[i,j]);ratios['recall']=(tp,n)
    if x is not None:
        pair=at(x.u,x.v)
        if aps and len(i):
            draws['raw_ap']=apweights(x.y,d.raw[x.u,x.v],pair,W)
            if np.array_equal(d.raw,d.score):
                draws['score_ap']=draws['raw_ap']
            else:
                draws['score_ap']=apweights(x.y,d.score[x.u,x.v],pair,W)
        if d.marks is not None:
            fp=x.eligible&d.marks&~m.y;bad=fp.sum(1)
            wrong=blocks(pair,fp[x.u,x.v])
            if len(i):
                ratios['precision']=(tp,tp+wrong)
                ratios['f1']=(2*tp,n+tp+wrong)
            if word:
                duration=np.full(G,x.sec/G)
            else:
                srcidx=np.searchsorted(labels,m.gid[x.ri])
                duration=blocks(srcidx,m.sec[x.ri])
                ratios['fp_row_rate']=(blocks(srcidx,bad[x.ri]>0),blocks(srcidx))
                if len(x.empty) and (not m.private or len(x.empty)>=5):
                    neg=np.searchsorted(labels,m.gid[x.empty])
                    ratios['negative_alarm_rate']=(blocks(neg,bad[x.empty]>0),blocks(neg))
            ratios['fp_hour']=(wrong*3600,duration)
    if ratios:
        nums=np.stack([a for a,b in ratios.values()],axis=1)
        dens=np.stack([b for a,b in ratios.values()],axis=1)
        table=div8(W@nums,W@dens)
        for r,v in zip(ratios,table.T):draws[r]=v
    return draws
def intervals(m,d,base,i,j,x=None,aps=False):
    out={}
    for axis in ('word','speaker_or_block'):
        word=axis=='word'
        if x is None:labels=np.unique(j if word else m.gid[i])
        else:labels=np.unique(x.ci if word else m.gid[x.ri])
        n=len(labels)
        pos=len(np.unique(j if word else m.gid[i]))
        if n<2:
            out[axis]=dict(groups=n,positive_groups=pos,skipped='under_two_groups')
            continue
        W=weights8(n)
        now=values8(m,d,i,j,axis,W,labels,x,aps)
        old=now if d is base else values8(m,base,i,j,axis,W,labels,x,aps)
        entries={}
        for k,v in now.items():
            if not np.isfinite(v[-1]):continue
            z=dict(estimate=rounded(v[-1]),**band(v[:-1]))
            if k in old and np.isfinite(old[k][-1]):
                delta=v-old[k]
                z.update(base=rounded(old[k][-1]),delta=rounded(delta[-1]),paired=band(delta[:-1]))
            entries[k]=z
        out[axis]=dict(groups=n,positive_groups=pos,small_groups=bool(n<5 or (len(i) and pos<5)),values=entries)
    return out
def assert_consistency(out):
    for a in out.get('uncertainty',{}).values():
        for k,v in a.get('values',{}).items():
            if k.startswith('raw_') or k.startswith('score_'):
                tag,field=k.split('_')
                want=out[tag][field]
            else:want=out['accept'][k]
            assert want is not None and abs(want-v['estimate'])<1.1e-8,(k,v['estimate'],want)
def cell_report(m,d,base,x,level=0):
    if x is None:return None
    q=evaluate(m,d,x)
    q['changes']=change_pairs(m,x,base,d)
    if level and (len(x.i) or d.marks is not None):
        q['uncertainty']=intervals(m,d,base,x.i,x.j,x,level==2)
        assert_consistency(q)
    return q
def positive_report(m,d,base,i,j,include_ci=False):
    q=event_metrics(m,d,i,j)
    q['changes']=change_events(base,d,i,j)
    if include_ci and len(i)>=2:
        q['uncertainty']=intervals(m,d,base,i,j)
        assert_consistency(q)
    return q
