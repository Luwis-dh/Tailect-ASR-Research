"""Pairwise detection, full-bank ranking and abstention accounting for frozen sound-only matrices."""
from score8 import *
from strata8 import assignments
from widemetrics8 import ap8
from types import SimpleNamespace as NS
import io,sys,math
PARTS=('core','cut','general','playback','phone')
RANKS=('raw','score')
TRIALS=5000
def ratio(a,b):
    return float(a/b) if b else None
def rounded(a):
    return None if a is None else round(float(a),8)
def metadata(part):
    assert part in PARTS
    seeds,g=mappings(part)
    assert set(seeds).isdisjoint(SOLO)
    words=sorted(set(seeds)|SOLO);by={w:k for k,w in enumerate(words)}
    frame,areas=corpus(part,g,set(seeds));ctx=contexts(part,seeds,g)
    n=len(g);m=len(words)
    y=np.zeros((n,m),bool);allowed=np.zeros_like(y);target=np.zeros_like(y)
    for j,f in enumerate(frame):
        for a,k in [(y,'raw'),(allowed,'allowed'),(target,'target')]:
            for w in f[k]:a[j,by[w]]=True
    assert not (y&~allowed).any() and not (target&allowed).any()
    new=np.array([w in seeds for w in words]);allm=np.ones_like(y)
    banks={'new':allm&new,'factory':allm&~new,'bank':allm}
    gid=np.asarray([z['group'] for z in g]);sec=np.array([f['sec'] for f in frame],float)
    assert (sec>0).all() and np.isfinite(sec).all()
    qid=[str(z['id']) for z in g]
    assert len(set(qid))==n
    labels=json.loads((ROOT8/'strata8.private.json').read_text())
    groups=assignments(part,labels)
    strata={k:np.array([w in ws for w in words]) for k,ws in groups.items() if k.startswith('new/')}
    assert np.array_equal(strata.pop('new/all'),new)
    for width in sorted({len(w) for w in seeds}):
        strata['new/length'+str(width)]=new&np.array([len(w)==width for w in words])
    events={}
    for k,v in ctx.items():
        if part=='phone' and len({i for i,_,_ in v})<5:continue
        ii=np.array([i for i,w,r in v]);jj=np.array([by[w] for i,w,r in v])
        assert y[ii,jj].all() and new[jj].all()
        events[k]=(ii,jj)
    masks={}
    if part in ('core','cut'):
        known=np.array([bool(z['known']) for z in g])
        held=np.array([bool(z['novel_voice']) for z in g])
        seen=np.array([bool(z['seen_learn']) for z in g])
        diff=np.column_stack([(gid!=seeds[w]['group'])&known if w in seeds and seeds[w]['known'] else np.zeros(n,bool) for w in words])
        masks['different_held']=diff&held[:,None]
        masks['different']=diff
        masks['changed_seen_voice']=diff&seen[:,None]
        bank_ids={z['group'] for z in seeds.values() if z['known']}
        all_ids={z['group'] for p in ('core','cut') for z in rows(ROOT8/(p+'.evidence.jsonl')) if z['known']}
        for k,v in [('bank_unseen',bank_ids),('all_banks_unseen',all_ids)]:
            masks[k]=masks['different_held']&np.array([u not in v for u in gid])[:,None]
        for k,mask in masks.items():
            tag='relation/different' if k=='different' else k
            expect=np.zeros_like(y)
            if tag in events:expect[events[tag]]=True
            assert np.array_equal(expect,y&mask)
        masks['held_restricted']=masks['different_held']&strata['new/restricted']
        masks['held_no_fold_or_alias']=masks['different_held']&strata['new/no_fold_or_alias']
    quality=json.loads((ROOT8/'quality8.private.json').read_text())[part]
    active=np.ones(n,bool);active[quality]=False
    regions={}
    for k,ix in areas.items():
        if k in ('held_voice','seen_voice','unknown_voice','nonmagic','bank_absent','new_absent','long_qualified','long_qualified_unlinked',
                 'phone/long_train','phone/train','at_least_10s','at_least_25s','at_least_30s') or k.startswith('cohort/'):
            arr=np.zeros(n,bool);arr[ix]=True
            if arr.any() and not arr.all() and (part!='phone' or len(ix)>=5):regions[k]=arr
    return NS(part=part,words=words,by=by,n=n,m=m,qid=qid,gid=gid,sec=sec,y=y,allowed=allowed,target=target,
              banks=banks,new=new,strata=strata,events=events,masks=masks,active=active,regions=regions,private=part=='phone')
def perm(a,expected):
    assert a.dtype.kind in 'US' and a.shape==(len(expected),)
    z=[str(k) if a.dtype.kind=='U' else k.decode('utf8') for k in a]
    assert len(z)==len(set(z)) and set(z)==set(expected)
    loc={k:i for i,k in enumerate(z)}
    return np.array([loc[k] for k in expected])
def matrix(path,m,cut):
    with np.load(path,allow_pickle=False) as d:
        assert set(d.files)=={'qid','rid','raw','score','t'} and len(d.files)==5
        rows0=perm(d['qid'],m.qid);cols0=perm(d['rid'],m.words)
        def field(k):
            a=d[k];assert a.dtype.kind=='f' and a.shape==(m.n,m.m) and np.isfinite(a).all()
            return a[np.ix_(rows0,cols0)].astype('d')
        raw,score,t=map(field,('raw','score','t'))
    assert (t>=0).all() and (t<=m.sec[:,None]+.120001).all()
    silent=(raw==-50).all(1)&(score==-50).all(1)&(t==0).all(1)
    assert not silent.all()
    for a in (raw,score):
        assert (np.ptp(a[~silent],axis=1)>0).all() and (np.ptp(a[~silent],axis=0)>0).all()
        a[silent]=-np.inf
    marks=None if cut is None else (score>=cut)&~silent[:,None]
    ranks={};ties={};i,j=np.nonzero(m.y)
    for label,a in [('raw',raw),('score',score)]:
        ranks[label]=np.zeros_like(a,dtype=int);ties[label]=np.zeros_like(m.y)
        ranks[label][i,j]=(a[i]>=a[i,j,None]).sum(1)
        ties[label][i,j]=(a[i]==a[i,j,None]).sum(1)>1
    return NS(raw=raw,score=score,t=t,marks=marks,cut=cut,silent=silent,ranks=ranks,ties=ties,
              check=dict(reordered_queries=int((rows0!=np.arange(m.n)).sum()),reordered_terms=int((cols0!=np.arange(m.m)).sum()),
                  floor_rows=int(silent.sum()),quality_mask_rows=int((~m.active).sum()),floor_on_quality_mask=int((silent&~m.active).sum())))
def cell(m,mask):
    assert mask.shape==m.y.shape and mask.dtype==np.bool_
    u,v=np.nonzero(mask)
    if not len(u):return None
    ri=np.flatnonzero(mask.any(1));ci=np.flatnonzero(mask.any(0))
    y=m.y[u,v];i=u[y];j=v[y]
    pq=np.unique(i);pw=np.unique(j)
    empty=np.setdiff1d(ri,pq,assume_unique=True)
    strict=np.flatnonzero(mask.any(1)&~(mask&m.allowed).any(1))
    if m.private and (len(ri)<5 or 0<len(pq)<5):return None
    return NS(u=u,v=v,ri=ri,ci=ci,y=y,i=i,j=j,positive_rows=pq,positive_words=pw,empty=empty,strict=strict,
              sec=m.sec[ri].sum(),eligible=mask,disjoint=~(mask&m.allowed).any(1),ragged=len(u)!=len(ri)*len(ci))
def warn(m,i,j):
    k=[]
    if len(i)<12:k.append('under_12_events')
    if len(np.unique(j))<5:k.append('under_5_positive_terms')
    if len(np.unique(m.gid[i]))<5:k.append('under_5_positive_blocks')
    if len(i) and len(np.unique(i))<len(i):k.append('cooccurrence')
    return k
def rank_metrics(m,d,i,j,k):
    rr=d.ranks[k][i,j]
    assert (rr>0).all()
    count=np.bincount(j,minlength=m.m);ii=count>0
    r=dict(top1=int((rr==1).sum()),top5=int((rr<=5).sum()),top10=int((rr<=10).sum()),r1=avg(rr==1),r5=avg(rr<=5),
           r10=avg(rr<=10),mrr=avg(1./rr),median=float(np.median(rr)) if len(rr) else None,tied=int(d.ties[k][i,j].sum()))
    for a in (1,5):
        hit=np.bincount(j[rr<=a],minlength=m.m)
        r['macro_r'+str(a)]=avg(hit[ii]/count[ii])
    return r
def event_metrics(m,d,i,j):
    q=dict(n=len(i),terms=len(np.unique(j)),blocks=len(np.unique(m.gid[i])),rows=len(np.unique(i)),flags=warn(m,i,j))
    for k in RANKS:q[k]=rank_metrics(m,d,i,j,k)
    if d.marks is not None:
        marks=d.marks[i,j];den=np.bincount(j,minlength=m.m);num=np.bincount(j[marks],minlength=m.m)
        q['accept']=dict(hit=int(marks.sum()),recall=avg(marks),macro_recall=avg(num[den>0]/den[den>0]))
    return q
def conditional(n,hit,fp):
    q=counts(n,hit,fp)
    if not n:q['f1']=None
    return q
def alarm(m,fp,ii):
    if not len(ii) or m.private and len(ii)<5:return None
    seconds=m.sec[ii].sum();n=int(fp[ii].sum());bad=int((fp[ii]>0).sum())
    t=dict(rows=len(ii),hours=rounded(seconds/3600),fp=n,fp_hour=q8(n*3600,seconds),fp_rows=bad,
           fp_per_row=q8(n,len(ii)),fp_row_rate=q8(bad,len(ii)))
    if n==0:t.update(independent_zero_hour_upper95=q8(-math.log(.05)*3600,seconds),independent_zero_row_upper95=rounded(1-.05**(1/len(ii))))
    return t
def evaluate(m,d,x):
    q=event_metrics(m,d,x.i,x.j)
    q.update(rows=len(x.ri),terms=len(x.ci),blocks=len(np.unique(m.gid[x.ri])),pairs=len(x.y),n=int(x.y.sum()),
             positive_rows=len(x.positive_rows),positive_terms=len(x.positive_words),positive_blocks=len(np.unique(m.gid[x.i])),
             hours=rounded(x.sec/3600),ragged=x.ragged,prevalence=q8(x.y.sum(),len(x.y)))
    for k in RANKS:
        a=getattr(d,k)
        active=x.positive_words
        q[k]['ap']=rounded(ap8(x.y,a[x.u,x.v]))
        q[k]['macro_ap']=avg(ap8(m.y[x.eligible[:,j],j],a[x.eligible[:,j],j]) for j in active)
    if d.marks is not None:
        pos=m.y&x.eligible;dec=d.marks&x.eligible;fp=dec&~m.y;bad=fp.sum(1)
        tp=int((pos&dec).sum());mistakes=int(fp.sum())
        a=conditional(q['n'],tp,mistakes)
        a.update(alarm(m,bad,x.ri),false_positive_rate=q8(mistakes,len(x.y)-q['n']),unsupported=int((dec&~m.allowed).sum()),
                 unsupported_hour=q8((dec&~m.allowed).sum()*3600,x.sec),unsupported_rows=int((dec&~m.allowed).any(1).sum()),
                 positive_fp=int(bad[x.positive_rows].sum()),empty=alarm(m,bad,x.empty),strict_empty=alarm(m,bad,x.strict))
        if a['empty'] is not None:
            a['negative_alarm_rate']=a['empty']['fp_row_rate'];a['negative_fp_hour']=a['empty']['fp_hour']
        targeted=m.target&x.eligible
        if targeted.any() and not m.private:a.update(designated=int(targeted.sum()),designated_fp=int((targeted&dec).sum()),designated_rate=q8((targeted&dec).sum(),targeted.sum()))
        jj=x.positive_words;tpw=(pos&dec).sum(0)[jj];nw=pos.sum(0)[jj];pd=dec.sum(0)[jj];pp=pd>0
        a['macro']=dict(terms=len(jj),precision_defined=int(pp.sum()),precision=avg(tpw[pp]/pd[pp]),recall=avg(tpw/nw),
             f1=avg(2*tpw/(pd+nw)),only_fp_terms=int(((pos.sum(0)==0)&(dec.sum(0)>0)).sum()))
        q['accept']=a
    return q
def private_details(m,d):
    assert not m.private
    detail=[];records=[]
    for v,w in enumerate(m.words):
        z=m.y[:,v];ii=np.flatnonzero(z);p=dict(word=w,kind='new' if m.new[v] else 'factory',n=len(ii))
        for k in RANKS:
            p[k]=rank_metrics(m,d,ii,np.full(len(ii),v,int),k)
            p[k]['ap']=rounded(ap8(z,getattr(d,k)[:,v]))
        if d.marks is not None:
            pred=d.marks[:,v];tp=int((pred&z).sum());fp=int((pred&~z).sum())
            p['accept']=dict(**conditional(len(ii),tp,fp),fp_hour=q8(fp*3600,m.sec.sum()),
                        fp_per_row=q8(fp,m.n),unsupported=int((pred&~m.allowed[:,v]).sum()))
        detail.append(p)
    take=m.y if d.marks is None else m.y|d.marks
    for u,v in zip(*np.nonzero(take)):
        active=bool(m.y[u,v])
        z=dict(qid=m.qid[u],word=m.words[v],positive=active,allowed=bool(m.allowed[u,v]),designated=bool(m.target[u,v]),
               detected=None if d.marks is None else bool(d.marks[u,v]),time_s=None if d.silent[u] else round(float(d.t[u,v]),6),
               floor=bool(d.silent[u]),quality_excluded=not bool(m.active[u]))
        for k in RANKS:
            score=getattr(d,k)[u,v]
            z[k]=None if d.silent[u] else float(score)
            z[k+'_rank']=int((getattr(d,k)[u]>=score).sum())
        records.append(z)
    return dict(terms=detail,events=records)
