"""No IO other than caller-supplied numeric matrices / text rows. Summaries never contain labels or examples."""
from natbase8 import *
import numpy as np
from types import SimpleNamespace as NS
LEVELS=('write','accept','review','all_states')
STATES=('写入','原稿已有','待听','保持原稿')
HISTORY={'参与选字':'写入','原解码已听到':'原稿已有','近音待听':'待听'}
MODELS=('v51','r06','r07','r08','script','swap')
ACOUSTIC=('r07','primary','swap')
def ratio(a,b):return round(float(a/b),8) if b else None
def number(x):return float(round(float(x),8))
def access(g,tags,parts):
    n=len(g);m=len(tags);terms=sorted(v['word'] for v in tags)
    seq=sorted(tags,key=lambda v:v['word'])
    q=[str(r['id']) for r in g];gid=np.array([r['group'] for r in g])
    sec=np.array([z['sec'] for z in g],dtype=float)
    assert len(set(terms))==m and len(set(q))==n and (sec>0).all() and np.isfinite(sec).all()
    y=np.array([[w in r['ref'] for w in terms] for r in g],dtype=bool)
    assert np.array_equal(y.any(0),np.array([v['pos'] for v in seq]))
    paired=np.array([v['matched'] for v in seq])
    assert np.array_equal(np.unique(paired),np.arange(m//2))
    for i in set(paired):
        assert (paired==i).sum()==2 and y[:,paired==i].any(0).sum()==1
    m0=NS(n=n,m=m,words=terms,by={w:j for j,w in enumerate(terms)},qid=q,gid=gid,paired=paired,
          sec=sec,y=y,chars=np.array([len(z['ref']) for z in g],int),pos=y.any(1))
    m0.slices={k:np.asarray(v,dtype=int) for k,v in parts.items()}
    m0.slices.update(annotated=np.flatnonzero(m0.pos),no_annotation=np.flatnonzero(~m0.pos))
    m0.form=dict(all=np.ones(m,bool),lexicon=np.array([z['grade']>0 for z in seq]),strong=np.array([z['grade']==2 for z in seq]),
        weak=np.array([z['grade']==0 for z in seq]),two=np.array([len(w)==2 for w in terms]),
        longer=np.array([len(w)>2 for w in terms]),edge=np.array([z['edge'] for z in seq]),
        interior=np.array([not z['edge'] for z in seq]),repeated_source=np.array([z['sources']>1 for z in seq]),
        singleton_source=np.array([z['sources']==1 for z in seq]),frequency1=np.array([z['freq']==1 for z in seq]),
        frequency2to5=np.array([2<=z['freq']<=5 for z in seq]),positive_terms=y.any(0),negative_terms=~y.any(0))
    return m0
def cells(m):
    sections=[]
    for k,ii in m.slices.items():sections.append((k,ii,np.arange(m.m)))
    for k,jj in m.form.items():
        if not jj.any() or jj.all():continue
        for s in (['all','strict'] if k in ('weak','lexicon','negative_terms','positive_terms') else ['all']):
            sections.append((s+'+'+k,m.slices[s],np.flatnonzero(jj)))
    for tag,i,j in sections:
        if len(i)<5 or len(set(m.gid[i]))<5 or len(j)<5:continue
        y=m.y[np.ix_(i,j)];r=y.any(1)
        if r.any() and (r.sum()<5 or len(set(m.gid[i][r]))<5):continue
        if not r.any() and tag not in ['no_annotation','all+negative_terms','strict+negative_terms']:continue
        # No outcome-driven filtering. A valid cell is retained even if no word is found.
        yield tag,NS(i=i,j=j,y=y,sec=m.sec[i],ix=np.ix_(i,j),r=r,groups=m.gid[i])
def text_pipeline(g,m,path,key):
    data=rows(path)
    by={str(z['id']):z for z in data}
    assert len(data)==len(by)==m.n and set(by)==set(m.qid)
    controls=key in ('r07','r08','script','swap')
    flags={'hits' in z for z in data}
    if controls:assert len(flags)==1
    track=controls and True in flags
    if track:assert all(isinstance(z['hits'],list) for z in data)
    mentions={'literal':np.zeros_like(m.y)}
    if track:mentions.update({l:np.zeros_like(m.y) for l in LEVELS})
    err=[];complete=[];blank=[];length=[];dur=[];time=[];peak=[];bad=[];window=[];marks=[]
    for i,z in enumerate(g):
        row=by[m.qid[i]]
        assert isinstance(row['text'],str)
        t=norm(row['text']);r=z['ref']
        assert type(row.get('complete')) is bool
        err.append(int(L.distance(r,t)));complete.append(row['complete']);blank.append(not t);length.append(len(t))
        perf=row.get('perf',{})
        if perf:
            assert all(math.isfinite(perf[k]) and perf[k]>=0 for k in ('duration','time','peak'))
            assert abs(perf['duration']-m.sec[i])<=.120001
            dur.append(perf['duration']);time.append(perf['time']);peak.append(perf['peak'])
        found={w for w in m.words if w in t}
        for w in found:mentions['literal'][i,m.by[w]]=True
        miss=0;invalid=0;cnt=0
        if track:
            for v in row['hits']:
                w=v['word'];stage=v.get('state') or HISTORY.get(v.get('reason'))
                assert w in m.by and stage in STATES
                for l in LEVELS[STATES.index(stage):]:mentions[l][i,m.by[w]]=True
                cnt+=1
                if stage=='写入' and w not in found:miss+=1
                if 'start' in v or 'end' in v:
                    a=float(v['start']);b=float(v['end'])
                    invalid+=int(not (0<=a<b<=m.sec[i]+.080001))
        bad.append(miss);window.append(invalid);marks.append(cnt)
    performance=None
    if time:
        assert len(time)==m.n and sum(dur)>0
        performance=dict(seconds=number(sum(time)),rtf=ratio(sum(time),sum(dur)),peak_mib=int(max(peak)),q50_95=[number(v) for v in np.quantile(time,[.5,.95])])
    return NS(err=np.asarray(err),complete=np.asarray(complete),blank=np.asarray(blank),chars=np.asarray(length),
              mentions=mentions,performance=performance,bad=np.array(bad),window=np.array(window),marks=np.array(marks))
def perm(a,keys):
    assert a.dtype.kind in 'SU' and a.shape==(len(keys),)
    labels=[x.decode('utf8') if isinstance(x,bytes) else str(x) for x in a]
    assert len(set(labels))==len(keys) and set(labels)==set(keys)
    by={k:i for i,k in enumerate(labels)}
    return np.array([by[k] for k in keys])
def acoustic_pipeline(m,path,threshold):
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)=={'raw','score','t','rid','qid'} and len(z.files)==5
        i=perm(z['qid'],m.qid);j=perm(z['rid'],m.words)
        def field(k):
            v=z[k]
            assert v.dtype.kind=='f' and v.shape==m.y.shape and np.isfinite(v).all()
            return v[np.ix_(i,j)].astype('d')
        raw,score,t=map(field,('raw','score','t'))
    assert (t>=0).all() and (t<=m.sec[:,None]+.120001).all()
    silent=(raw==-50).all(1)&(score==-50).all(1)&(t==0).all(1)
    assert not silent.all()
    rank={};ties={}
    for k,v in [('raw',raw),('score',score)]:
        assert (np.ptp(v[~silent],axis=0)>0).all() and (np.ptp(v[~silent],axis=1)>0).all()
        v[silent]=-np.inf
        pi,pj=np.nonzero(m.y)
        rank[k]=np.zeros_like(v,int);ties[k]=np.zeros_like(m.y)
        rank[k][pi,pj]=(v[pi]>=v[pi,pj,None]).sum(1)
        ties[k][pi,pj]=(v[pi]==v[pi,pj,None]).sum(1)>1
    if threshold is not None:assert math.isfinite(threshold)
    return NS(raw=raw,score=score,rank=rank,ties=ties,silent=silent,cut=threshold,
              pred=None if threshold is None else (score>=threshold)&~silent[:,None],
              alignment=dict(query_reordered=int((i!=np.arange(m.n)).sum()),reference_reordered=int((j!=np.arange(m.m)).sum())))
def ap(y,s):
    y=y.ravel();s=s.ravel()
    if not y.any():return None
    ix=np.argsort(-s,kind='stable')
    z=s[ix];p=y[ix].cumsum();last=np.r_[z[:-1]!=z[1:],True]
    return number((np.diff(np.r_[0,p[last]])*p[last]/(np.flatnonzero(last)+1)).sum()/y.sum())
def stats(cell,labels):
    y=cell.y;pred=labels[cell.ix]
    hits=y&pred;extra=~y&pred
    n=int(y.sum());tp=int(hits.sum());fp=int(extra.sum());hours=cell.sec.sum()/3600.
    positive=y.any(0)
    out=dict(tp=tp,fp=fp,fn=n-tp,pred=tp+fp,fp_rows=int(extra.any(1).sum()),fp_per_hour=ratio(fp,hours),
             fp_per_segment=ratio(fp,len(cell.i)),row_flag_rate=ratio(extra.any(1).sum(),len(cell.i)),
             precision=ratio(tp,tp+fp),recall=ratio(tp,n),f1=ratio(2*tp,n+tp+fp) if n else None)
    if positive.sum()>=5:
        r=(hits.sum(0)[positive]/y.sum(0)[positive]);d=y.sum(0)[positive]+pred.sum(0)[positive]
        out.update(macro_recall=number(r.mean()),macro_f1=number((2*hits.sum(0)[positive]/d).mean()))
    if n and not tp:out['zero_upper95_independent_events']=number(1-.05**(1/n))
    return out
def retrieval(cell,a):
    y=cell.y;out=dict(floor=int(a.silent[cell.i].sum()))
    if a.pred is not None:out['reported']=stats(cell,a.pred)
    if y.any():
        for k in ('raw','score'):
            r=a.rank[k][cell.ix][y];scores=getattr(a,k)[cell.ix]
            d=dict(ap=ap(y,scores),top1=int((r==1).sum()),top5=int((r<=5).sum()),mrr=number(np.mean(1/r)),
                   median=number(np.median(r)),ties=int(a.ties[k][cell.ix].sum()))
            if y.any(0).sum()>=5:
                d['macro_ap']=number(np.mean([ap(y[:,j],scores[:,j]) for j in np.flatnonzero(y.any(0))]))
            out[k]=d
    return out
def transcript(m,c,a):
    i=c.i
    out={k:stats(c,v) for k,v in a.mentions.items()}
    if len(c.j)==m.m:
        out['transcript']=dict(cer=ratio(a.err[i].sum(),m.chars[i].sum()),errors=int(a.err[i].sum()),
                exact=int((a.err[i]==0).sum()),incomplete=int((~a.complete[i]).sum()),blank=int(a.blank[i].sum()),
                predicted_chars=int(a.chars[i].sum()),windows_bad=int(a.window[i].sum()),writes_absent=int(a.bad[i].sum()),
                marker_count=int(a.marks[i].sum()))
    return out
def change(cell,first,second):
    a=first[cell.ix];b=second[cell.ix];y=cell.y
    return dict(gain=int((y&b&~a).sum()),loss=int((y&a&~b).sum()),
                extra=int((~y&b&~a).sum()),removed=int((~y&a&~b).sum()),
                net_hits=int((y&b).sum()-(y&a).sum()),net_fp=int((~y&b).sum()-(~y&a).sum()))
def compare(c,t,d):
    out={}
    for name in ('v51','r06','r07','script','swap'):
        a=t[name];b=t['r08']
        part={k:change(c,a.mentions[k],b.mentions[k]) for k in sorted(a.mentions.keys()&b.mentions.keys())}
        part['delta_errors']=int(b.err[c.i].sum()-a.err[c.i].sum())
        out['text_minus_'+name]=part
    for name in ('r07','swap'):
        a=d[name];b=d['primary'];v={}
        if c.y.any():
            for k in ('raw','score'):
                for z in (1,5):
                    u=c.y&(a.rank[k][c.ix]<=z);w=c.y&(b.rank[k][c.ix]<=z)
                    v[k+'_top'+str(z)]=dict(gain=int((w&~u).sum()),loss=int((u&~w).sum()))
        if a.pred is not None and b.pred is not None:v['reported']=change(c,a.pred,b.pred)
        if v:out['sound_minus_'+name]=v
    return out
def bounds(v):
    v=np.asarray(v);v=v[np.isfinite(v)]
    if len(v)<1000:return None
    return [number(z) for z in np.quantile(v,[.025,.975])]
def intervals(m,c,t,d,axis):
    # Re-sample whole source blocks, or complete matched positive/negative term pairs.
    # The ranking itself is always over the full fixed bank, even under word resampling.
    if axis=='block':labels=c.groups;v=0
    else:labels=m.paired[c.j];v=1
    groups,inv=np.unique(labels,return_inverse=True)
    y=c.y
    represented={inv[j] for j in np.flatnonzero(y.any(1-v))}
    if len(represented)<5:return None
    rng=np.random.default_rng(814812+v)
    w=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=3000).astype('d')
    def pack(a):
        z=a.sum(axis=1-v)
        return np.bincount(inv,z,minlength=len(groups))
    def sums(a):return w@pack(a)
    n=sums(y)
    def safe(a,b):return np.divide(a,b,out=np.full_like(a,np.nan,dtype='d'),where=b!=0)
    def seq(a):return w@np.bincount(inv,a[c.i],minlength=len(groups))
    seconds=seq(m.sec) if not v else c.sec.sum()
    def row(b):
        p=b[c.ix];h=sums(p&y);fp=sums(p&~y)
        return dict(recall=safe(h,n),fp_hour=fp*3600./seconds,f1=safe(2*h,n+h+fp))
    terms={}
    for k,u in t.items():
        terms[k]=row(u.mentions['literal'])
        if not v:terms[k]['cer']=safe(seq(u.err),seq(m.chars))
    sound={}
    for k,u in d.items():
        sound[k]=dict(top1=safe(sums((u.rank['score'][c.ix]==1)&y),n),
                      top5=safe(sums((u.rank['score'][c.ix]<=5)&y),n))
        if u.pred is not None:sound[k].update(row(u.pred))
    out={}
    for prefix,bag,main in [('text',terms,'r08'),('sound',sound,'primary')]:
        for k,arr in bag.items():
            if k==main:continue
            out[prefix+'_minus_'+k]={z:bounds(bag[main][z]-arr[z]) for z in sorted(arr.keys()&bag[main].keys())}
    return out
def evaluate(m,t,d):
    assert set(t)==set(MODELS) and set(d)==set(ACOUSTIC)
    out={}
    for tag,c in cells(m):
        item=dict(n=len(c.i),labels=len(c.j),pairs=int(c.y.size),groups=len(set(c.groups)),
               sec=number(sum(c.sec)),events=int(c.y.sum()),positive_segments=int(c.r.sum()),
               positive_groups=len(set(c.groups[c.r])),positive_terms=int(c.y.any(0).sum()),
               asr={k:transcript(m,c,a) for k,a in t.items()},sound={k:retrieval(c,b) for k,b in d.items()})
        if len(c.j)==m.m:
            item['chars']=int(m.chars[c.i].sum())
            item['changes']=compare(c,t,d)
            if c.r.any() and tag in ('all','strict','clear'):
                item['ci95']={name:intervals(m,c,t,d,name) for name in ('block','matched')}
        out[tag]=item
    return out
