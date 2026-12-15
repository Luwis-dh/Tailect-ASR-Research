"""Sensitivity analyses on old panels. No new model or prompt tuning."""
from detail8 import *
import rapidfuzz
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

def nearest(xs,ys):
    v=[]
    for j in range(0,len(xs),96):
        z=process.cdist(xs[j:j+96],ys,scorer=Levenshtein.normalized_similarity,score_cutoff=.8,workers=1)
        v.extend(z.max(axis=1))
    return np.array(v)

@njit(cache=False)
def joint_pooled(y,idx,last,multipliers,n):
    out=np.zeros(len(multipliers))
    for b in range(len(multipliers)):
        total=0;positive=0;cohort_pos=0;hit=0.
        for i in range(n):
            w=multipliers[b,idx[i]]
            total+=w
            if y[i]:
                positive+=w
                cohort_pos+=w
            if last[i] and cohort_pos>0:
                hit+=cohort_pos*positive/total
                cohort_pos=0
        if positive:out[b]=hit/positive
        else:out[b]=np.nan
    return out

def ap_boot(P,N,x,groups,counts):
    sel=P|N
    s=x[sel]
    o=(-s).argsort(kind='stable')
    y=P[sel][o]
    g=groups[np.where(sel)[0][o]]
    s=s[o]
    end=np.r_[s[:-1]!=s[1:],True]
    v=joint_pooled(y,g,end,counts,len(y))
    assert np.isclose(v[0],average_precision_score(y,s),atol=5e-7)
    return v

def summary(v):
    assert np.isfinite(v[0])
    return [round(float(z),6) for z in [v[0],*np.nanquantile(v[1:],[.025,.975])]]

def bootstrap(P,N,a,b,components):
    gr,idx=np.unique(components,return_inverse=True)
    m=len(gr)
    rng=np.random.default_rng(SEED+1)
    counts=np.vstack([np.ones(m,dtype='i'),rng.multinomial(m,[1/m]*m,999).astype('i')])
    x=ap_boot(P,N,a,idx,counts)
    y=ap_boot(P,N,b,idx,counts)
    return dict(clusters=m,replicates=int(np.isfinite(x[1:]).sum()),cca=summary(x),pca=summary(y),gain=summary(x-y))

def sensitivity():
    words,data=build()
    refs=[prev.norm(r['ref']) for r in inputs('learn')]
    out=dict(analysis=sha(Path(__file__)),scores=sha(HERE/'scan8.json'),rapidfuzz=rapidfuzz.__version__,
             seed=SEED+1,replicates=999,labels='group matching, or similarity >= 0.85 on canonical reference strings.')
    for part in ('fresh','cold'):
        d=parsed(part,words)
        rows=d['entries']
        P,N,H=[d[k] for k in ('P','N','H')]
        txt=[prev.norm(r['ref']) for r in rows]
        groups=np.array([r['group'] for r in rows])
        seen=np.array([bool(r['seen_learn']) for r in rows])
        known=np.array([bool(r['known']) for r in rows])
        prior=np.array([bool(r.get('in_prior',True)) for r in rows])
        sim=nearest(txt,refs)
        graph=process.cdist(txt,txt,scorer=Levenshtein.normalized_similarity,score_cutoff=.85,workers=1)>=.85
        dep=graph|(groups[:,None]==groups[None,:])
        nc,components=connected_components(csr_matrix(dep),directed=False)
        assert len(components)==len(txt)
        rec=dict(same=int((sim==1.).sum()),atleast_80=int((sim>=.80).sum()),atleast_85=int((sim>=.85).sum()),
                 atleast_90=int((sim>=.90).sum()),unique_text=len(set(txt)),near_pairs=int(np.triu(graph,1).sum()),
                 groups=len(set(groups)),components=nc,largest_component=max(Counter(components.tolist()).values()))
        methods=represented(data,part)
        a=methods['out_cca'][:,d['idx']]
        b=methods['out_pca'][:,d['idx']]
        for k,sel in {'all':np.ones(len(seen),bool),'new_voice':known&~seen,
              'new_voice_low_sim':known&~seen&(sim<.8),'no_prior_group':known&~prior&(sim<.8),
              'non_magic':np.array([r['source']!='magic' for r in rows])}.items():
            n=int(sel.sum())
            if n==0:continue
            m=int(P[sel].sum());q=P[sel]&~H[sel];r=N[sel]&~H[sel]
            record=dict(n=n,positive=m,negative=int(N[sel].sum()),miss=int(q.sum()))
            if m:record['pooled']=bootstrap(P[sel],N[sel],a[sel],b[sel],components[sel])
            if q.any():record['miss_only']=bootstrap(q,r,a[sel],b[sel],components[sel])
            rec[k]=record
            print('[METRIC]',part,k,n,m,record.get('pooled',{}).get('gain'),record.get('miss_only',{}).get('gain'))
        out[part]=rec
    print('[DONE]',write('cluster8.json',out))
if __name__=='__main__':sensitivity()
