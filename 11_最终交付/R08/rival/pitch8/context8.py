"""Adversarial follow-up. The most frequent contexts were chosen after inspecting the training counts.
Do not infer pos/word sense labels. Test generalization when the immediate surroundings change.
"""
from pitchpair8 import *
from sklearn.linear_model import LogisticRegression
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as L
def conceal(m,pairs,f,txt):
    """Leave out the query speaker, close scripts, and position-specific adjacent characters.
    Each held-out matched pair is tested once, with and without the extra exclusions.
    """
    a,b=pairs.T
    people=m[a,1]
    scripts=[txt[int(i)] for i in np.r_[m[a,2],m[b,2]]]
    close=process.cdist(scripts,scripts,score_cutoff=.85,scorer=L.normalized_similarity,workers=1)
    reject=close.reshape(2,len(a),2,len(a)).max((0,2))>=.85
    reject|=people[:,None]==people[None,:]
    overlaps=np.zeros_like(reject)
    for u in (a,b):
        for pos in (5,6):
            v=m[u,pos]
            overlaps|=(v[:,None]==v[None,:])&(v[:,None]!=0)
    x=f['shape'][a]-f['shape'][b]
    n=f['nuisance'][a]-f['nuisance'][b]
    rel=f['height'][a]-f['height'][b]
    values=dict(shape=x,full_f0=np.c_[x,rel],nuisance=n,added=np.c_[n,x,rel],
                shift=f['shifted'][a]-f['shifted'][b],fixed=f['fixed'][a]-f['fixed'][b])
    answer={}
    for key,v in values.items():
        keep=np.isfinite(v).all(1)
        records=[]
        for i in np.flatnonzero(keep):
            usual=keep&~reject[i]
            strict=usual&~overlaps[i]
            if len(set(people[strict]))<6 or strict.sum()<12:continue
            r=[people[i],int(usual.sum()),int(strict.sum())]
            for mask in (usual,strict):
                x=v/(np.sqrt(np.mean(v[mask]**2,0)+.0001)*np.sqrt(v.shape[1]))
                gram=x[mask];sample=people[mask]
                sample_w=np.array([1./np.sum(sample==u) for u in sample]);sample_w/=sample_w.mean()
                model=LogisticRegression(fit_intercept=False,solver='lbfgs',max_iter=300,tol=.0001)
                model.fit(np.vstack([gram,-gram]),np.r_[np.ones(len(gram)),np.zeros(len(gram))],sample_weight=np.tile(sample_w,2))
                z=model.decision_function(x[i:i+1])[0]
                r.append(float(z>0)+.5*(z==0))
            records.append(r)
        if not records:continue
        a0=np.array(records);pg=np.unique(a0[:,0])
        score=np.stack([a0[a0[:,0]==g,3:].mean(0) for g in pg])
        answer[key]=dict(n=len(records),groups=len(pg),median_train=np.median(a0[:,1:3],0).round(3).tolist(),
              hit=score.mean(0).round(5).tolist(),all_incl_unscored=[len(keep),int(keep.sum())])
    return answer

def main():
    m,r,sid,txt=arrays()
    fx=features(m,r)
    out=dict(source=digest8(Path(__file__)),match=digest8(HERE/'pair8.json'),data=digest8(HERE/'data8.json'),items={})
    for label,left,focus in [('买卖','外','卖'),('右又','左','右'),('油又','','油')]:
        bad=(m[:,0]==ord(focus))&(m[:,5]==(ord(left) if left else -1))
        by,profile=pairs(m,sid,label,'matched')
        joined=np.concatenate(list(by.values()))
        before=bad[joined].any(1)
        stats=dict(groups=profile['groups'],matched=len(joined),excluded_bigram=left+focus if left else '',
                   full_count=int((m[:,0]==ord(focus)).sum()),full_in_bigram=int(bad.sum()),in_pairs=int(before.sum()),
                   withheld=conceal(m,joined,fx,txt))
        if left:
            clean={g:v[~bad[v].any(1)] for g,v in by.items()}
            clean={g:v for g,v in clean.items() if len(v)}
            stats['outside']=compare(m,sid,clean,fx)
        out['items'][label]=stats
        print('[CONTEXT]',label,stats['in_pairs'],stats['matched'],stats.get('outside',{}).get('shape',{}),
           {k:(v['n'],v['hit']) for k,v in stats['withheld'].items()})
    print('[DONE]',save8('context8.json',out))
if __name__=='__main__':main()
