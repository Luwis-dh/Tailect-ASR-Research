"""Exploratory supervised control. Within the clean training pool only, after the one-shot test.
Never used to rescore proxy. Target labels come from transcripts. No external dictionary is used.
"""
from pitchpair8 import *
from sklearn.linear_model import LogisticRegression
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as L

def assess(deltas,person,script):
    people=np.unique(person)
    if len(people)<8:return dict(n=len(person),groups=len(people))
    score={k:np.zeros(len(person)) for k in deltas}
    losses={k:np.zeros(len(person)) for k in deltas}
    rng=np.random.default_rng(SALT)
    # The two examples in every pair stay together. Labels are balanced by reversing the order.
    assignment={g:i%5 for i,g in enumerate(rng.permutation(people))}
    fold=np.array([assignment[g] for g in person])
    excluded=0
    for j in range(5):
        held=fold==j
        tr=~held
        compare=process.cdist(script.reshape(-1).tolist(),script[held].reshape(-1).tolist(),
              scorer=L.normalized_similarity,score_cutoff=.85,workers=1)
        same=compare.max(1).reshape(-1,2).max(1)>=.85
        excluded+=int(np.sum(same&tr))
        tr=tr&~same
        assert set(person[tr]).isdisjoint(set(person[held])) and np.any(tr)
        for key,a in deltas.items():
            if key in ('context','context_f0'):
                first=deltas['nuisance'].shape[1];last=deltas['context'].shape[1]
                idx=np.argsort(-np.abs(a[tr,first:last]).sum(0),kind='stable')[:80]
                a=np.c_[a[:,:first],a[:,first+idx],a[:,last:]]
            rms=np.sqrt(np.mean(a[tr]*a[tr],0)+1e-4)
            # Approximate unit expected energy for each complete feature set.
            x=(a/rms)/np.sqrt(a.shape[1])
            xx=np.vstack([x[tr],-x[tr]])
            y=np.r_[np.ones(tr.sum()),np.zeros(tr.sum())]
            h=LogisticRegression(C=1.,fit_intercept=False,solver='lbfgs',max_iter=300,tol=.0001)
            w=np.array([1./sum(person[tr]==k) for k in person[tr]])
            w/=w.mean()
            h.fit(xx,y,sample_weight=np.r_[w,w])
            logits=h.decision_function(x[held])
            score[key][held]=(logits>0)+.5*(logits==0)
            losses[key][held]=np.logaddexp(0.,-logits)
    weights=rng.multinomial(len(people),[1./len(people)]*len(people),1999)/len(people)
    def means(z):return np.array([z[person==k].mean() for k in people])
    def intervals(z):
        m=means(z)
        return [round(float(x),5) for x in [m.mean(),*np.quantile(weights@m,[.025,.975])]]
    result=dict(groups=len(people),pairs=len(person),comparisons_excluded=excluded,metrics={})
    for k,s in score.items():
        anchor='nuisance' if k not in ('context','context_f0') else 'context'
        result['metrics'][k]=dict(hit=intervals(s),gain=intervals(s-score[anchor]),
                logloss=intervals(losses[k]),delta_loss=intervals(losses[k]-losses[anchor]))
    return result
def main():
    m,r,sid,txt=arrays();f=features(m,r)
    out=dict(script=digest8(Path(__file__)),original=digest8(HERE/'pair8.json'),method='5-way speaker holdout, .85 script exclusion',sets={})
    rows=[{'l':str(int(u)),'r':str(int(v))} for u,v in m[:,5:7]]
    for label in PAIRS:
        by,_=pairs(m,sid,label,'matched')
        pair=np.concatenate(list(by.values()))
        a,b=pair.T
        key=m[a,1]
        ctx=DictVectorizer().fit_transform([rows[j] for j in np.r_[a,b]])
        diff=(ctx[:len(a)]-ctx[len(a):]).toarray()
        # Only retain the 80 frequent flanks for memory and to limit the influence of hapaxes.
        context=diff
        nuisance=f['nuisance'][a]-f['nuisance'][b]
        shape=f['shape'][a]-f['shape'][b]
        level=f['height'][a]-f['height'][b]
        fields={'nuisance':nuisance,'shape':shape,'f0':np.c_[shape,level],
                'nuisance_f0':np.c_[nuisance,shape,level],
                'context':np.c_[nuisance,context],'context_f0':np.c_[nuisance,context,shape,level]}
        script=np.array([[txt[int(i)],txt[int(j)]] for i,j in zip(m[a,2],m[b,2])])
        stats=assess(fields,key,script)
        out['sets'][label]=stats
        print('[FIT]',label,len(by),{k:v['hit'][0] for k,v in stats.get('metrics',{}).items()},stats.get('metrics',{}).get('nuisance_f0',{}).get('gain'))
    print('[DONE]',save8('fit8.json',out))
if __name__=='__main__':main()
