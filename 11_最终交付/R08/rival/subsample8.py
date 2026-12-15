"""Training-only follow-up. Size- and speaker-matched random exclusions.
Runs beside the original pitch8 folder, writes only subsample8.json in the current directory.
"""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
P=ROOT/'pitch8'
sys.path.insert(0,str(P))
from pitchpair8 import arrays,features,pairs,digest8,SALT
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as L
from scipy.special import expit
import numpy as np

DRAWS=199
def forward(x,sel,person,testi):
    # Equivalent to symmetric, no-intercept, unit L2 logistic regression.
    # Person counts are exactly matched within each control, whole and strict use their own counts.
    x=x.astype('f8')
    mask=sel.astype(float)
    count=mask.sum(1,keepdims=True)
    onehot=(person[:,None]==np.unique(person)[None,:]).astype('f8')
    pop=(mask@onehot)@onehot.T
    freq=mask/pop.clip(1)
    w=2*freq*count/freq.sum(1,keepdims=True)
    scale=np.sqrt((mask@(x*x))/count+.0001)*np.sqrt(x.shape[1])
    a=x[None,:,:]/scale[:,None,:]
    t=a.transpose(0,2,1)
    eye=np.eye(x.shape[1])[None,:,:]
    beta=np.zeros((len(a),x.shape[1],1))
    for _ in range(12):
        q=expit(-(a@beta)[:,:,0])
        grad=beta-t@(w*q)[:,:,None]
        h=eye+t@(a*(w*q*(1.-q))[:,:,None])
        delta=np.linalg.solve(h,grad)
        beta-=delta
        if np.max(np.abs(delta))<1.e-7:break
    assert np.max(np.abs(delta))<1.e-6
    z=(a[:,testi:testi+1,:]@beta)[:,0,0]
    return (z>0)+.5*(z==0)

def assess(m,sid,fx,txt,label,base):
    by,profile=pairs(m,sid,label,'matched')
    a,b=np.concatenate(list(by.values())).T
    people=m[a,1]
    scripts=[txt[int(i)] for i in np.r_[m[a,2],m[b,2]]]
    close=process.cdist(scripts,scripts,score_cutoff=.85,scorer=L.normalized_similarity,workers=1)
    reject=close.reshape(2,len(a),2,len(a)).max((0,2))>=.85
    reject|=people[:,None]==people[None,:]
    clash=np.zeros_like(reject)
    for u in (a,b):
        for pos in (5,6):
            v=m[u,pos]
            clash|=(v[:,None]==v[None,:])&(v[:,None]!=0)
    x=fx['shape'][a]-fx['shape'][b]
    n=fx['nuisance'][a]-fx['nuisance'][b]
    rel=fx['height'][a]-fx['height'][b]
    fields=dict(shape=x,nuisance=n,added=np.c_[n,x,rel])
    rng=np.random.default_rng(SALT+1803)
    trials={k:[] for k in fields}
    groups=np.unique(people)
    count=[]
    for i in range(len(a)):
        full=~reject[i]
        strict=full&~clash[i]
        assert len(np.unique(people[strict]))>=6 and strict.sum()>=12
        samples=np.zeros((DRAWS,len(a)),bool)
        for g in groups:
            ix=np.flatnonzero(full&(people==g))
            size=int(strict[ix].sum())
            if size==len(ix):samples[:,ix]=True
            elif size:
                perm=rng.random((DRAWS,len(ix))).argsort(1)
                samples[np.arange(DRAWS)[:,None],ix[perm[:,:size]]]=True
            assert np.all(samples[:,ix].sum(1)==size)
        assert not samples[:,reject[i]].any()
        n_same=(samples&clash[i]).sum(1)
        count.append([full.sum(),strict.sum(),n_same.mean()])
        sel=np.vstack([full,strict,samples])
        for key,v in fields.items():
            trials[key].append(forward(v,sel,people,i))
    report=dict(pairs=len(a),speakers=len(groups),mean_train=np.mean(count,0).round(4).tolist(),results={})
    weights=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),1999)/len(groups)
    for key,rows in trials.items():
        y=np.asarray(rows)
        per=np.stack([y[people==p].mean(0) for p in groups])
        out=per.mean(0);full,strict=out[:2];draw=out[2:]
        gain=per[:,1]-per[:,2:].mean(1)
        ref=base[label]['withheld'][key]
        drift=np.abs(out[:2]-ref['hit'])
        report['results'][key]=dict(full=float(full.round(6)),strict=float(strict.round(6)),
            original=ref['hit'],max_drift=float(drift.max().round(6)),random_mean=float(draw.mean().round(6)),
            random_spread=np.quantile(draw,[.025,.975]).round(6).tolist(),
            strict_minus_random=float(gain.mean().round(6)),
            held_person_spread=np.quantile(weights@gain,[.025,.975]).round(6).tolist(),
            draws_le_strict=int((draw<=strict+1.e-12).sum()))
    return report
def main():
    assert __debug__
    m,r,sid,txt=arrays()
    fx=features(m,r)
    src=P/'context8.json'
    base=json.loads(src.read_text())['items']
    result=dict(code=digest8(Path(__file__)),input=digest8(src),records=digest8(P/'records8.npz'),
        draws=DRAWS,seed=SALT+1803,labels={})
    for label in ('买卖','油又','右又'):
        result['labels'][label]=assess(m,sid,fx,txt,label,base)
        print(label,result['labels'][label]['results']['shape'],flush=True)
    for obj in result['labels'].values():
        for item in obj['results'].values():
            assert item['max_drift']<.025,item
    dst=Path.cwd()/'subsample8.json'
    payload=(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()
    if dst.exists():assert dst.read_bytes()==payload
    else:
        with dst.open('xb') as f:f.write(payload)
    print('[DONE]',len(payload),digest8(dst))
if __name__=='__main__':main()
