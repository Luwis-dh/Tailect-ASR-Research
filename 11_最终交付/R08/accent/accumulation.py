"""Direct counterexample for the interpretation of weak source ABX. No identity labels saved."""
from assets import *
from build import similarity,features
from abx import fit
from heads import vectors,MODELS
SPEC='d4fee032112c1c439ba664f1c3fef755ef08104d531bb8c267d60261a38662ba'
SIZES=(1,4,8)

def sampling(z):
    d,_=train()
    items=z['items']
    def script(idx):
        return d[items[idx,0]]['ref']
    def word(idx):
        i,j=items[idx]
        return d[i]['ref'][j:j+2]
    sample={}
    for fold in range(3):
        pairs=defaultdict(list)
        for u,v,a,b,x,y in z['quad'+str(fold)]:
            pairs[u,v].extend([(a,x),(b,y)])
        ids=[]
        inputs=[]
        for key,selected in pairs.items():
            scripts=[]
            entries=[]
            vocab=set()
            for i,j in selected:
                w=word(i)
                assert w==word(j) and w not in vocab
                s,t=script(i),script(j)
                if any(similarity(r,k)>.70 for r in scripts for k in (s,t)):
                    continue
                assert similarity(s,t)<=.70
                scripts.extend([s,t])
                entries.append([i,j])
                vocab.add(w)
                if len(entries)==16:
                    break
            if len(entries)==16:
                assert len(set(scripts))==32
                ids.append(key)
                inputs.append(entries)
        sample[fold]=(np.array(ids),np.array(inputs))
        log('[PAIRS]',fold,len(ids))
    return sample

def outcomes(z,sample,data,seed,head):
    arrays=[]
    for fold,(pair,s) in sample.items():
        mu,ops,_=fit(data,z['fit'+str(fold)],SEED+seed+fold*109)
        u=ops['erase8']
        dirs=[u[:,:0],u[:,:2] if head else u,u if head else ops['erase32']]
        ids,ix=np.unique(s,return_inverse=True)
        ix=ix.reshape(s.shape)
        raw=data[ids].astype('float64')-mu
        values=[]
        for op in dirs:
            x=raw-(raw@op)@op.T
            x=x.reshape(len(ids),-1)
            x=x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)
            scores=[]
            for n in SIZES:
                lhs=x[ix[:,:n,0]].sum(1)-x[ix[:,:n,1]].sum(1)
                rhs=x[ix[:,8:8+n,0]].sum(1)-x[ix[:,8:8+n,1]].sum(1)
                margin=(lhs*rhs).sum(-1)
                scores.append((margin>0)+.5*(margin==0))
            values.append(np.stack(scores,axis=1))
        arrays.append(np.stack(values,1))
    return np.concatenate(arrays)

def describe(w,a):
    ans={}
    for i,mode in enumerate(['unchanged','main','strong']):
        m=a[:,i]
        dist=w@m
        means=m.mean(0)
        delta=w@(m-a[:,0])
        ans[mode]={str(n):dict(accuracy=float(means[j]),interval=np.quantile(dist[:,j],[.025,.975]).tolist(),
                               diff_vs_base=[float(means[j]-a[:,0,j].mean())]+np.quantile(delta[:,j],[.025,.975]).tolist()) for j,n in enumerate(SIZES)}
        ans[mode]['n8_minus_n1']=[float(means[2]-means[0])]+np.quantile(dist[:,2]-dist[:,0],[.025,.975]).tolist()
    return ans

def run():
    assert sha(D/'accumulation.md')==SPEC
    z=np.load(D/'private_index.npz',allow_pickle=False)
    sample=sampling(z)
    pairs=np.concatenate([p for p,s in sample.values()])
    rng=np.random.default_rng(SEED+52)
    n=np.zeros((2000,93),np.int32)
    for f in range(3):
        n[:,f::3]=rng.multinomial(31,np.full(31,1/31),size=2000)
    w=n[:,pairs[:,0]]*n[:,pairs[:,1]]
    w=w/w.sum(1)[:,None]
    result=dict(n_pair=len(pairs),n_source=len(np.unique(pairs)),n_pair_by_fold=[len(p) for p,s in sample.values()])
    feat=features()
    for j,(layer,(lo,hi)) in enumerate(LAYERS.items()):
        if layer not in ('E08','OUT','CTC'):
            continue
        a=outcomes(z,sample,feat[:,:,lo:hi],j,False)
        result[layer]=describe(w,a)
        log('[SOURCE]',layer,np.round(a.mean(0),4).tolist())
    del feat
    feat,_=vectors()
    for j,name in enumerate(MODELS):
        for k in range(2):
            layer=name+str(k)
            a=outcomes(z,sample,feat[name][:,:,k,:],500+j*5+k,True)
            result[layer]=describe(w,a)
            log('[SOURCE]',layer,np.round(a.mean(0),4).tolist())
    commit('accumulation.json',result)
    log('[DONE] accumulation')
if __name__=='__main__':
    run()
