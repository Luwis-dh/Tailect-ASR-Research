"""Fit and stress-test removal of linear source directions. CPU only, no score-driven choices."""
from assets import *
from build import features

METRIC=['content','source','conflict_content','exact']
MODES=['unchanged','erase8','equal8','random8','erase32']

def fit(data,rows,seed):
    # Equal center weighting for the two character positions. Estimate content effects
    # separately at position 1 and 2. Retain a common subspace to transform all frames.
    gids,wids,items=rows.T
    x=data[items].astype('float64')
    X=x.reshape(-1,x.shape[-1])
    mu=X.mean(0)
    x-=mu
    cov=X.T@X/len(X)
    centers=np.zeros((int(wids.max())+1,2,x.shape[-1]),np.float64)
    np.add.at(centers,wids,x)
    n=np.bincount(wids)
    centers/=n[:,None,None]
    assert n.min()>=8
    # Correction for finite support when subtracting each word's centroid.
    r=(x-centers[wids]).mean(1)/(1-1./n[wids,None])
    labels,gi,count=np.unique(gids,return_inverse=True,return_counts=True)
    means=np.zeros((len(labels),x.shape[-1]),np.float64)
    np.add.at(means,gi,r)
    means/=count[:,None]
    means-=means.mean(0)
    u=np.linalg.svd(means,full_matrices=False)[2].T[:,:32]
    rng=np.random.default_rng(seed)
    v=np.linalg.eigh(cov)[1]
    basis=v.T@u[:,:8]
    # Rotation by reflections within covariance eigenvectors preserves removed training variance.
    equal=[v@(rng.choice([-1.,1.],(len(v),1))*basis) for _ in range(8)]
    random=np.linalg.qr(rng.standard_normal((len(mu),8)),mode='reduced')[0]
    removed={};overlap={}
    operators={'unchanged':u[:,:0],'erase8':u[:,:8],'random8':random,'erase32':u}
    operators.update({'equal'+str(i):e for i,e in enumerate(equal)})
    for k,op in operators.items():
        assert np.allclose(op.T@op,np.eye(op.shape[-1]),atol=1e-9)
        removed[k]=float(np.trace(op.T@cov@op)/np.trace(cov))
        overlap[k]=float(np.sum((u[:,:8].T@op)**2)/8)
    assert max(abs(removed['erase8']-removed['equal'+str(i)]) for i in range(8))<1e-9
    summary=dict(variance_ratio=removed,overlap8=overlap,
                 group_residual_energy8=float(np.square(means@u[:,:8]).sum()/np.square(means).sum()))
    return mu,operators,summary

def dots(x,s,t):
    out=[]
    for b in range(0,len(s),2048):
        sl=slice(b,b+2048)
        out.append(np.einsum('ijk,ijk->i',x[s[sl]],x[t[sl]],dtype=np.float64))
    return np.concatenate(out)

def test(data,q,f,mu,operators):
    nq=len(q)
    # A,B from one source. X,Y from another. A,X have the same label, as do B,Y.
    a,b,x,y=q[:,2:].T
    c,d,z=f[:,2:].T
    src=np.concatenate([a,b,a,b,a,x,c,d])
    dst=np.concatenate([x,y,y,x,b,y,z,z])
    chosen=np.unique(np.r_[src,dst])
    s,t=np.searchsorted(chosen,src),np.searchsorted(chosen,dst)
    h=data[chosen].astype('float64')-mu
    base=dots(h,s,t)
    energy=np.einsum('ijk,ijk->i',h,h)
    def acc(*delta):
        z=np.stack(delta)
        return ((z>0)+.5*(z==0)).mean(0)
    def eval_op(op):
        if op.shape[1]:
            y=h@op
            norm=energy-np.einsum('ijk,ijk->i',y,y)
            x=base-dots(y,s,t)
        else:
            norm=energy
            x=base
        assert norm.min()>1e-9
        v=x/np.sqrt(norm[s]*norm[t])
        ax,by,ay,bx,ab,xy=v[:6*nq].reshape(6,nq)
        cz,dz=v[6*nq:].reshape(2,-1)
        return [acc(ax-bx,by-ay,ax-ay,by-bx),acc(xy-bx,xy-ay,ab-ay,ab-bx),
                acc(ax-xy,by-xy,ax-ab,by-ab),acc(cz-dz)]
    outputs={m:eval_op(o) for m,o in operators.items()}
    outputs['equal8']=[np.mean([outputs['equal'+str(j)][k] for j in range(8)],axis=0) for k in range(4)]
    # Raw individual matched controls retained for joint dispersion, no best-seed reporting.
    return outputs

def summarize(pair,score):
    # Paired multiplier bootstrap on sources, sampled within each fold. No independent-ABX assumption.
    rng=np.random.default_rng(SEED+52)
    key=np.sort(pair,axis=1)
    u,k,c=np.unique(key,axis=0,return_inverse=True,return_counts=True)
    mat=np.zeros((len(u),score.shape[1]),np.float64)
    np.add.at(mat,k.reshape(-1),score)
    mat/=c[:,None]
    m=mat.mean(0)
    bs=[]
    for batch in range(20):
        n=np.zeros((100,93),np.int32)
        for fold in range(3):
            n[:,fold::3]=rng.multinomial(31,np.full(31,1/31),size=100)
        w=n[:,u[:,0]]*n[:,u[:,1]]
        ok=w.sum(1)>0
        bs.append(w[ok]@mat/w[ok].sum(1)[:,None])
    b=np.concatenate(bs)
    def delta(i,j):
        return [float(m[i]-m[j])]+np.quantile(b[:,i]-b[:,j],[.025,.975]).tolist()
    mean={name:float(m[i]) for i,name in enumerate(MODES)}
    mean['equal8_range']=[float(np.min(m[len(MODES):])),float(np.max(m[len(MODES):]))]
    out=dict(n_pairs=len(u),n_trial=len(key),n_sources=len(np.unique(key)),mean=mean,
             erase_minus_base=delta(1,0),erase_minus_equal=delta(1,2),erase_minus_random=delta(1,3),
             stress_minus_base=delta(4,0))
    return out

def run():
    log('[START] ABX')
    z=np.load(D/'private_index.npz',allow_pickle=False)
    sampling=json.loads((D/'sampling.json').read_text())
    assert sampling['selection']==hashlib.sha256(b''.join(z[k].tobytes() for k in sorted(z.files))).hexdigest()
    assert sampling['anchors']==sha(D/'private_anchors.npy')
    feat=features()
    log('[PRINT] extract complete')
    meta={};effects={};tr={}
    for j,(layer,(lo,hi)) in enumerate(LAYERS.items()):
        data=feat[:,:,lo:hi]
        all_scores=defaultdict(list)
        pairs=defaultdict(list)
        meta[layer]=[]
        for fold in range(4):
            mu,operators,summary=fit(data,z['fit'+str(fold)],SEED+fold*109+j)
            meta[layer].append(summary)
            if fold==3:
                tr[layer+'_mean']=mu.astype('<f4')
                for mode in ('erase8','equal0','erase32'):
                    tr[layer+'_'+mode]=operators[mode].astype('<f4')
                continue
            q,f=z['quad'+str(fold)],z['full'+str(fold)]
            assert np.all(q[:,:2]%3==fold) and np.all(f[:,:2]%3==fold)
            assert np.all(z['fit'+str(fold)][:,0]%3!=fold)
            out=test(data,q,f,mu,operators)
            for k,name in enumerate(METRIC):
                pairs[name].append((q if k!=3 else f)[:,:2])
                all_scores[name].append(np.column_stack([out[mode][k] for mode in MODES+['equal'+str(m) for m in range(8)]]))
        effects[layer]={}
        for key in METRIC:
            s=summarize(np.concatenate(pairs[key]),np.concatenate(all_scores[key]))
            effects[layer][key]=s
            log('[METRIC]',layer,key,[round(s['mean'][m],4) for m in MODES])
    p=D/'private_projection.npz'
    if p.exists():
        old=np.load(p,allow_pickle=False)
        assert all(np.allclose(old[k],v,atol=1e-6) for k,v in tr.items())
    else:
        with p.open('xb') as out:
            np.savez(out,**tr)
    commit('geometry.json',meta)
    commit('abx.json',effects)
    log('[DONE] projection',sha(p))
if __name__=='__main__':
    run()
