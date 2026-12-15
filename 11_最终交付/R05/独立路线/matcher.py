"""D18/24 alignment with per-query false-match subtraction. CPU only. Indices in 13 Hz frames.
Functions for runtime speech search use features only, not labels or split-specific transcripts."""
from alignment import *

def normalize(x,mu,sd):
    return unit(((x-mu)/sd).clip(-4,4))

def project(q,b,layers):
    maps=[]
    for layer in layers:
        v=at(q,layer);u=at(b,layer)
        m=u.mean(0);sd=u.std(0).clip(.0001)
        maps.append((normalize(v,v.mean(0),sd),m,sd))
    return maps

def locate(z,idx):
    nq=idx.max()+1
    order=np.full((len(z),nq),-1,np.int32)
    best=np.full_like(order,-np.inf,np.float32)
    for k,j in enumerate(idx):
        win=z[:,k,0]>best[:,j]
        order[win,j]=k
        best[win,j]=z[win,k,0]
    loc=z[np.arange(len(z))[:,None],order,2:4].astype(np.int32)
    return best,loc

def run(maps,layers,idx,qcuts,b,t,beta=.6,chunk=96):
    def sim(batch):
        y=None
        for k,(query,m,s) in zip(layers,maps):
            a=query@normalize(at(batch,k),m,s).T
            if y is None:y=a
            else:y+=a
        return y/len(maps)
    a=sim(b)
    # Exactly as gating index 4, per-frame cue commonness discounted.
    base=np.quantile(a,.97,axis=1).astype(np.float32).mean()
    def correction(v):return v-beta*(np.quantile(v,.98,axis=0,keepdims=True).astype(np.float32)-base)
    raw=aligned(correction(a),qcuts,cuts(b))
    bg,_=locate(raw,idx)
    q98=np.quantile(bg,.98,axis=0).astype(np.float32)
    args=dict(qcuts=qcuts,idx=idx,beta=beta,base=base,layers=list(layers),q98=q98)
    for l,(q,m,s) in zip(layers,maps):args[f'q{l}']=q;args[f'm{l}']=m;args[f's{l}']=s
    if not t:return args,None,None
    scores=[];loc=[]
    for i in range(0,len(t),chunk):
        g=t[i:i+chunk]
        z=aligned(correction(sim(g)),qcuts,cuts(g))
        v,w=locate(z,idx)
        scores.append(v-q98)
        loc.append(w)
    return args,np.concatenate(scores),np.concatenate(loc)
def infer(bank,features):
    """features must be list of [T,5,1024] CPU tensors, layer order 6,12,18,21,24."""
    a=None
    for layer in bank['layers']:
        y=normalize(at(features,layer),bank[f'm{layer}'],bank[f's{layer}'])
        mat=bank[f'q{layer}']@y.T
        if a is None:a=mat
        else:a+=mat
    a/=len(bank['layers'])
    a-=float(bank['beta'])*(np.quantile(a,.98,axis=0,keepdims=True).astype(np.float32)-bank['base'])
    z=aligned(a,bank['qcuts'],cuts(features))
    v,w=locate(z,bank['idx'])
    return v-bank['q98'],w
def base(part):
    begin=time.time()
    q,idx=segments(read(part,'queries'),part,0,True)
    b=background();t=read(part,'inputs');layers=(18,24)
    maps=project(q,b,layers)
    bank,s,w=run(maps,layers,idx,cuts(q),b,t)
    f=HERE/(part+'.alt')
    np.savez(str(f)+'.bank.npz',**bank)
    np.save(str(f)+'.npy',s)
    np.save(str(f)+'.loc.npy',w)
    one,loc=infer(np.load(str(f)+'.bank.npz'),t[:3])
    np.testing.assert_allclose(one,s[:3],rtol=1e-4,atol=1e-5)
    assert np.array_equal(loc,w[:3])
    if part=='dev':
        from dev import score,truth
        print('[METRIC]',score(truth(),s))
    print('[DONE]',part,len(s),round(time.time()-begin,2))
if __name__=='__main__':base(sys.argv[1])
