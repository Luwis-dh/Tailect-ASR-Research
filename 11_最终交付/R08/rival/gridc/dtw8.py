"""Speech-only subsequence DTW challenges. No tuning on labels or additional training.
Compare whitened hearB encodings and sparse nonblank CTC posterior affinities.
"""
from ceval8 import *
from collections import defaultdict
from tapes8 import getctc
from scipy import sparse
from numba import njit
@njit(cache=False)
def align(sim,bounds,starts,rev=False):
    # Free search start and end. The complete teacher is consumed exactly once.
    out=np.empty((len(starts)-1,len(bounds)-1),np.float32)
    where=np.empty_like(out)
    for i in range(len(starts)-1):
        l=starts[i];r=starts[i+1]
        n=r-l
        prev=np.empty(n+1,np.float32);line=np.empty(n+1,np.float32)
        begin=np.empty(n+1,np.int64);pos=np.empty(n+1,np.int64)
        for j in range(len(bounds)-1):
            a=bounds[j];b=bounds[j+1]
            prev[:]=0.
            for k in range(n+1):begin[k]=k
            for f in range(b-a):
                x=b-f-1 if rev else a+f
                line[0]=1.e6;pos[0]=0
                for k in range(1,n+1):
                    cost=1.-min(1.,sim[x,l+k-1])
                    val=prev[k-1];first=begin[k-1]
                    if prev[k]+.10<val:val=prev[k]+.10;first=begin[k]
                    if line[k-1]+.10<val:val=line[k-1]+.10;first=pos[k-1]
                    line[k]=cost+val;pos[k]=first
                prev,line=line,prev
                begin,pos=pos,begin
            stop=1
            for k in range(2,n+1):
                if prev[k]<prev[stop]:stop=k
            out[i,j]=1.-prev[stop]/(b-a)
            where[i,j]=(begin[stop]+stop-1)*.5
    return out,where
def naive(s):
    p=np.zeros(s.shape[1]+1)
    for row in s:
        t=np.zeros_like(p);t[0]=1e6
        for j,u in enumerate(row):
            t[j+1]=1.-min(1.,float(u))+min(p[j],p[j+1]+.10,t[j]+.10)
        p=t
    return 1.-min(p[1:])/len(s)
def selftest():
    m=np.random.default_rng(8001).uniform(-1.,1.,(19,64)).astype('f')
    a=np.array([0,2,5,15,19]);b=np.array([0,1,16,21,64])
    for rev in (False,True):
        v,t=align(m,a,b,rev)
        for i in range(len(b)-1):
            for j in range(len(a)-1):
                x=m[a[j]:a[j+1],b[i]:b[i+1]]
                assert abs(naive(x[::-1] if rev else x)-v[i,j])<.00001
                assert 0<=t[i,j]<(b[i+1]-b[i])
    known=np.eye(5,dtype='f')[:,[1,1,3,0,1,2,3,4,3,1]]
    v,t=align(known,np.array([0,5]),np.array([0,10]))
    assert float(v[0,0])==1 and float(t[0,0])==5
def project(x,head,mu,sd):
    raw=torch.nn.functional.normalize((x.float()-mu)/sd,dim=-1).numpy()
    values=[];columns=[];covered=[]
    for a in x.float().split(512):
        prob=head(a)[:,1:].softmax(-1)
        top,ix=prob.topk(32,dim=-1)
        mass=top.sum(-1)
        values.append(torch.sqrt(top/mass[:,None]).numpy());columns.append(ix.int().numpy());covered.append(mass.numpy())
    ptr=np.arange(len(x)+1,dtype=np.int32)*32
    matrix=sparse.csr_matrix((np.concatenate(values).ravel(),np.concatenate(columns).ravel(),ptr),
                          shape=(len(x),prob.size(1)))
    return raw,matrix,np.concatenate(covered)
def offsets(xs):return np.cumsum([0]+list(map(len,xs))).astype(np.int64)
def search(query,refs,head,mu,sd,reverse=False):
    ru,rv,rm=project(torch.cat(refs),head,mu,sd)
    rv=rv.tocsr()
    desc=offsets(refs)
    seq=defaultdict(list);masses=[]
    for i in range(0,len(query),38):
        xs=query[i:i+38];rs=offsets(xs)
        u,v,m=project(torch.cat(xs),head,mu,sd)
        masses.append(m)
        direct=ru@u.T
        prob=(rv@v.T).toarray()
        for key,sim in [('hear',direct),('ctc',prob)]:
            z=np.ascontiguousarray(sim,dtype=np.float32)
            seq[key].append(align(z,desc,rs,False))
            if reverse:seq[key+'_rev'].append(align(z,desc,rs,True))
    stats=dict(template=np.quantile(rm,[.1,.5,.9]).round(5).tolist(),
        query=np.quantile(np.concatenate(masses),[.1,.5,.9]).round(5).tolist())
    return {k:[np.concatenate(p,axis=0) for p in zip(*rows)] for k,rows in seq.items()},stats
@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    tic=time.monotonic()
    selftest()
    note('[CHECK]',round(time.monotonic()-tic,1))
    _,head,chars=getctc('hearB','cpu')
    bg=checkbg()
    pool=torch.cat(bg).float()
    mu=pool.mean(0);sd=pool.std(0).clamp_min(.05)
    nb=np.asarray(list(map(len,bg)))
    out=dict(source=digest(Path(__file__)),scoring=digest(HERE/'ceval8.py'),head=digest(D/'hearB.pt'),
        pooling='all 1024 shared background utterances, featurewise mean and standard deviation',
        ctc='nonblank softmax, top 32, renormalize, square-root vector',gap=.1,sets={})
    for p in ('proxy','cold'):
        w,rt,xs,v,y=material('hearB',p)
        query,meta=search(xs,rt,head,mu,sd,True)
        support,bgm=search(bg,rt,head,mu,sd)
        note('[DATA]',p,meta,round(time.monotonic()-tic,1))
        spans=positions(w,xs,v,y)[0] if p=='proxy' else None
        ns=np.asarray(list(map(len,xs)));nr=np.asarray(list(map(len,rt)))
        record=dict(retained=meta,background=bgm,methods={})
        for key in ('hear','ctc'):
            a,t=query[key];b=support[key][0]
            record['methods'][key+'_rev']=summary(query[key+'_rev'][0],y)
            for mode in ('raw','adjusted'):
                u,z=corrected(a,b,ns,nb,mode)
                r=stats(u,z,t,v,y,w,ns,nb,nr,p,spans)
                record['methods'][key+'_'+mode]=r
                note('[DTW]',p,key,mode,r['all'],r['time']['all'])
        out['sets'][p]=record
    note('[DONE]',round(time.monotonic()-tic,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    write('dtw8.json',out)
if __name__=='__main__':main()
