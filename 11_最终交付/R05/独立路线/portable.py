"""Single-recording registration. All computation after the supplied encoder is CPU-only.
The .pt environment contains private calibration features. Never serve it publicly."""
from pathlib import Path
import sys,time
import torch,numpy as np
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from alignment import boundaries,cuts,aligned,at,read,segments,background,PANEL
from matcher import normalize,locate
from bridge import make,CFG
from bridge_match import avg
LAYERS=(18,24)
ENV=HERE/'environment.pt'

def arrays(waves):
    return [wave for wave in waves] if not (isinstance(waves,np.ndarray) and waves.ndim==1) else [waves]
def crop_query(waves,orig):
    segments=[];index=[]
    for k,(a,q) in enumerate(zip(waves,orig,strict=True)):
        for l,h in boundaries(a,len(q),split=True):
            segments.append(q[l:h]);index.append(k)
    return segments,np.array(index,dtype=np.int32)
def bridged(variants,center):
    out=[];n=len(CFG);assert len(variants)%n==0
    for j in range(0,len(variants),n):
        w=avg(variants[j:j+n])
        if center and len(w)>=6:w=w[1:-1]
        out.append(w)
    return out,np.arange(len(out),dtype=np.int32)

def prepare_environment():
    """Run once while /dev/shm/r05 exists."""
    import soundfile as sf
    sys.path.insert(0,str(HERE.parent))
    from base import selected
    src,bg,_=selected()
    b=background()
    assert len(b)==len(bg)
    out={'bg': [r[:,[2,4]].clone() for r in b],
         'ids':list(bg),'seed':684582,
         'clips':[torch.from_numpy(sf.read(src[i][0],dtype='float32')[0]) for i in bg]}
    for name,(q,index) in [('direct',segments(read('dev','queries'),'dev',0,True)),
                           ('avg',bridged(read('dev','altbridge'),False)),
                           ('avg_center',bridged(read('dev','altbridge'),True))]:
        out[name]={}
        for layer in LAYERS:
            a=at(q,layer)
            out[name][layer]=dict(center=torch.tensor(a.mean(0)),cohort=torch.from_numpy(a[::2].copy()))
    tmp=ENV.with_suffix('.part')
    torch.save(out,tmp);tmp.replace(ENV)
    print('[ENV]',ENV.name,ENV.stat().st_size,len(b))

def load_env():return torch.load(ENV,map_location='cpu',weights_only=True)

def similarity(a,x):
    score=None
    for l in LAYERS:
        t=normalize(at(x,l),a[f'm{l}'],a[f's{l}'])
        v=a[f'q{l}']@t.T
        if score is None:score=v
        else:score+=v
    return score/len(LAYERS)

def adjust(s,base):
    # Same linear 98th percentile convention as np.quantile along axis zero.
    m=.98*(len(s)-1); k=int(m)
    a=np.partition(s.T,[k,min(k+1,len(s)-1)],axis=1)
    cutoff=a[:,k]+(m-k)*(a[:,min(k+1,len(s)-1)]-a[:,k])
    return s-.6*(cutoff[None]-base)
def fit(q,index,env,name):
    a=dict(idx=index,qcuts=cuts(q))
    small=int(index.max())+1<20
    bank=env[name]
    b=env['bg']
    for j,l in enumerate(LAYERS):
        z=np.concatenate([g[:,j].float().numpy() for g in b])
        raw=at(q,l)
        mu=z.mean(0);sd=z.std(0).clip(.0001)
        if small:
            qm=bank[l]['center'].numpy()
            raw=np.concatenate([raw,bank[l]['cohort'].numpy()])
        else:qm=raw.mean(0)
        a[f'q{l}']=normalize(raw,qm,sd)
        a[f'm{l}']=mu;a[f's{l}']=sd
    # Chunk calibration across background utterances for peak-memory control.
    # Use the same offset for every query, then subtract its background q98 score.
    total=np.float32(0.)
    out=[]
    for j in range(0,len(b),24):
        g=b[j:j+24]
        s=None
        for k,l in enumerate(LAYERS):
            z=np.concatenate([o[:,k].float().numpy() for o in g])
            v=a[f'q{l}']@normalize(z,a[f'm{l}'],a[f's{l}']).T
            if s is None:s=v
            else:s+=v
        s/=len(LAYERS)
        z=aligned(adjust(s,total),a['qcuts'],cuts(g))
        out.append(locate(z,index)[0])
    a['base']=total
    a['q98']=np.quantile(np.vstack(out),.98,axis=0).astype(np.float32)
    return a
def encode_safe(fn,waves):
    out=fn(waves)
    assert len(out)==len(waves)
    result=[]
    for f in out:
        if f.ndim!=3 or f.shape[1:]!=(5,1024) or not len(f):raise ValueError('Unexpected acoustic feature shape')
        result.append(f.detach().cpu().clone())
    return result

def registration(waves,encode_fn,env):
    # Fixed deterministic contexts; do not use source names or transcript text.
    orig=[];variants=[]
    for j in range(0,len(waves),4):
        batch=waves[j:j+4];orig.extend(encode_safe(encode_fn,batch))
        xs=[];spans=[]
        for k,x in enumerate(batch,j):
            rng=np.random.default_rng(env['seed']+k)
            for i in range(len(CFG)):
                p,q=map(int,rng.choice(len(env['clips']),size=2,replace=False))
                a,(lo,hi)=make(x,env['clips'][p].numpy(),env['clips'][q].numpy(),rng,i)
                xs.append(a);spans.append((lo,hi))
        for f,(lo,hi) in zip(encode_safe(encode_fn,xs),spans,strict=True):
            i=lo//16000*13+(lo%16000)//1280
            n=hi//16000*13+((hi%16000)+1279)//1280
            variants.append(f[i:n].clone())
    return crop_query(waves,orig),variants
def save(path,banks):
    p=Path(path);temp=p.with_suffix('.part')
    if p==temp:raise ValueError('Use a .npz path')
    with temp.open('wb') as f:np.savez(f,**{str(i)+'_'+k:v for i,b in enumerate(banks) for k,v in b.items()})
    temp.replace(p)
def load(path):
    with np.load(path,allow_pickle=False) as z:
        return [{k[2:]:z[k] for k in z.files if k.startswith(str(i)+'_')} for i in range(2)]
def build(waves,encode_fn,path=None,kind='avg'):
    """waves: iterable of one-dimensional float 16 kHz arrays. Pass the base encoding callback."""
    waves=[np.asarray(x,dtype=np.float32) for x in arrays(waves)]
    if not waves or len(waves)>500:raise ValueError('Enroll 1 to 500 examples')
    for x in waves:
        if x.ndim!=1 or not 3200<=len(x)<=160000 or not np.all(np.isfinite(x)) or x.std()<1e-5:
            raise ValueError('Expected a finite spoken mono clip between 0.2 and 10 seconds')
    if kind not in ('avg','avg_center'):raise ValueError(kind)
    with threadpool_limits(limits=2,user_api='blas'):
        env=load_env()
        query,v=registration(waves,encode_fn,env)
        bank=[fit(*query,env,'direct'),fit(*bridged(v,kind=='avg_center'),env,kind)]
        if path:save(path,bank)
    return bank
def infer(bank,xs,details=False):
    """All scores are acoustic affinities, not probabilities. End is exclusive in 13 Hz frames."""
    pairs=[]
    with threadpool_limits(limits=2,user_api='blas'):
        for a in bank:
            s=adjust(similarity(a,xs),a['base'])
            z=aligned(s,a['qcuts'],cuts(xs))
            v,w=locate(z,a['idx'])
            pairs.append((v-a['q98'],w))
    (u,i),(v,j)=pairs
    if details:return pairs
    return (u+v)*.5,np.where((u>v)[:,:,None],i,j)
if __name__=='__main__':prepare_environment()
