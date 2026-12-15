"""Analysis-only R08 CCA/PCA probes on opened historical material.

No serialized model includes private waveforms, filenames or word strings.
Audio-only enrollment at test time. Registered spellings used only for evaluation.
"""
from pathlib import Path
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",
                  NUMBA_NUM_THREADS="1",MKL_NUM_THREADS="2")
from collections import Counter,defaultdict
import torch,numpy as np,soundfile as sf,json,sys,time,hashlib
from scipy.linalg import eigh
from numba import njit
torch.set_num_threads(2)
HERE=Path(__file__).resolve().parent
R=HERE.parents[1]
D=R/'R06'
S=R/'R07'
C=Path('/dev/shm/r08')
TMP=Path('/dev/shm/r08rival')
LAYS={'L8':(0,1024),'L12':(1024,2048),'L16':(2048,3072),'L22':(3072,4096),'out':(4096,6144),'ctc':(0,384)}
SEED=811197
RANK=96
CASES=('ucda6fd2ec91bd03f071c','ub310074300b65c012a42','ub8e236263fd1f3506160','u33bc5a41cddb00d2da56','uf0b91852e2fbdb927273')
F04='pd884d70492e5b84ea600'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):return [json.loads(s) for s in f.read_text(encoding='utf8').splitlines() if s]
def inputs(part):
    if part=='learn':
        a=[r for r in rows(D/'learn.jsonl') if r['id'] not in {93063,98279,82597}]
        assert len(a)==len(set(r['id'] for r in a))==15195
        return a
    if part=='coldref':return rows(S/'panel/cold.refs.jsonl')
    if part in {'cold','fresh'}:return rows(S/f'panel/{part}.inputs.jsonl')
    if part in {'dev','lock'}:return rows(D/f'panel/{part}.inputs.jsonl')
    raise ValueError(part)
def readcache(part,lay):
    g=inputs(part)
    if lay=='ctc':
        p=np.load(C/f'{part}_ctc.npz')
        assert p['ids'].tolist()==[str(r['id']) for r in g]
        f=torch.from_numpy(p['h'])
        return [f[a:b] for a,b in zip(p['offsets'][:-1],p['offsets'][1:])]
    l,h=LAYS[lay]
    out=[]
    for j in range(0,len(g),512):
        raw=torch.load(C/f'{part}{j}.pt',map_location='cpu',mmap=True,weights_only=True)
        assert raw['layers']==[8,12,16,22,-1] and raw['ids']==[z['id'] for z in g[j:j+512]]
        out.extend(t[:,l:h] for t in raw['x'])
    return out

def boundaries(x):
    a=np.sqrt(np.mean(np.pad(x,(0,-len(x)%320)).reshape(-1,320)**2,1))
    i=np.flatnonzero(a>max(a.max()*.07,.0005))
    assert len(i)>0
    left=max(0,i[0]*320-640);right=min(len(x),i[-1]*320+960)
    return int(left*13/16000),max(int(left*13/16000)+1,round(right*13/16000))
def aligned():
    v=torch.load(C/'align.pt',map_location='cpu',weights_only=True)
    assert len(v['pos'])==15195
    return v['pos']
def pairset():
    """One random partner per occurrence, capped by type. Different magic voice labels and scripts."""
    g=inputs('learn');pos=aligned()
    rng=np.random.default_rng(SEED)
    pool=defaultdict(list)
    for i,(z,p) in enumerate(zip(g,pos)):
        if z['src']!='magic' or p is None: continue
        for j,t in enumerate(p):
            c=z['ref'][j]
            if '\u4e00'<=c<='\u9fff': pool[c].append((i,t))
    paired=[];labels=[];usedrows=set()
    for c,events in sorted(pool.items()):
        if len(events)<3:continue
        n=0
        for a in rng.permutation(len(events))[:64]:
            i,t=events[a]
            for _ in range(10):
                k,s=events[rng.integers(len(events))]
                if g[i]['ref']==g[k]['ref'] or g[i]['sha']==g[k]['sha']:continue
                if Path(g[i]['audio']).parent==Path(g[k]['audio']).parent:continue
                paired.append([i,t,k,s])
                labels.append(c);usedrows.update((i,k));n+=1
                break
            if n==24:break
    t=np.asarray(paired,np.int32)
    counts=dict(classes=len(set(labels)),pairs=len(t),rows=len(usedrows),
                voices=len({Path(g[i]['audio']).parent for i in usedrows}),
                sha256=hashlib.sha256(t.astype('<i4').tobytes()).hexdigest())
    return t,counts

def fit(lay,anchors):
    """Learn 96 dimensions by regularized, symmetric pair CCA or partial PCA whitening."""
    xs=readcache('learn',lay)
    idx=anchors.reshape(-1,2)
    z=[]
    for i,t in idx:
        z.append(xs[i][t])
    data=torch.cat([torch.stack(z[j:j+4096]).float() for j in range(0,len(z),4096)])
    del z,xs
    assert torch.isfinite(data).all()
    mean=data.mean(0);data-=mean
    # Prevent saturating one layer with exceptional outlier frames.
    scale=data.norm(dim=1).median()
    data/=torch.clamp(data.norm(dim=1,keepdim=True)/scale,min=1)
    cov=(data.T@data)/len(data)
    cross=(data[0::2].T@data[1::2])/len(data)
    cross=cross+cross.T
    del data
    width=len(mean)
    ridge=.12*float(cov.diag().mean())
    a=cov.double().numpy()
    b=cross.double().numpy()
    ix=[width-RANK,width-1]
    # Both linear maps are trained from the SAME paired frames; PCA ignores pair identity.
    v,u=eigh(a,subset_by_index=ix,check_finite=False)
    pca=u[:,::-1]/np.power(v[::-1]+ridge,.35)[None,:]
    lam,w=eigh(b,a+ridge*np.eye(width),subset_by_index=ix,check_finite=False)
    cca=w[:,::-1]*np.sqrt(np.maximum(lam[::-1],0.)) 
    assert np.isfinite(cca).all() and np.isfinite(pca).all() and lam[-1] <= 1.0001
    return dict(mean=mean.numpy(),pca=pca.astype('f'),cca=cca.astype('f'),ridge=ridge,
                corr=lam[::-1].astype('f'),variance=v[::-1].astype('f'))

def fitall():
    t=time.perf_counter()
    a,d=pairset()
    print('[START] paired data',d)
    reports={'code':sha(Path(__file__)),'learn':sha(D/'learn.jsonl'),'pairing':d,'align':sha(C/'align.pt'),'layers':{}}
    for lay in LAYS:
        w=fit(lay,a)
        target=HERE/f'map8_{lay}.npz'
        if target.exists():
            prior=dict(np.load(target))
            for k in w:
                np.testing.assert_allclose(w[k],prior[k],atol=1e-5,rtol=1e-5)
        else:np.savez(target,**w)
        reports['layers'][lay]=dict(sha256=sha(target),mb=round(target.stat().st_size/2**20,4),
                                    correlation=[round(float(q),5) for q in w['corr'][[0,31,-1]]])
        print('[PROGRESS]',lay,reports['layers'][lay],round(time.perf_counter()-t,2))
    write('fit8.json',reports)
    print('[DONE]',round(time.perf_counter()-t,2))
def write(name,data,folder=HERE):
    p=folder/name
    blob=(json.dumps(data,ensure_ascii=False,indent=1,sort_keys=True,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==blob,p
    else:
        with p.open('xb') as f:f.write(blob)
    return sha(p)
if __name__=='__main__':fitall()
