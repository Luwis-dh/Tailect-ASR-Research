"""No word labels enter the acoustic reranker. HearB/Grid scores were fixed before pitch work.
One primary +0.60 x pitch contour similarity at the detected peak. Reverse and shift are controls.
"""
from tones8 import *
from native8 import engine,nets
from proxy8 import targets
import torch
sys.path.insert(0,str(HERE.parent/'grid8'))
from gridscore8 import summary
from gridjudge8 import boot
GRID=HERE.parent/'grid8'

def filled(samples):
    out=np.full(len(samples),np.nan)
    idx=np.flatnonzero(np.isfinite(samples))
    if len(idx)==0:return out
    x=np.arange(len(samples))
    close=np.minimum(np.abs(x-idx[np.maximum(0,np.searchsorted(idx,x)-1)]),np.abs(x-idx[np.minimum(len(idx)-1,np.searchsorted(idx,x))]))
    valid=close<=4
    out[valid]=np.interp(x[valid],idx,samples[idx])
    return out

def replay(signal,mid,width):
    # 9 positions, 10%-90% of the detected duration.
    grid=np.rint((mid[:,None]+width[:,None]*np.linspace(-.4,.4,9))/STEP).astype(int)
    x=signal[grid.clip(0,len(signal)-1)]
    x[(grid<0)|(grid>=len(signal))]=np.nan
    return x
def agreements(a,b):
    s=np.isfinite(a)&np.isfinite(b)
    n=s.sum(1,keepdims=True).clip(1)
    def centered(x):
        y=np.where(s,x,0.)
        return (y-(y.sum(1,keepdims=True)/n))*s
    x=centered(a);y=centered(b)
    # Shrink flat contours toward neutral. Do not reward missing observations.
    v=(x*y).sum(1)/np.sqrt(((x*x).sum(1)+1.)*((y*y).sum(1)+1.))
    return np.where(n[:,0]>=5,v,0.)

def build(refs,queries,t,e=0):
    sig=[engine.read_audio(z['audio']) for z in refs]
    lengths=np.array([np.diff(nets.wordrange(x))[0]/16000. for x in sig]).clip(.20,1.4)
    pos=np.array([np.mean(nets.wordrange(x))/16000. for x in sig])
    supports=[wave(x) for x in sig]
    standard=np.concatenate([replay(filled(y[:,0]),pos[i:i+1],lengths[i:i+1]) for i,y in enumerate(supports)])
    alt=np.concatenate([replay(filled(y[:,1]),pos[i:i+1],lengths[i:i+1]) for i,y in enumerate(supports)])
    rows=defaultdict(list)
    for j,z in enumerate(queries):
        x=engine.read_audio(z['audio']);y=wave(x)
        ts=t[j].astype(float)/13.
        active=filled(y[:,0])
        profile=replay(active,ts,lengths)
        shifted=replay(active,(ts+.83)%(len(x)/16000.),lengths)
        other=replay(filled(y[:,1]),ts,lengths)
        rows['primary'].append(agreements(standard,profile))
        rows['reverse'].append(agreements(standard[:,::-1],profile))
        rows['shift'].append(agreements(standard,shifted))
        rows['secondary'].append(agreements(alt,other))
        variants=np.stack([agreements(standard,replay(active,ts+offset,lengths*factor))
                   for factor in (.75,1,1.25) for offset in (-.07,0.,.07)])
        rows['variable'].append(variants.mean(0))
    return {k:np.stack(v) for k,v in rows.items()}
def run():
    torch.set_num_threads(2)
    refs,queries,w,y=targets()
    z=GRID/'scores.gridB.proxy.npz'
    with np.load(z) as item:
        assert np.array_equal(y,item['y']) and item['words'].tolist()==w and item['ids'].tolist()==[r['id'] for r in queries]
        a,t=item['raw'],item['t']
    features=build(refs,queries,t)
    out=dict(source=digest8(Path(__file__)),processor=digest8(HERE/'tones8.py'),base=digest8(z),primary='raw logit + .60*primary',
             scores={},changes={})
    near=np.array([[(k[1:] in q['ref'] or k[:-1] in q['ref']) and k not in q['ref'] for k in w] for q in queries])
    base=(-a).argsort(1).argsort(1)
    for k,delta in dict(base=np.zeros_like(a),**features).items():
        score=a+.60*delta
        rank=(-score).argsort(1).argsort(1)
        gains=int((y&(base!=0)&(rank==0)).sum());lost=int((y&(rank!=0)&(base==0)).sum())
        rep=summary(score,y)
        out['scores'][k]=rep
        out['changes'][k]=dict(first_gain=gains,first_harm=lost,positive_covered=int((y&(delta!=0)).sum()),
          negative_covered=int((~y&(delta!=0)).sum()),near_negative_first=int((near&(rank==0)).sum()),
          corr_mean=[round(float(delta[sel].mean()),4) for sel in (y,near,~y&~near)])
        print('[F0]',k,rep,out['changes'][k])
    metrics=dict(base=a,pitch=a+.60*features['primary'])
    out['query_groups']=boot(metrics,y,np.repeat(np.array([r['group'] for r in queries]),len(w)))
    out['word_groups']=boot(metrics,y,np.tile(np.arange(len(w)),len(queries)))
    print('[DELTA]',out['query_groups']['comparison']['pitch'],out['word_groups']['comparison']['pitch'])
    print('[DONE]',save8('proxy8.json',out))
if __name__=='__main__':run()
