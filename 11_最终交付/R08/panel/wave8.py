"""On-host speech reuse audit. Compare exact PCM and peak-anchored 240 ms windows.
A sign-change sketch proposes possible gain/crop copies; waveform correlation verifies each.
No identity or voice embeddings. Only aggregate reports leave the host."""
from qc8 import sound
from collections import defaultdict,Counter
from pathlib import Path
import hashlib,numpy as np,time,traceback,sys
from scipy.signal import correlate
def anchors(x):
    k=1920
    if len(x)<2*k:return []
    frames=np.abs(x[:(len(x)//k)*k].reshape(-1,k))
    middle=frames.argmax(1)+k*np.arange(len(frames))
    middle=middle[(np.abs(x[middle])>.015)&(middle>=k)&(middle+k<=len(x))]
    if not len(middle):return []
    delta=np.arange(41,1920,29)[:64]
    c=x[middle[:,None]+delta]
    d=x[middle[:,None]-delta]
    keep=(np.maximum(c.std(1),d.std(1))>.003)&((c!=d).sum(1)>55)
    q=np.packbits(c[keep]>d[keep],axis=1).view(np.uint64).reshape(-1)
    return zip(middle[keep].tolist(),q.tolist())
def norm_wave(x):
    z=x-x.mean()
    return z/max(1.e-10,float(np.linalg.norm(z)))
def examine(targets,others):
    # id -> (file path, PCM fingerprint). Never emits paths, text, or source identifiers.
    started=time.monotonic()
    store=defaultdict(list);duplicates=Counter()
    for qid,(f,pcm) in targets.items():
        x=sound(f,pcm)
        for j,sig in anchors(x):store[sig].append((qid,j))
    primary={};within=defaultdict(Counter);where=defaultdict(Counter)
    tset=set(targets);hits=Counter();compares=0;check=0;maxcorr=0.
    merged={**others,**targets}
    for count,(oid,(f,pcm)) in enumerate(merged.items(),1):
        y=sound(f,pcm)
        for b,sig in anchors(y):
            if sig not in store:continue
            for qid,a in store[sig]:
                if qid==oid:continue
                compares+=1
                if qid not in primary:primary[qid]=sound(*targets[qid])
                x=primary[qid]
                one=x[a-1920:a+1920];two=y[b-1920:b+1920]
                score=float(np.dot(norm_wave(one),norm_wave(two)))
                if score<.995:continue
                check+=1
                maxcorr=max(score,maxcorr)
                kind='exact' if np.array_equal(one,two) else 'gain'
                key=(qid,oid,b-a,kind)
                if oid in tset:within[key][a]+=1
                else:where[key][a]+=1
        if count%10000==0:print('[SIGNAL]',count,len(merged),round(time.monotonic()-started,1),'hits',check,'pairs',len(within),len(where),flush=True)
    def summarize(d):
        return dict(pairs=len({(q,o) for q,o,l,k in d}),unique_targets=len({q for q,o,l,k in d}),events=sum(len(v) for v in d.values()),multi=sum((max(v)-min(v))>=1920 for v in d.values()),methods=Counter(k for q,o,l,k in d))
    return dict(elapsed_sec=round(time.monotonic()-started,1),targets=len(tset),anchors=sum(map(len,store.values())),tested=len(merged),compares=compares,threshold=.995,window_sec=.24,matched=check,max_corr=round(maxcorr,6) if check else None,external=summarize(where),internal=summarize(within)),within,where
def verify_algorithm():
    rng=np.random.default_rng(80326)
    x=rng.normal(size=32000).astype('float32')*.05
    ix={s:j for j,s in anchors(x)}
    for label,y in [('gain',np.round(x*16384)/32768),('shift',x[3177:-1089]),('unrelated',rng.standard_normal(28000).astype('float32')*.05)]:
        found=0
        for b,s in anchors(y):
            if s not in ix:continue
            a=ix[s]
            found+=float(np.dot(norm_wave(x[a-1920:a+1920]),norm_wave(y[b-1920:b+1920])))>=.995
        if label=='unrelated':assert found==0
        else:assert found>=2
        print('[MECHANISM]',label,int(found))
if __name__=='__main__':verify_algorithm()
