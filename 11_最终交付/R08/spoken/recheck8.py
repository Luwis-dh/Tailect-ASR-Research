"""Authorized non-call signal audit. No words, waveforms or private keys leave this host.
Only small, aggregate findings and blocked training indices under R08/spoken.
Run under env.sh with CUDA hidden, OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1, python -B.
"""
from inventory8 import *
from collections import defaultdict
import numpy as np
import time
from pathlib import Path
from itertools import chain

SELF=Path('R08/spoken')
EXPECTED2={D/'qc8.py':'8fac387c5287a5747c0d5b734031375914de5bb40853792f6ce03be5f44b8747',
           D/'wave8.py':'1795e596a6747ffa0e8679a6a87be24c1e2fd571d7868f9b88878136b7fabb5a',
           SELF/'inventory8.py':'927cc443c6124c0c7a4be06bb66ca52f8ab68482980d5f16ffbd258a5c9ae34a',
           A/'validation_private.json':'9818c6c8f2b0b355d9c9fe0f87c4648cacf2de7950b246b47cc6b18f8bd6e693',
           A/'long_train_private.json':'785c297a2d2d15d02d3751ff95daafe3ebc98dc38f57090812d451d22f167b2c',
           B.parent/'validation.jsonl':'0969e71bf800946bea6154ad16edd5dfc49d3907d5bc2d6864c12ece53771bb1',
           B.parent/'long_train.jsonl':'1f80868503d76e470f0c716f34e7d649544610e279a7ba685543eb6e6865ac14'}
assert all(sha(f)==s for f,s in EXPECTED2.items())
sys.path.insert(0,str(D.resolve()))
from wave8 import anchors,norm_wave,sound
from qc8 import audit
def commit(name,z):
    p=SELF/name
    b=(json.dumps(z,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n').encode('utf8')
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as f:f.write(b)
    return sha(p)
def extra(split):
    assert split in ('validation','long_train')
    m=metadata(A/(split+'_private.json'),range(1,100000),None,SOURCES)
    p={i:audio_key(b) for i,b in enumerate((B.parent/(split+'.jsonl')).open('rb'),1) if i in m}
    assert len(m)==len(p)=={'validation':5808,'long_train':104}[split]
    return m,p
def bits(x):
    # Any exact 21-bit subset of the original waveform anchor code proposes a check.
    return ((x&0x1fffff),((x>>21)&0x1fffff)|0x200000,(x>>42)|0x400000)
def votes(x,y):
    ix=defaultdict(list)
    for a,s in anchors(x):
        for k in bits(s):ix[k].append(a)
    n=0
    for b,s in anchors(y):
        hits={a for k in bits(s) for a in ix[k]}
        if not hits:continue
        yy=norm_wave(y[b-1920:b+1920])
        for a in hits:n+=float(norm_wave(x[a-1920:a+1920])@yy)>=.97
    return n
def tests():
    rng=np.random.default_rng(80932)
    x=rng.normal(size=64000).astype('float32')*.05
    noise=lambda a:rng.standard_normal(a).astype('float32')
    stats={k:votes(x,y) for k,y in [('gain_crop',np.round(x[3164:-4000]*16384)/32768),
                                      ('noisy_crop',x[3164:-4000]+.002*noise(56836)),
                                      ('unrelated',noise(38000)*.05)]}
    assert stats['gain_crop']>=2 and stats['noisy_crop']>=2 and stats['unrelated']==0
    return stats
def verify(targets,files):
    index=defaultdict(list);plain={};nt=0;noanchor=0;qc=Counter();allpcm=defaultdict(set)
    for i,(path,pcm) in files.items():allpcm[pcm].add(i)
    same={i for i in targets if len(allpcm[files[i][1]])!=1}
    for i in sorted(targets):
        x=sound(*files[i]);q=audit(x)
        plain[i]=x
        if q['clip']>.01:qc['clip']+=1
        if q['stationary']:qc['stationary']+=1
        if q['active_frames']<6:qc['sparse']+=1
        if q['peak']<.01:qc['quiet']+=1
        jj=list(anchors(x));noanchor+=not jj
        for a,s in jj:
            nt+=1
            for k in bits(s):index[k].append((i,a,s))
    matches=defaultdict(Counter);n=0;top=0.;start=time.monotonic()
    for count,(j,info) in enumerate(files.items(),1):
        x=plain[j] if j in plain else sound(*info)
        for b,t in anchors(x):
            near={u for k in bits(t) for u in index.get(k,()) if u[0]!=j}
            if not near:continue
            y=norm_wave(x[b-1920:b+1920])
            for i,a,s in near:
                n+=1
                corr=float(norm_wave(plain[i][a-1920:a+1920])@y)
                top=max(top,corr)
                if corr<.97:continue
                kind='strict' if s==t and corr>=.995 else 'sensitive'
                matches[i,j,b-a,kind][a]+=1
        if count%20000==0:print('[CHECK]',count,round(time.monotonic()-start,1),'seconds',len(matches),'pairs',flush=True)
    flags=same|{i for i,j,shift,kind in matches}
    freq=Counter((kind+('_self' if j in targets else '_external')) for i,j,shift,kind in matches)
    summary=dict(same_pcm=len(same),targets=len(targets),tested=len(files),anchors=nt,no_anchor=noanchor,
                 comparisons=n,threshold=.97,peak_correlation=round(top,6),query_quality_notes=qc,
                 matching_pairs=len({(i,j) for i,j,s,k in matches}),hits=freq,flagged=len(flags))
    return flags,summary
def main():
    os.umask(0o077)
    examples=tests()
    m,p,strict,tr,used,flg=setup()
    pool,_=filter8(m,p,strict,tr,used,flg)
    target={i for i in pool if m[i][1] in MEDIA}
    assert len(target)==478
    inventory={i:(p[i],m[i][3]) for i in m}
    for name in ('validation','long_train'):
        mx,px=extra(name)
        inventory.update({(name,i):(px[i],mx[i][3]) for i in mx})
    assert len(inventory)==101052
    print('[CHECK] authorized non-call',len(inventory),'target',len(target),'CPU only',flush=True)
    flagged,summary=verify(target,inventory)
    out=dict(summary=summary,synthetic=examples,source_sha=sha(Path(__file__)),
             sample_sha=h(' '.join(map(str,sorted(target)))),flag_sha=commit('wave_exclude.private.json',sorted(flagged)))
    commit('signal.json',out)
    print(json.dumps(out,sort_keys=True,allow_nan=False))
if __name__=='__main__':
    try:main()
    except Exception as ex:
        print('ERROR',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)

