"""C1: replay complete training speech with rare facts and pauses, from a verified J2 state."""
from pathlib import Path
import os,sys,json,random,re,hashlib
import adapt as a
import R02_metrics as mt
from collections import defaultdict,Counter
import numpy as np
import torch
from safetensors.torch import load_file
D=Path('runs/R02_audit')
J=Path('runs/R02_J2')
C=Path('runs/R02_C1')
def schedule(rows,meta,seed):
    # Restrict all resampling, grouping and text-based decisions to train rows.
    rng=random.Random(seed+714)
    groups=defaultdict(list)
    by_speaker=defaultdict(list)
    for r in rows:
        n,k,_,t=r
        _,_,sec,_,norm,sp,*rest=meta[n-1]
        if k=='magic' and sp and 'unknown' not in sp.lower() and 1.4<=sec<=6.2 and 2.1<=len(norm)/sec<=5.9:
            by_speaker[sp].append(r)
        if mt.CORR.search(t) or mt.APPROX.search(t):groups['correction'].append(r)
        if mt.numbers(t)[1] or mt.NEG.search(t):groups['fact'].append(r)
        if k in ('scene','ttrjs','douyin','luyin','yubao_vocabulary'):groups['diverse'].append(r)
        if k=='yubao_sentence':groups['lexicon'].append(r)
        groups['random'].append(r)
    picked=[];taken=Counter()
    quotas={'correction':1250,'fact':2950,'diverse':3100,'lexicon':850,'random':3906}
    for group,n in quotas.items():
        pool=groups[group];rng.shuffle(pool)
        # Reuse never exceeds two appearances per original in the unpaired stream.
        choice=[r for r in pool if taken[r[0]]<2][:n]
        assert len(choice)==n
        taken.update(r[0] for r in choice);picked+=choice
    pairs=[]
    for sp in sorted(by_speaker):
        pool=by_speaker[sp];rng.shuffle(pool)
        for r,s in zip(pool[::2],pool[1::2]):
            if r[3]==s[3]:continue
            if not (mt.NEG.search(s[3]) or mt.numbers(s[3])[0] or mt.CORR.search(s[3])):continue
            pairs.append((r,s))
    rng.shuffle(pairs);assert len(pairs)>=3304
    for m,(r,s) in enumerate(pairs[:3304]):
        gap=rng.choice([.18,.38,.7,1.05,1.4])
        txt=r[3].rstrip()+('' if r[3].rstrip()[-1] in '。！？!?…' else '。')+s[3].lstrip()
        a.DUR[-m-1]=a.DUR[r[0]]+gap+a.DUR[s[0]]
        assert a.DUR[-m-1]<15
        picked.append((-m-1,'paired_magic',(r,s,gap),txt))
    assert len(picked)==15360
    return picked
def ids(r):return [r[0]] if r[0]>0 else [r[2][0][0],r[2][1][0],r[2][2]]
def start():
    original=a.read_data;oldwav=a.read_audio;attach=a.attach
    # Bind this run to a content-addressed J2 adapter and its original training configuration.
    parent=a.read_obj(J/'best_proxy.json')
    checkpoint=(J/parent['path']/'adapter.safetensors')
    assert checkpoint.resolve().is_relative_to((J/'checkpoints').resolve())
    assert a.sha(checkpoint)==parent['hashes']['adapter.safetensors']
    assert a.sha(Path(a.__file__))==a.read_obj(J/'config.json')['script_sha256']
    def data(args):
        sets,summary=original(args)
        meta=a.read_obj(D/'train_private.json')
        rows=schedule(sets['train'],meta,args.seed)
        sets['train']=rows
        a.FIXED_SIZE=32
        ordered=a.sample_at(rows,0,len(rows),args.seed,{})
        path=C/'lineage.json'
        seq=[ids(r) for r in ordered]
        if args.resume:assert a.read_obj(path)==seq
        else:a.atomic(path,seq)
        summary.update(order=a.sha(path),metrics_code=a.sha(Path(mt.__file__)),driver=a.sha(Path(__file__)),parent=parent)
        print('[CURRICULUM]',len(seq),sum(len(x)>1 for x in seq),parent['step'])
        return sets,summary
    def wav(row):
        if row[0]>0:return oldwav(row)
        p,q,gap=row[2]
        x=np.concatenate([oldwav(p),np.zeros(round(16000*gap),dtype='float32'),oldwav(q)])
        assert len(x)<=480000
        return x
    def init(w,rank,layers):
        params=attach(w,rank,layers)
        a.apply(params,load_file(str(checkpoint),device='cpu'))
        return params
    a.read_data=data;a.read_audio=wav;a.attach=init
    return a.main()
if __name__=='__main__':
    raise SystemExit(start())