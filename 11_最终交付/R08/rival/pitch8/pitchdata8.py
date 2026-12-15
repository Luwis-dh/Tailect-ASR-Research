"""Pitch tracks at known positions in admissible magic training rows only. No external phonetic labels."""
from tones8 import *
from tapes8 import getfit,anchors,engine
from crop8 import bounds8
import torch
SEQUENCE='买卖油右又有是时市帽猫柚'
def compile8():
    torch.set_num_threads(2)
    state,train,ix=getfit('hearB')
    assert len(train)==55801
    pos=anchors('hearB')['pos']
    people=sorted({r['group'] for r in train if r.get('group')})
    assert len(people)==93
    raw=defaultdict(list)
    for i,z in enumerate(train):
        if not z.get('group') or z['src']!='magic' or not pos[i]:continue
        s=z['ref']
        if len(s)<5 or not .7<=z['sec']<=25:continue
        for c in SEQUENCE:
            if c not in s:continue
            found=[j for j,a in enumerate(s) if a==c]
            # At most one target per character and source utterance.
            j=found[(i+SALT)%len(found)]
            raw[c,z['group']].append((i,j))
    selected=defaultdict(list)
    rg=np.random.default_rng(SALT)
    for (c,person),points in sorted(raw.items()):
        cap=40 if c in '是时' else (24 if c=='有' else 65)
        for ix in rg.permutation(len(points))[:cap]:
            i,j=points[ix]
            selected[i].append((j,c))
    t0=time.perf_counter()
    print('[ROWS]',len(selected),sum(map(len,selected.values())),flush=True)
    records=[]
    allcnt=Counter();primary=Counter();strict=Counter()
    for n,(i,items) in enumerate(sorted(selected.items())):
        r=train[i];s=r['ref']
        assert r['src']=='magic' and r.get('group')
        y=engine.read_audio(r['audio'])
        f=wave(y)
        full=len(y)/16000.
        path=pos[i]
        if len(s)!=len(path):continue
        for j,c in sorted(items):
            allcnt[c]+=1
            center=path[j]/13.
            # Adaptive midpoint boundaries and fixed-width controls, both independent of pitch.
            left,right=bounds8(path,j,j+1,round(full*13.))
            lo,hi=left/13.,min(full,right/13.)
            if hi<=lo:continue
            vl=segment(f,lo,hi)
            if vl is None:continue
            primary[c]+=1
            alt=segment(f,lo,hi,1)
            fixed=segment(f,center-.15,center+.15)
            if alt is not None and fixed is not None:strict[c]+=1
            # A shifted region of the same duration is a negative temporal control.
            off=hi-lo+.12
            if hi+off>full or (lo>off and (j+i)%2):off=-off
            other=segment(f,lo+off,hi+off)
            l=max(0,j-3);u=min(len(path)-1,j+3)
            local_rate=(u-l)*13/max(1,path[u]-path[l])
            def vec(x):return x if x is not None else np.full(15,np.nan)
            idx=people.index(r['group'])
            meta=[ord(c),idx,i,j,len(s),ord(s[j-1]) if j else 0,ord(s[j+1]) if j+1<len(s) else 0,
                  center/full,hi-lo,local_rate,len(s)/full]
            records.append(np.r_[meta,vl,vec(alt),vec(fixed),vec(other)])
        if n%1500==0:
            print('[PROGRESS]',n,len(records),round(time.perf_counter()-t0,1),flush=True)
    a=np.stack(records)
    assert a.shape[1]==71
    path8=HERE/'records8.npz'
    if path8.exists():np.testing.assert_allclose(a,np.load(path8)['a'],atol=1.e-6,equal_nan=True)
    else:
        with path8.open('xb') as f:np.savez_compressed(f,a=a)
    out=dict(source=digest8(Path(__file__)),processor=digest8(HERE/'tones8.py'),records=digest8(path8),
          train_ids=state['ids_sha'],nrows=len(selected),people=len(people),labels=SEQUENCE,attempted=allcnt,
          main=primary,strict=strict,record_count=len(a),seed=SALT)
    print('[STATS]',out)
    print('[DONE]',save8('data8.json',out),round(time.perf_counter()-t0,1))
if __name__=='__main__':compile8()
