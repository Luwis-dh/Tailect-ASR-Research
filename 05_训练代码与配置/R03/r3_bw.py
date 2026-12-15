"""BW01 paired causal probe, training pool only. No item text/audio exports.
Source definition, narrowband proxy and energy gate follow DA01. Never touch the original waveform.
"""
import os, sys, socket, json, hashlib, math, re, unicodedata, time
from pathlib import Path as P
from collections import Counter,defaultdict
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import soundfile as sf
import r3_domain as d
import R02_metrics as m

la=d.la
ROOT=d.ROOT
D=P('runs/R03_BW01')
META=P('runs/R02_audit/train_private.json')
LINE=P('runs/R02_C1/lineage.json')
MODEL=la.ROOT/'Tiantai_ASR_R02'/'MODEL.json'
SEED='bw01-A17'
PROTOCOL='4b32ad1d86a72f9cad2f154902e6685a594a6a0cdbc35d1512571cc2b70bd19c'
CONSTS={la.TRAIN:la.EXPECTED[la.TRAIN],la.IDS:la.EXPECTED[la.IDS],
    META:'92356e0be1507cf2cdee99f74437f6b73b57f52af6046189bdc63d58ee4c2ca8',
    LINE:'3762b8a1434219bce41529f4790c38c18dc1dc7913f1322233918290ae21bdfa',
    MODEL:'8580037c8c79db3cf3f536918a04b08ae314f1d608109aa08d865eae12d4a081'}
def check():
    assert socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c' and P.cwd()==ROOT and __debug__
    for f,h in CONSTS.items():d.verified(f,h)
    assert D.resolve()==ROOT/D
def sha(x):return hashlib.sha256(x).hexdigest()
def rank(i):return sha((SEED+str(i)).encode())
def pack(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def save(name,obj):
    f=D/name;raw=pack(obj)
    if not f.exists():
        tmp=D/(name+str(os.getpid())+'.part')
        with tmp.open('xb') as g:
            g.write(raw);g.flush();os.fsync(g.fileno())
        os.link(tmp,f);tmp.unlink()
    assert not f.is_symlink() and f.read_bytes()==raw
def read(name):return json.loads((D/name).read_bytes())
def trace(meta):
    import adapt
    adapt.DUR={i[0]:i[2] for i in meta}
    pool=[(i,)for i in map(int,la.IDS.read_text().split())]
    adapt.FIXED_SIZE=32
    takes=adapt.sample_at(pool,0,3600*32,1214,{})
    lineage=json.loads(LINE.read_bytes())
    assert len(lineage)==480*32 and len(meta)==129270
    a={i for i, in pool}
    ids={i for i, in takes}|{i for x in lineage for i in x[:2]}
    assert len(ids)==116656 and ids<a and len(a)==len(pool)==125609
    return a,ids
def calls(allow,meta):
    rows={}
    with la.TRAIN.open('rb') as f:
        for i,line in enumerate(f,1):
            if i not in allow or b'110_audio' not in line:continue
            v=json.loads(line)
            src=la.source(P(v['audio']))
            if src not in (d.A,d.B):continue
            assert v['text'].startswith(la.TAG)
            ref=v['text'][len(la.TAG):].strip()
            z=meta[i-1]
            assert z[0]==i and src==z[1] and z[4]==re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',ref.lower()))
            path=P(v['audio'])
            assert path.is_relative_to(la.DATA) and path.resolve()==path
            rows[i]=(src,path,ref)
    return rows
def waveform(path,z):
    y,s=sf.read(path,dtype='float32',always_2d=True)
    assert s==16000 and y.shape[1]==1 and len(y)<=480000 and np.isfinite(y).all()
    assert sha(str((s,y.shape)).encode()+y.tobytes())==z[3]
    return y[:,0]
def transformed(x):
    n=np.arange(-80,81,dtype='float64')
    h=np.sinc(2*3800/16000*n)*np.kaiser(161,8.6)
    h=h/h.sum()
    u=np.pad(x.astype('float64'),80,mode='reflect')
    impulse=(n==0).astype('float64')
    placebo=np.convolve(u,impulse,'valid').astype('float32')
    y=np.convolve(u,h,'valid').astype('float32')
    assert np.array_equal(placebo,x) and len(y)==len(x) and np.isfinite(y).all()
    return [x,x.copy(),placebo,y]
def band(x):
    w=320
    a=x[:len(x)//w*w].reshape(-1,w).astype('float64')
    spec=abs(np.fft.rfft((a-a.mean(axis=1,keepdims=True))*np.hanning(w),axis=1))**2
    return float(spec[:,6:68].sum())
def eligible(x):
    if len(x)<3200:return None
    return d.sound(x,16000,1)['narrow']
def choose(rows,k):
    by=defaultdict(list)
    for i,z in rows.items():by[z].append(i)
    assert len(rows)>=k
    q={g:len(a)*k//len(rows) for g,a in by.items()}
    for g in sorted(q,key=lambda g:(-((len(by[g])*k)%len(rows)),g))[:k-sum(q.values())]:q[g]+=1
    return [i for g,a in sorted(by.items())for i in sorted(a,key=rank)[:q[g]]],dict(sorted(q.items()))
def classify(meta,rows,seen):
    # Fast count on the A exposure and B reserve only; no in-place edits.
    hw,hw2,who=({meta[i-1][k] for i in seen} for k in (3,4,5))
    stats=Counter();kept=[{},{}];taken=set();used=set()
    bwords=set();bpcm=set();nchar=0
    for n,i in enumerate(sorted(rows,key=rank)):
        if n%2000==0:print('[BW01 cpu]',n,len(rows),flush=True)
        src,path,ref=rows[i];z=meta[i-1]
        if (src==d.A)!=(i in seen):continue
        if not z[4] or not m.norm(ref):
            stats['empty']+=1;continue
        if src==d.B:
            stats['B_pool']+=1
            if z[3] in hw or z[4] in hw2:
                stats['B_pcm_text_seen']+=1;continue
            if z[5] and z[5] in who:
                stats['B_identity_seen']+=1;continue
            if z[4] in bwords or z[3] in bpcm:continue
            x=waveform(path,z)
            if eligible(x)!=1:continue
            bpcm.add(z[3]);bwords.add(z[4]);nchar+=len(m.norm(ref))
            stats['B_unknown_identity']+=int(not z[5])
            continue
        stats['A_pool']+=1
        if z[3] in taken or z[4] in used:
            stats['A_repeat']+=1;continue
        x=waveform(path,z)
        narrow=eligible(x)
        if narrow is None or band(x)<1e-12:
            stats['A_bad']+=1;continue
        taken.add(z[3]);used.add(z[4])
        group=str((z[2]>=3)+(z[2]>=8))+'_'+str(int(bool(m.NEG.search(m.norm(ref)) or m.numbers(ref)[0])))
        kept[narrow][i]=group
    groups=[choose(g,n)for g,n in zip(kept,(512,128))]
    plan=sorted([[i,nar]for nar,(ids,_) in enumerate(groups) for i in ids],key=lambda q:rank(-q[0]))
    assert len({meta[i-1][3] for i,_ in plan})==len({meta[i-1][4] for i,_ in plan})==640
    # Size counts only for the reserve, never decode it here.
    stats.update(dict(B_eligible=len(bwords),B_chars=nchar,A_wide=len(kept[0]),A_narrow=len(kept[1])))
    return plan,dict(stats=stats,allocation=[x[1] for x in groups],reserve_ok=len(bwords)>=200 and nchar>=2000)
def signal(x,mode):
    q=transformed(x)
    assert eligible(x)==mode
    post=eligible(q[-1])
    return dict(narrow_after=int(post==1),missing=int(post is None),
       change_db=abs(d.db(band(q[-1])/band(x))),peak=float(np.max(np.abs(q[-1]))),
       near_clip=int(np.max(np.abs(q[-1]))>=1),length=len(x),
       hash=sha(q[-1].tobytes()))
def make():
    check()
    meta=json.loads(META.read_bytes());allow,seen=trace(meta)
    rows=calls(allow,meta)
    assert Counter(q[0] for q in rows.values())=={d.A:22721,d.B:7748}
    plan,s=classify(meta,rows,seen)
    print('[BW01 allocation]',s,flush=True)
    audits=[signal(waveform(rows[i][1],meta[i-1]),nar) for i,nar in plan]
    stats={}
    for mode in [0,1]:
        av=[v for (_,n),v in zip(plan,audits) if n==mode]
        n=len(av)
        stats[str(mode)]=dict(n=n,post_narrow=sum(v['narrow_after'] for v in av),missing=sum(v['missing'] for v in av),
          band_over=sum(v['change_db']>.2 for v in av),max_db=max(v['change_db']for v in av),
          max_peak=max(v['peak']for v in av),near_clip=sum(v['near_clip'] for v in av),
          seconds=sum(v['length']for v in av)/16000)
    tech={str(f):la.sha(P(f))for f in ['r3_bw.py','r3_domain.py','r3_lengthaudit.py','adapt.py','engine.py','R02_metrics.py']}
    D.mkdir(mode=0o700,exist_ok=True)
    save('private_plan.json',dict(plan=plan,audits=audits))
    ok=all(v['post_narrow']>=v['n']*.95 and v['band_over']<=v['n']*.05 and not v['missing']for v in stats.values())
    report=dict(**s,acoustic=stats,signal_ok=ok,parent_model=CONSTS[MODEL],protocol=PROTOCOL,
        tech=tech,seed=SEED,inputs={str(k):v for k,v in CONSTS.items() if k!=MODEL},
        plan=la.sha(D/'private_plan.json'),seen=sha(pack(sorted(seen))))
    save('allocation.json',report)
    print('[BW01 signal]',stats,ok,flush=True)
def test():
    x=np.arange(16000)/16000
    w=(.1*np.sin(2*np.pi*1500*x)+.1*np.sin(2*np.pi*5400*x)).astype(np.float32)
    assert eligible(w)==0
    q=signal(w,0)
    assert q['narrow_after'] and q['change_db']<.02
    v={i:str(i%6)for i in range(1050)}
    a,b=choose(v,512)
    assert len(set(a))==512 and sum(b.values())==512
    print('[PASS] signal, allocation')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['test']:test()
    elif sys.argv[1:]==['make']:make()
    else:raise ValueError('mode')
