"""Run BW01. Strictly train-only. Resume at completed quadruplets; do not store any text."""
import r3_bw as b
from r3_bw import D,P,sha,pack,m,la,np,read,save
import json,signal,sys,time,os,hashlib,math
from collections import Counter
ALLOCATION="d35eebe201ea3ff5ce157da6edaca0924bb7df15698a7ac3f68291d6fcfc7c40"
names=['orig','rep','sham','low']
risk=['delete','drop6','sentence_miss','clause_miss','neg_miss','correction_miss','approx_miss','number_miss','fact_miss']
def boot(dat,seed):
    assert len(dat)
    x=np.array([[r['low']['errors']-r['sham']['errors'],r['orig']['chars']]for r in dat],float)
    g=np.random.default_rng(seed)
    def f(z):return 100*z[...,0]/z[...,1]
    sims=[]
    for _ in range(50):
        ix=g.integers(len(x),size=(100,len(x)))
        sims.extend(f(x[ix].sum(axis=1)))
    return np.array(sims),float(f(x.sum(axis=0))),float(f(x[np.argsort(x[:,0],kind='stable')[:-5]].sum(axis=0)))
def ci(z):return [float(q)for q in np.quantile(z,[.025,.975])]
def stats(dat,nar):
    sims,main,sens=boot(dat,88452+nar)
    totals={k:{metric:sum(r[k][metric]for r in dat) for metric in dat[0][k]} for k in names}
    out={}
    for field in dat[0]['orig']:
        delta=[row['low'][field]-row['sham'][field] for row in dat]
        out[field]=dict(delta=sum(delta),more=sum(v>0 for v in delta),less=sum(v<0 for v in delta))
    warnings={k:sum(v[k]for v in dat)for k in ['replay_diff','sham_diff','low_diff']}
    return sims,dict(n=len(dat),point_pp=main,ci95=ci(sims),without_worst_five_pp=sens,
        by_condition=totals,changes=out,controls=warnings,
        changed_status={k:dict(Counter(x['state'][k]for x in dat)) for k in names})
def report(rows,s):
    wide=[r for r in rows if not r['narrow']]
    narrow=[r for r in rows if r['narrow']]
    assert [len(wide),len(narrow)]==[512,128]
    s0,a=stats(wide,0);s1,c=stats(narrow,1)
    flags=dict(signal=s['signal_ok'],controls=all(r['controls']['replay_diff']==r['controls']['sham_diff']==0 for r in (a,c)),
        material=a['point_pp']>=1,positive=a['ci95'][0]>0,excess=a['point_pp']>c['point_pp'],
        harms=any(a['changes'][k]['delta']>0 for k in risk if k!='delete'),stable=a['without_worst_five_pp']>0)
    return dict(wide=a,narrow=c,difference_pp=a['point_pp']-c['point_pp'],difference_ci95=ci(s0-s1),
        flags=flags,passed=all(flags.values()),reserve=s['reserve_ok'],update=all(flags.values()) and s['reserve_ok'])
def guard(s,fr):raise TimeoutError('deadline')
def pred(engine,seq,ref):
    signal.alarm(25)
    try:
        st=time.monotonic()
        q=engine.recognize([seq],diagnostic=True)[0]
        elapsed=time.monotonic()-st
    finally:signal.alarm(0)
    status=q['status']
    score=m.score(dict(ref=ref,hyp=q['hyp'],status='ok' if status=='silent' else status))
    score.update(incomplete=int(bool(q.get('check_incomplete') or q.get('empty') or status!='ok')))
    return score,status,round(elapsed,4),(q['hyp'],status,score['incomplete'])
def go(only_check):
    import fcntl
    b.check()
    h=(D/'measure.lck').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert la.sha(D/'allocation.json')==ALLOCATION
    s=read('allocation.json')
    assert s['signal_ok'] and s['protocol']==b.PROTOCOL and s['plan']==la.sha(D/'private_plan.json')
    for k,v in s['tech'].items():assert la.sha(P(k))==v
    meta=json.loads(b.META.read_bytes());plan=read('private_plan.json')
    ids=plan['plan'];inputs=b.calls({i for i,_ in ids},meta)
    cfg=dict(script=la.sha(P(__file__)),inputs=ALLOCATION,parent=la.sha(b.MODEL),rules=risk)
    assert len(ids)==len(inputs)==len(plan['audits'])==640
    save('binding.json',cfg)
    model=json.loads(b.MODEL.read_bytes())
    assert (model['step'],model['extra'])==(3600,480)
    for k,v in model['model'].items():assert la.sha(b.MODEL.parent/'model'/k)==v
    if only_check:
        print('[BW01 ready]',len(inputs),ALLOCATION,flush=True);return
    import torch,engine
    clock=time.monotonic()
    backend=engine.Engine(path=b.MODEL.parent/'model',cfg=json.loads((b.MODEL.parent/'policy.json').read_bytes()))
    signal.signal(signal.SIGALRM,guard)
    folder=D/'records';folder.mkdir(exist_ok=True,mode=0o700)
    rows=[];last=-60
    # Each full quadruplet is immutable, even on a resumed run.
    for j,(i,nar) in enumerate(ids):
        key='records/%04d.json'%j
        if not (D/key).exists():
            assert inputs[i][0]==b.d.A
            x=b.waveform(inputs[i][1],meta[i-1])
            q=b.transformed(x)
            assert sha(q[-1].tobytes())==plan['audits'][j]['hash']
            order=[(j+k)%4 for k in range(4)]
            z=dict(narrow=nar,slot=j,order=order,state={},elapsed={})
            obs={}
            for n in order:
                k=names[n];z[k],z['state'][k],z['elapsed'][k],obs[k]=pred(backend,q[n],inputs[i][2])
            z.update(replay_diff=int(obs['orig']!=obs['rep']),sham_diff=int(obs['orig']!=obs['sham']),low_diff=int(obs['sham']!=obs['low']))
            save(key,z)
        row=read(key)
        assert row['slot']==j and row['narrow']==nar and len(row['state'])==4
        rows.append(row)
        if j==639 or time.monotonic()-last>=12:
            msg=dict(ts=time.time(),run='R03_BW01',step=j+1,total=640,status='评估',tag='同句带宽对照')
            for loc in [D/'progress.json',P('state/progress.json')]:
                tmp=loc.with_suffix('.bw01.part');tmp.write_bytes(pack(msg|dict(done=j+1)));tmp.replace(loc)
            print('[BW01]',j+1,640,flush=True);last=time.monotonic()
    save('numeric.json',rows)
    out=report(rows,s)
    save('summary.json',dict(**out,source=ALLOCATION,data=la.sha(D/'numeric.json'),binding=la.sha(D/'binding.json'),
          elapsed_last=time.monotonic()-clock,peak_mib=torch.cuda.max_memory_allocated()/1048576))
    print('[BW01 result]',out['flags'],out['update'])
if __name__=='__main__':
    os.umask(0o077)
    assert __debug__ and sys.argv[1:] in (['check'],['run'])
    go(sys.argv[1]=='check')
