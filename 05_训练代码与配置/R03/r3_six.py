"""Balanced 6-way warm wall-clock trial. Include local waveform read and diagnostic runtime. First 487 only. Retain timeouts and traces."""
if not __debug__:raise RuntimeError('checks required')
import os,time,sys,math,signal,json,socket,random,hashlib
from pathlib import Path as P
import torch
import r3_cand5 as c
import r3_slices3 as sl
import r3_route as rt
import r3_status
a=c.ac;m=c.sp.m
r3_status.enable(m)
m.STATUSES=(*m.STATUSES,'partial')
spec={'E3':1280,'EC0':512,'F1':4000,'v51':'best','base':'best','vcontrol':'best'}
def identity(k):return k if spec[k]=='best' else 'R03_'+k
def deadline(s,f):raise TimeoutError('outer alarm')
def timed(model,x):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t=time.monotonic();signal.alarm(20)
    try:
        y=a.runbatch(model,[x])[0]
        parts=y.get('pieces',[y])
        y['first_stop']=next((p.get('first_stop')for p in parts if p.get('first_stop')),None)
        y['check_incomplete']=any(p.get('check_incomplete')for p in parts)
        y['recovered']=any(p.get('recovered')for p in parts)
        y['retry_status']=next((p.get('retry_status')for p in parts if p.get('retry_status')),None)
        torch.cuda.synchronize()
    finally:signal.alarm(0)
    elapsed=time.monotonic()-t
    assert isinstance(y['hyp'],str)
    return y,elapsed,int(torch.cuda.max_memory_allocated()/1048576)
def quantile(x,q):return sorted(x)[math.ceil(len(x)*q)-1]
def summary(data,tag):
    population=[x[tag]for x in data]
    times=[t['seconds']for t in population]
    named=sorted(population,key=lambda t:-t['seconds'])
    selected=[x for j,x in enumerate(named)if j<10 or x['seconds']>=5 or x['status']!='ok' or x['first_stop']or x['check_incomplete']]
    return dict(n=len(times),median=quantile(times,.5),p95=quantile(times,.95),p99=quantile(times,.99),maximum=max(times),
                sum_seconds=sum(times),over5=sum(t>=5 for t in times),max_resident_peak=max(t['mib']for t in population),
                first_stop=sum(bool(t['first_stop']) for t in population),retried=sum(bool(t['retry_status'])for t in population),
                recovered=sum(t['recovered']for t in population),check_incomplete=sum(t['check_incomplete']for t in population),
                selected=selected,counts={k:sum(x['counts'][k]for x in population)for k in population[0]['counts']})
def pair_performance(tab):
    return {tag:{k:tab[tag][k]/tab['v51'][k] for k in ['median','p95','p99','maximum']} for tag in tab}
def run(round):
    assert socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c' and P.cwd()==P('/root/autodl-tmp/tt_asr_R01')
    assert a.digest(c.sp.PART/'dev1.ids')=='16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
    assert round==1
    os.umask(0o077);signal.signal(signal.SIGALRM,deadline)
    dest=P('runs')/('R03_Six'+str(round))
    dest.mkdir(exist_ok=True,mode=0o700)
    items=c.sp.subset('dev1')
    assert len(items)==487 and not (dest/'summary.json').exists()
    seed=713078+round;rng=random.Random(seed)
    order=list(spec);rng.shuffle(order)
    if round>1:rng.shuffle(items)
    binding=dict(systems={k:c.sp.seal(c.describe(identity(k),str(spec[k])))for k in order},
        order=order,seed=seed,rotation='by recording',roster=c.sp.seal([t['id']for t in items]),
        route=a.digest(a.__file__),metrics=a.digest(m.__file__),code=a.digest(__file__),policy=a.digest('policy.json'),alarm=20)
    c.sp.bind(dest/'binding.json',binding)
    path=dest/'numeric.jsonl'
    data=list(map(json.loads,path.open())) if path.exists()else []
    for j,row in enumerate(data):assert set(row)==set(order) and all(r['alias']==m.alias(items[j]['id'])for r in row.values())
    saved={};loads={}
    warm=next(x for x in items if x['id']=='validation-4095')
    for t in order:
        start=time.monotonic()
        saved[t]=c.factory(identity(t),str(spec[t]));torch.cuda.synchronize()
        loads[t]=dict(seconds=time.monotonic()-start,mib=int(torch.cuda.memory_allocated()/1048576))
        t0=timed(saved[t],warm)
        loads[t]['warm_status']=t0[0]['status']
        print('[READY]',t,loads[t],flush=True)
    torch.cuda.empty_cache()
    assert torch.cuda.mem_get_info()[0]>=4608*1048576
    start=time.monotonic()
    with (dest/'sessions.jsonl').open('a')as f:print(json.dumps(dict(loads=loads,wall=time.time(),resume=len(data))),file=f)
    for i in range(len(data),len(items)):
        r=items[i];x=r;row={}
        for h in range(len(order)):
            tag=order[(h+i)%len(order)]
            t0=time.monotonic()
            try:y,elapsed,mib=timed(saved[tag],x)
            except BaseException as ex:
                with (dest/'interruptions.jsonl').open('a')as f:print(json.dumps(dict(index=i,slot=h,model=tag,elapsed=time.monotonic()-t0,reason=type(ex).__name__,ts=time.time())),file=f)
                raise
            score=m.score(dict(ref=r['ref'],status=y['status'],hyp=y['hyp']))
            row[tag]=dict(alias=m.alias(r['id']),slot=h,source=sl.source(r['group']),duration=r['sec'],seconds=elapsed,
                mib=mib,status=y['status'],first_stop=y.get('first_stop'),recovered=bool(y.get('recovered')),
                check_incomplete=bool(y.get('check_incomplete')),retry_status=y.get('retry_status'),
                counts={k:score[k]for k in ('errors','delete','insert','drop6','neg_miss','number_miss','correction_miss','failed','echo','blank')})
        with path.open('a')as f:print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f)
        data.append(row)
        if i%4==0 or i+1==len(items):
            a.write(dest/'progress.json',dict(done=i+1,total=len(items),ts=time.time(),tag='六版同场实测'))
            print('[SINGLE]',i+1,len(items),flush=True)
    tab={t:summary(data,t)for t in order}
    result=dict(systems=tab,paired=pair_performance(tab),registration=a.digest(dest/'binding.json'),data=a.digest(path),
        interruptions=list(map(json.loads,(dest/'interruptions.jsonl').open())) if (dest/'interruptions.jsonl').exists()else [],
        session_s=time.monotonic()-start)
    a.write(dest/'summary.json',result)
    print('[DONE]',result['paired'])
if __name__=='__main__':run(int(sys.argv[1]))
