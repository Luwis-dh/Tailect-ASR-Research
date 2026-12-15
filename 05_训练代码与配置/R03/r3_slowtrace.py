"""ST01. Record only counts/timing for three authorized dev1 examples. No saved private content.
AB then BA first, then instrument both paths. 64 is only a counterfactual latency check.
"""
import os,time,sys,math,signal,json,socket,hashlib,statistics
from pathlib import Path as P
from time import perf_counter as clock
import torch
import r3_cand5 as c
import r3_stream
a=c.ac;m=c.sp.m
D=P('runs/R03_ST01')
IDS=('cced1c45579ec2fc','81838a283183f7ed','d280f5e46c00ae02')
ARMS=('v51','vcontrol')
def load():
    assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
    assert P.cwd()==P('/root/autodl-tmp/tt_asr_R01')
    assert a.digest(c.sp.PART/'dev1.ids')=='16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
    items=c.sp.subset('dev1')
    rows={m.alias(t['id']):t for t in items}
    old=P('runs/R03_Six1')
    s=a.read(old/'summary.json')
    b=a.read(old/'binding.json')
    assert s['registration']==a.digest(old/'binding.json') and s['data']==a.digest(old/'numeric.jsonl')
    assert b['roster']==c.sp.seal([x['id']for x in items]) and len(rows)==487
    assert all(c.sp.seal(c.describe(tag,'best'))==b['systems'][tag]for tag in ARMS)
    assert b['code']==a.digest('r3_six.py') and b['policy']==a.digest('policy.json')
    assert rows[IDS[0]]['sec']==rows[IDS[1]]['sec']==4.8
    assert len({rows[k]['group']for k in IDS[:2]})==1
    D.mkdir(exist_ok=True,mode=0o700)
    cfg=dict(inputs=list(IDS),source=a.digest(old/'summary.json'),script=a.digest(__file__),
             arms=list(ARMS),order=['AB','BA','trace AB','short conditional','confidence conditional'],
             diagnostics='CUDA events measured inside generate. Effective count excludes EOS and padding. No payload retention.')
    c.sp.bind(D/'binding.json',cfg)
    return {k:rows[k]for k in IDS},next(t for t in items if t['id']=='validation-4095')
def first_error(u,v):
    k=next((j for j,(x,y) in enumerate(zip(u,v)) if x!=y),min(len(u),len(v)))
    return dict(equal=u==v,common=k,one_prefix=k==min(len(u),len(v)),first_difference=k+1 if k<min(len(u),len(v)) else None)
def periods(seq,allow):
    short=[(1,12),(2,7),(3,6),(4,5),(5,5),(6,5),(8,4),(10,4),(12,4),(16,4)]
    seq=list(seq);n=len(seq);first={};best=0;best_k=0
    for i in range(12,n+1,4):
        def test(k,r):return i>=k*r and seq[i-k:i]*r==seq[i-k*r:i]
        h=[k for k,r in short if test(k,r)]
        g=[k for k in range(7,33) if test(k,4)] if allow else []
        if (h or g) and not first:
            k=min(h+g);j=i
            while j<n and seq[j]==seq[j-k]:j+=1
            start=i-k
            while start>0 and seq[start-1]==seq[start-1+k]:start-=1
            first=dict(step=i,k=k,short=bool(h),long=bool(g),begin=start+1,until=j,broken_at=j+1 if j<n else None)
    for k in range(1,min(33,n+1)):
        tail=k
        while tail<n and seq[n-tail-1]==seq[n-tail-1+k]:tail+=1
        if tail>=4*k and tail>best:best,best_k=tail,k
    return dict(first=first or None,exact_tail=best,tail_k=best_k)
def ev():
    x=torch.cuda.Event(enable_timing=True);x.record();return x
def alarm(sig,fr):raise TimeoutError('timeout')
def timer(x):return round(float(x)*1000,3)
def trace_call(model,tag,x,mode):
    w=model if tag=='v51' else model.w
    gen=w.model.generate
    rd=a.read_audio
    records=[];raw=[];read_ms=[];handles=[]
    original='generate' in w.model.__dict__
    def audio(p):
        start=clock();out=rd(p)
        read_ms.append(timer(clock()-start));raw.append(out);return out
    a.read_audio=audio
    def measured(*args,**kw):
        assert not args and 'input_ids' in kw and 'max_new_tokens' in kw
        if mode=='cap64':
            assert tag=='v51' and kw['max_new_tokens']==512
            kw['max_new_tokens']=64
        u=kw['input_ids']
        obs=dict(cap=int(kw['max_new_tokens']),max_time=float(kw['max_time']),batch=len(u),prefix_len=u.shape[1],
            pre_cpu_ms=timer(clock()-t0),pre_dev=ev(),head=[],probs=[],audio=[],prompt=u)
        records.append(obs)
        y=gen(*args,**kw)
        obs.update(post_dev=ev(),post_cpu_ms=timer(clock()-t0),seq=y.sequences[:,u.shape[1]:])
        return y
    def enter(*args):records[-1]['audio'].append(ev())
    def exit_audio(*args):records[-1]['audio'].append(ev())
    def mark(m,args,out):
        rec=records[-1];rec['head'].append(ev())
        if mode=='confidence':
            v=out[:,-1,:].detach().float()
            rec['probs'].append(torch.exp(v.amax(-1)-v.logsumexp(-1)))
    if mode!='plain':
        tower=w.model.thinker.audio_tower
        handles=[tower.register_forward_pre_hook(enter),tower.register_forward_hook(exit_audio),
                 w.model.thinker.lm_head.register_forward_hook(mark)]
        w.model.generate=measured
    try:
        torch.cuda.synchronize()
        signal.alarm(20);t0=clock();start=ev()
        y=a.runbatch(model,[x])[0]
        end=ev();torch.cuda.synchronize()
        ms=timer(clock()-t0)
    finally:
        signal.alarm(0)
        a.read_audio=rd
        for h in handles:h.remove()
        if mode!='plain':
            if original:w.model.generate=gen
            else:delattr(w.model,'generate')
    stat=m.score(dict(ref=x['ref'],hyp=y['hyp'],status=y['status']))
    pieces=y.get('pieces',[y]);first=pieces[0]
    r=dict(ms=ms,cuda_interval_ms=start.elapsed_time(end),read_ms=sum(read_ms),elapsed_unit='ms',arm=tag,mode=mode,
           status=y['status'],stop=first.get('first_stop'),recovered=bool(first.get('recovered')),retry=first.get('retry_status'),
           tokens=y['tokens'],counts={k:stat[k]for k in ('errors','delete','insert','drop6','echo','neg_miss','failed')})
    assert len(raw)==1
    split=r3_stream.safe_gap(raw[0])if len(raw[0])>3*16000 else None
    r['can_cut']=split is not None
    details=[]
    keep=None
    for i,rec in enumerate(records):
        beg=rec['pre_dev'];finish=rec['post_dev'];head=rec['head'];audio=rec['audio']
        spans=rec['seq'].tolist()
        a1={k:rec[k]for k in ('prefix_len','batch','cap','max_time','pre_cpu_ms','post_cpu_ms')}
        a1.update(steps=len(head),generated_width=len(spans[0]),towers=len(audio)//2,
            tower_ms=sum(a.elapsed_time(b)for a,b in zip(audio[::2],audio[1::2])),
            generate_ms=beg.elapsed_time(finish),pre_ms=start.elapsed_time(beg),
            first_ms=beg.elapsed_time(head[0])if head else None,
            decode_after_first_ms=head[0].elapsed_time(finish) if head else None,
            until_ms={str(k):beg.elapsed_time(head[k-1])for k in sorted({1,32,64,128,256,len(head)}) if k and k<=len(head)})
        a1['effective']=[next((j for j,t in enumerate(s)if t in (151645,151643)),len(s))for s in spans]
        a1['eos_or_pad']=[n<len(s) for n,s in zip(a1['effective'],spans)]
        if rec['probs']:
            vals=torch.stack(rec['probs']).flatten().cpu().tolist()
            a1['confidence']={k:dict(median=statistics.median(seq),under12=sum(v<.12 for v in seq),n=len(seq))
                              for k,seq in [('head32',vals[:32]),('last32',vals[-32:]),('all',vals)]}
        if i==0:
            keep=(rec['prompt'][0].tolist(),spans[0])
            a1.update(periods(keep[1][:a1['effective'][0]],r['can_cut']))
        details.append(a1)
    r.update(generations=details,after_ms=ms-details[-1]['post_cpu_ms']if details else None)
    return r,keep,(y['hyp'],y['status'])
def run(rows,warm):
    assert not (D/'summary.json').exists()
    signal.signal(signal.SIGALRM,alarm)
    saved={}
    for tag in ARMS:
        saved[tag]=c.factory(tag,'best')
        a.runbatch(saved[tag],[warm]);torch.cuda.synchronize()
    data=[];ab={};traces={};seq={};prior={}
    def once(key,tag,mode):
        print('[TRACE]',key,tag,mode,flush=True)
        try:
            r,u,v=trace_call(saved[tag],tag,rows[key],mode)
        except Exception as e:
            w=e.__traceback__
            while w.tb_next:w=w.tb_next
            print('[FAIL TRACE]',type(e).__name__,P(w.tb_frame.f_code.co_filename).name,w.tb_lineno,flush=True)
            raise RuntimeError('trace')from None
        idx=(key,tag)
        r.update(alias=key,same_as_first=v==prior.setdefault(idx,v))
        data.append(r)
        j=len(data)
        c.sp.bind(D/('trace_%02d.json'%j),r)
        loc=dict(ts=time.time(),status='评估',tag='同请求阶段计时',run=D.name,done=j,step=j,total=20)
        a.write(D/'progress.json',loc)
        print('[TRACED]',j,r['ms'],r['status'],flush=True)
        return r,u
    for order in (ARMS,ARMS[::-1]):
        for key in IDS:
            for tag in order:once(key,tag,'plain')
    for key in IDS:
        for tag in ARMS:
            q,u=once(key,tag,'events')
            assert u is not None
            traces[key,tag]=q;seq[key,tag]=u
        s,t=seq[key,'v51'],seq[key,'vcontrol']
        ab[key]=dict(prompt_equal=s[0]==t[0],sequence=first_error(s[1],t[1]))
    k=IDS[0]
    q=traces[k,'v51']
    p=q['generations'][0]
    cf={}
    if q['status']=='cap' and p['cap']==p['effective'][0]==512:
        for name in ['cap64','confidence']:
            r,u=once(k,'v51',name)
            cf[name]=first_error(seq[k,'v51'][1],u[1])
    out=dict(binding=a.digest(D/'binding.json'),records=data,pair=ab,conditional=cf)
    c.sp.bind(D/'summary.json',out)
    print('[TRACE DONE]',len(data),a.digest(D/'summary.json'))
def selftest():
    assert periods([1]*12,False)['first']['step']==12
    q=periods(list(range(11))*10,True)
    assert q['first']['step']==44 and q['exact_tail']==110 and q['first']['k']==11
    assert periods(list(range(11))*4,False)['first'] is None
    assert periods(list(range(11))*4+[1,2],True)['first']['broken_at']==45
    assert first_error([0,2,4,6],[0,2,5,6])['first_difference']==3
    print('[TRACE TEST] pass')
if __name__=='__main__':
    os.umask(0o077)
    assert sys.argv[1:]in (['check'],['run'])
    selftest()
    rows,warm=load()
    if sys.argv[1]=='run':run(rows,warm)
    else:print('[TRACE READY]',len(rows))
