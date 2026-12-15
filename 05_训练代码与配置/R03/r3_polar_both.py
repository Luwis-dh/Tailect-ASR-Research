"""PP01. Training lines only. Count unflagged common polarity reversals.
No raw output, no reference in model requests, and no update of the decoder.
"""
import os,sys,time,socket
from pathlib import Path as P
from collections import Counter
import r3_polar_pool as pool
from r3_polar_pool import pack,sha
import r3_cand5 as c
import torch
import review_pair
D=P('runs/R03_PolarPair')
A=P('/root/autodl-tmp/Tiantai_ASR_R03')
H=[(A/'guard51','35657696265485d266c2e7f14b9afa9eebd0ae370f6fd6f096ea255d265f73d7'),
   (A,'0e27f25b8d7237c8a24324b7ae5190857d2322b1dd553c882dd0208afd0442af')]
def init():
    assert __debug__ and P.cwd()==A.parent/'tt_asr_R01'
    assert socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
    h=c.ac.digest
    assert h(review_pair.__file__)==h(A/'review_pair.py')=='52dadb4e250b6ba71f468828d6f83ffffa42fe8c8aa11c586b7d9b58d42e4931'
    for root,digest in H:
        assert h(root/'MODEL.json')==digest
        meta=c.ac.read(root/'MODEL.json')
        for f,v in meta['model'].items():
            assert P(f).name==f and h(root/'model'/f)==v
        for s in ['engine.py','r3_stream.py','r3_reviewengine.py','policy.json']:
            assert h(s)==meta['script'][s]
    plan=pool.OUT/'summary.json'
    assert h(plan)=='90946112c59d28fd54003b416ecb0c2cca952768ef723b222199b1cab92f4f10'
    rows,summary=pool.rebuild()
    assert summary['allow_gpu'] and pack(summary)==plan.read_bytes() and len(rows)==2544
    assert len({r.i for r in rows})==len(rows) and all(r.path.is_file() and r.path.resolve()==r.path for r in rows)
    D.mkdir(exist_ok=True,mode=0o700)
    assert D.resolve()==D.absolute()
    ordered=sorted(rows,key=lambda r:(r.sec,r.i))
    bind=dict(plan=h(plan),script=h(__file__),models=[v for k,v in H],review=h(review_pair.__file__),
              order=sha(pack([r.i for r in ordered])),n=len(ordered),limit=16,protocol='PP01')
    c.sp.bind(D/'binding.json',bind)
    return ordered,sha(pack(bind))
def clean(y):
    if not y['hyp'].strip() or y['status']!='ok' or '[' in y['hyp']:return False
    return bool(y['pieces']) and all(p['status']=='ok' and not any(p.get(f) for f in (
        'critical_conflict','review_conflict','first_stop','recovered','boundary_start','boundary_end','check_incomplete'))
        and p.get('review_complete') is not False for p in y['pieces'])
def progress(i,n):
    z=dict(step=i,done=i,total=n,ts=time.time(),tag='训练内双稿肯否配对',run=D.name,status='评估')
    for dest in (D/'progress.json',P('state/progress.json')):
        tmp=dest.with_suffix('.pp01.part')
        tmp.write_bytes(pack(z));tmp.replace(dest)
    print('[PP01]',i,n,flush=True)
def run(rows,key):
    assert not (D/'summary.json').exists()
    start=time.monotonic()
    models=[c.r3_stream.Engine(wrapper=c.ac.load(k/'model'),cfg=c.ac.read('policy.json')) for k,v in H]
    assert all(isinstance(m,c.ac.Engine)for m in models)
    last=0;tot=len(rows);labels={};nums=[];clocks=[]
    i=0
    while i<tot:
        unit=D/('block%05d.json'%i)
        part=rows[i:i+24]
        if not unit.is_file():
            req=[dict(a=str(r.path)) for r in part]
            both=[]
            for m in models:
                t=time.monotonic()
                z=c.ac.runbatch(m,req)
                torch.cuda.synchronize()
                both.append(z)
                clocks.append(round(time.monotonic()-t,5))
            group=[]
            for r,a,b in zip(part,*both,strict=True):
                aa,bb=clean(a),clean(b)
                tag='flagged' if not (aa and bb) else 'conflict' if review_pair.flags(a['hyp'],b['hyp']) else pool.judge(r,a['hyp'],b['hyp'])
                group.append([r.side,tag,aa,bb,a['status']=='ok',b['status']=='ok'])
            c.sp.bind(unit,dict(start=i,key=key,data=group))
        block=c.ac.read(unit)
        assert block['key']==key and block['start']==i
        for r,j in zip(part,block['data'],strict=True):
            assert j[0]==r.side
            nums.append(j)
            if j[1]in ('ok','miss','extra'):labels[r.i]=j[1]
        i+=len(part)
        if time.monotonic()-last>=12 or i==tot:
            progress(i,tot);last=time.monotonic()
    pairs=pool.match(rows,labels)
    matched={k:len(z)for k,z in pairs.items()}
    assert set(matched)=={'miss','extra'}
    counts={x:dict(Counter(t for side,t,*_ in nums if side==x))for x in ('P','N')}
    c.sp.bind(D/'numeric.json',nums)
    summary=dict(binding=key,n=tot,counts=counts,clean=[sum(v[i]for v in nums)for i in (2,3)],
        ok_status=[sum(v[i]for v in nums)for i in (4,5)],pairs=matched,pair_sha=sha(pack(pairs)),
        proceed=all(v==16 for v in matched.values()),numeric=c.ac.digest(D/'numeric.json'),
        peak_mib=round(torch.cuda.max_memory_allocated()/1048576),wall_last=round(time.monotonic()-start,2),
        batch_ms_last=[round(v*1000)for v in clocks])
    c.sp.bind(D/'summary.json',summary)
    print('[PP01 result]',counts,matched)
if __name__=='__main__':
    os.umask(0o077)
    try:
        rows,key=init()
        if sys.argv[1:]==['run']:run(rows,key)
        else:
            assert sys.argv[1:]==['check']
            print('[PP01 ready]',len(rows),key)
    except Exception as e:
        t=e.__traceback__
        while t.tb_next:t=t.tb_next
        print('[PP01 stopped]',type(e).__name__,P(t.tb_frame.f_code.co_filename).name,t.tb_lineno)
        sys.exit(2)
