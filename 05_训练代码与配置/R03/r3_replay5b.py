"""CPU evaluation harness rehearsal. No GPU, using dev1 caches only. NEVER use for measurement."""
if not __debug__:raise RuntimeError()
import os,sys,json,hashlib,tempfile
from pathlib import Path as P
import r3_register5 as reg
import r3_slices3 as s
import torch
ac=reg.ac;work=reg.work
FILES={'F1':'R03_c_dev1_R03_F1_4000/pred','EC0':'R03_EC0_dev_512/new','vcontrol':'R03_same_dev1_vcontrol_best/pred'}
def main():
    assert not torch.cuda.is_available() and not os.getenv('CUDA_VISIBLE_DEVICES')
    expected=dict(x.split('=')for x in sys.argv[1:])
    rows=reg.sp.subset('dev1');assert len(rows)==487
    modes=[('batch',rows),('single',reg.sp.latency(rows))]
    # CPU harness has no effect on the official GPU sessions.
    class Interrupted(Exception):pass
    torch.cuda.synchronize=lambda:None
    torch.cuda.max_memory_allocated=lambda:0
    torch.cuda.reset_peak_memory_stats=lambda:None
    with tempfile.TemporaryDirectory(prefix='harness_',dir='runs')as folder:
        for name,rel in FILES.items():
            f=P('runs')/(rel+'.jsonl')
            assert ac.digest(f)==expected[name]
            # Development caches have different historical 'seen' semantics.
            # Prove every other input field including official manuscript identity matches.
            # Use only cached outputs; copy the new inputs from sp.subset.
            raw={r['id']:r for r in map(json.loads,f.open())}
            assert len(raw)==len(rows)==sum(1 for r in f.open())
            assert all(raw[x['id']]['mode']=='batch' and all(raw[x['id']][k]==val for k,val in x.items() if k!='seen') for x in rows)
            assert sum(raw[x['id']]['seen']!=x['seen']for x in rows)==(5 if name=='EC0' else 0)
            model=object.__new__(work.r3_stream.Engine)
            for mode,group in modes:
                p=P(folder)/(name+'_'+mode+'.jsonl')
                seen=set();interrupt=[True]
                def cached(obj,block):
                    if interrupt[0] and len(seen)>0:
                        interrupt[0]=False
                        raise Interrupted()
                    if block[0] is not group[0] and len(block)==1 and block[0]['id']=='validation-4095' and not any(block[0]is x for x in group):
                        return [dict(status='ok')]
                    y=[]
                    for r in block:
                        assert r['id'] not in seen;seen.add(r['id'])
                        y.append({k:raw[r['id']][k] for k in ['hyp','status','tokens','pieces']})
                    return y
                ac.runbatch=cached
                try:work.execute(model,group,mode,p,'DEMO')
                except Interrupted:pass
                else:raise RuntimeError('interruption absent')
                work.execute(model,group,mode,p,'DEMO')
                assert len(seen)==len(group)
                work.execute(model,group,mode,p,'DEMO')
                got=list(map(json.loads,p.open()))
                for r in got:
                    assert r['hyp']==raw[r['id']]['hyp'] and r['status']==raw[r['id']]['status']
                    for u in r['pieces']:s.piece_trace(u)
                print('[HARNESS]',name,mode,len(seen),'resumed without duplicates')
if __name__=='__main__':
    # isolate progress from real work
    keep=ac.write
    ac.write=lambda path,v:None if str(path)=='state/progress.json' else keep(path,v)
    main()
