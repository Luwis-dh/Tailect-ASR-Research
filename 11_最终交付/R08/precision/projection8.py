"""Held-hardware interventions in the old R07 measurement cohort.
The conditions were specified after investigating the original divergences.
Process-private wrappers, no changes to archived models, services or inputs.
"""
from pathlib import Path
from contextlib import contextmanager,ExitStack
import os,sys,traceback,json,time,argparse
from cohort8 import ROOT,OLD,read,digest,sha,save
from mechanism8 import Probe,engine,score7
from endpoint8 import independent_endpoints
from edges8 import boundary_fix
import torch
from torch.nn import functional as F

@contextmanager
def project32(head,weight32):
    """Promote only the last matrix multiplication. No changes to tied embeddings."""
    original=head.forward
    assert head.bias is None and weight32.dtype==torch.float32 and weight32.shape==head.weight.shape
    prior=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        def linear(x):
            assert x.shape[-2]==1
            return F.linear(x.float(),weight32)
        head.forward=linear
        yield
    finally:
        head.forward=original
        torch.backends.cuda.matmul.allow_tf32=prior

def compare(p,a,b):
    q=p.compare(a,b)
    assert q['position']
    for r in q.get('first',{}).get('traces',[]):
        r['pair_final']=r.pop('pair_bf16')
    return q

def measure(p,case,mode,xs,i,allowed,weight,smoke):
    wave=xs[i]
    def drive(mixed,high,fix):
        with ExitStack() as stack:
            if high:stack.enter_context(project32(p.t.lm_head,weight))
            if fix and mixed:
                stack.enter_context(independent_endpoints(p.e.w))
                if mode=='R07':stack.enter_context(boundary_fix(p.d))
            return p.run(mode,xs if mixed else [wave],i if mixed else 0,case)
    def stats(y):
        return dict(term=case['word'] in score7.assign(y.text,allowed,True),
              matches_legacy_single=digest(y.text)==case['hash']['one_'+mode],
              matches_legacy_batch=digest(y.text)==case['hash']['batch_'+mode],
              take_steps=[i for i,r in enumerate(y.route) if r['take']],
              target_steps=[i for i,r in enumerate(y.route) if r['target_took']])
    # Single uses the exact original endpoint+route implementation in both arms.
    one=drive(False,True,False)
    mixed=drive(True,True,False)
    both=drive(True,True,True)
    patch=drive(True,False,True)
    assert torch.equal(one.mel,both.mel) and torch.equal(one.mel,patch.mel)
    assert torch.equal(both.y,patch.y)
    assert torch.equal(both.prefix,patch.prefix)
    if mode=='R07':
        assert torch.equal(both.speech,patch.speech)
        assert torch.equal(both.local,patch.local) and torch.equal(both.ct,patch.ct)
    return dict(hi_one=stats(one),hi_batch=stats(mixed),hi_fixed=stats(both),bf_fixed=stats(patch),
             hi_comparison=compare(p,one,mixed),hi_fixed_comparison=compare(p,one,both),
             effect_of_projection_on_fixed=compare(p,patch,both),effect_of_fix_on_hi=compare(p,mixed,both))

def provenance():
    return {f:sha(ROOT/f) for f in ('cohort.json','mechanism.json','mechanism8.py','projection8.py','edges8.py','endpoint8.py','cpu_paths8.py')}
@torch.inference_mode()
def main(smoke):
    assert Path.cwd().resolve()==OLD.parent
    tic=time.perf_counter()
    tests=json.loads((ROOT/'detail.private.json').read_text())
    for fn,h in tests['files'].items():assert sha(fn)==h
    original=json.loads((ROOT/'mechanism.json').read_text())
    assert original['digest']==sha(ROOT/'mechanism8.py')
    assert original['cohort']==sha(ROOT/'cohort.json')
    g=read(OLD/'panel/fresh.gold.jsonl')
    assert len(g)==1982 and all(v['part']=='fresh' and v['source'] in {'magic','scene','ttrjs','luyin','douyin'} for v in g)
    obs=read(OLD/'panel/fresh.inputs.jsonl')
    assert [z['id'] for z in g]==[z['id'] for z in obs]
    if smoke:
        from cpu_paths8 import setup
        assert not torch.cuda.is_available()
        p=setup()
        # Simulate BF16 entry/exit rounding on CPU for a hook/shape test only.
        baseline=p.t.lm_head.forward
        p.t.lm_head.forward=lambda x:baseline(x.bfloat16().float()).bfloat16().float()
    else:
        smoke_doc=json.loads((ROOT/'project_cpu.json').read_text())
        assert smoke_doc['provenance']==provenance()
        torch.set_num_threads(2)
        props=torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(min(.64,13*2**30/props.total_memory))
        p=Probe()
        assert p.t.lm_head.weight.dtype==torch.bfloat16
        assert str(torch.__version__)==original['env']['torch'] and torch.cuda.get_device_name()==original['env']['gpu']
    head=p.t.lm_head
    weight=head.weight.detach().float()
    orig_dtype=head.weight.dtype
    saved_keys=provenance()
    print('[START] CPU check' if smoke else '[START] GPU',orig_dtype,'head32 MiB',weight.nbytes//1048576)
    cases=tests['cases']
    assert len(cases)==16 and [z['code'] for z in cases]==[z['code'] for z in original['cases']]
    store=ROOT/'projection_stream'
    if not smoke:store.mkdir(exist_ok=True)
    for case,reference in zip(cases,original['cases']):
        code=case['code'];mode=reference['primary'];i=case['index'];target=case['idx']
        assert mode==('R07' if code[1] in '578' else 'V51')
        if smoke and code!='D5':continue
        dst=store/(code+'.json')
        if not smoke and dst.exists():
            assert json.loads(dst.read_text())['provenance']==saved_keys
            print('[KEPT]',code);continue
        j=case['group']*16
        group=tests['groups'][j:j+16]
        assert group[i]==target
        if smoke:
            assert i!=15
            group=[target,group[-1]];i=0
        xs=[engine.read_audio(obs[k]['audio']) for k in group]
        assert all(0<len(x)<=480000 and not engine.silence_or_noise(x) for x in xs)
        assert len(xs[i])==case['frames'] and len(xs[i])<=400000
        allowed=set(g[target]['positive'])
        assert case['word'] in allowed
        base=p.t.lm_head.forward
        result=measure(p,case,mode,xs,i,allowed,weight,smoke)
        assert p.t.lm_head.forward==base and head.weight.dtype==orig_dtype
        result.update(code=code,primary=mode,provenance=saved_keys)
        if smoke:
            result.update(scope='D5 CPU hook check, two rows, FP32 eager plus artificial head rounding')
            save(ROOT/'project_cpu.json',result)
        else:
            save(dst,result)
            print('[ROW]',code,round(time.perf_counter()-tic,2),torch.cuda.max_memory_allocated()//2**20,'MiB')
    if not smoke:
        rows=[json.loads((store/(z['code']+'.json')).read_text()) for z in cases]
        save(ROOT/'projection.json',dict(cases=rows,provenance=saved_keys,head_copy_bytes=weight.nbytes,
              fp32_policy='F.linear FP32, TF32 disabled at projection',env=original['env']))
    print('[DONE]',p.calls,'calls',round(time.perf_counter()-tic,2),'s',0 if smoke else torch.cuda.max_memory_allocated()//2**20,'MiB')
if __name__=='__main__':
    try:
        ap=argparse.ArgumentParser();ap.add_argument('--cpu-check',action='store_true');args=ap.parse_args()
        main(args.cpu_check)
    except BaseException as exc:
        print('[ERROR]',type(exc).__name__,[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)][-10:])
        raise SystemExit(1)
