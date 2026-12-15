"""CPU intervention limited to the final projection.
All other modules run FP32 eager as in cpu_paths8. This is a controlled
rounding experiment on historical recordings, not a CUDA emulation.
"""
import sys,time,resource,traceback,json,hashlib
from pathlib import Path
from cohort8 import ROOT,OLD,read,digest,sha,save
from cpu_paths8 import setup,engine,score7
import torch
def stats(y,z,mode,g):
    return dict(matches_legacy_gpu_single=digest(y.text)==z['hash']['one_'+mode],
                matches_legacy_gpu_batch=digest(y.text)==z['hash']['batch_'+mode],
                term=z['word'] in score7.assign(y.text,set(g['positive']),True),
                take_steps=[i for i,r in enumerate(y.route) if r['take']])
def compact(p,a,b):
    # Report only information up to the first divergent token, under the exact same prefix.
    r=p.compare(a,b)
    assert r['position'] and r['decoder_input']['same'] and r['mel']['same'] and r['voice']['same']
    assert r['same_first_hidden']
    if 'side' in r:assert all(v['same'] for v in r['side'].values())
    v=dict(same_tokens=r['same_tokens'],same_text=r['same_text'],same_logits=r['same_all_logits'])
    if 'first' in r:
        f=r['first']
        assert f['hidden']['same']
        for q in f['traces']:
            q['pair_actual']=q.pop('pair_bf16')
            q['pair_fp64_unrounded_state']=q.pop('pair_linear64')
        v.update(first_step=f['step'],leader_same=f['before_same'],traces=f['traces'])
    return v
@torch.inference_mode()
def run():
    tic=time.perf_counter()
    assert Path.cwd().resolve()==OLD.parent
    plan=json.loads((ROOT/'detail.private.json').read_text())
    for fn,h in plan['files'].items():assert sha(fn)==h
    g=read(OLD/'panel/fresh.gold.jsonl')
    assert len(g)==1982 and all(v['part']=='fresh' and v['source'] in {'magic','scene','ttrjs','luyin','douyin'} for v in g)
    obs=read(OLD/'panel/fresh.inputs.jsonl')
    assert [z['id'] for z in obs]==[z['id'] for z in g]
    p=setup();head=p.t.lm_head;call=head.forward
    print('[START] cpu only, FP32 eager')
    exact=all(torch.equal(x,x.bfloat16().float()) for x in head.weight.split(1024))
    out=ROOT/'round_stream';out.mkdir(exist_ok=True)
    jobs=[z for z in plan['cases'] if z['code'].startswith('D')]
    assert len(jobs)==8
    for case in jobs:
        code=case['code'];i=case['idx']
        dst=out/(code+'.json')
        if dst.exists():
            assert json.loads(dst.read_text())['sha']==sha(__file__)
            continue
        mode='V51' if case['result']=='both' else 'R07'
        x=engine.read_audio(obs[i]['audio'])
        assert len(x)==case['frames'] and len(x)<=400000
        a=p.run(mode,[x],0,case)
        answer=dict(mode=mode,code=code,baseline=stats(a,case,mode,g[i]),sha=sha(__file__))
        for name,h,r in [('round_output',False,True),('round_input',True,False),('round_both',True,True)]:
            def apply(z):
                q=call(z.bfloat16().float() if h else z)
                return q.bfloat16().float() if r else q
            head.forward=apply
            try:b=p.run(mode,[x],0,case)
            finally:head.forward=call
            detail=compact(p,a,b)
            answer[name]=dict(score=stats(b,case,mode,g[i]),compare=detail)
        save(dst,answer)
        print('[ROW]',code,[answer[k]['compare']['same_tokens'] for k in ['round_output','round_input','round_both']],round(time.perf_counter()-tic,2))
    save(ROOT/'round_head.json',dict(digest=sha(__file__),utility=sha(ROOT/'cpu_paths8.py'),probe=sha(ROOT/'mechanism8.py'),
           source=sha(ROOT/'cohort.json'),torch=str(torch.__version__),weight_exact_bf16=exact,
           cases=[json.loads((out/(z['code']+'.json')).read_text()) for z in jobs]))
    print('[DONE]',p.calls,'calls elapsed seconds',round(time.perf_counter()-tic,2),
          'peak RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
if __name__=='__main__':
    try:run()
    except BaseException as ex:
        print('[ERROR]',type(ex).__name__,[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(ex.__traceback__)][-10:])
        raise SystemExit(1)
