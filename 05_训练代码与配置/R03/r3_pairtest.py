"""PW02. Cold pair entry on an authorized development case only. Do not log private contents."""
import os,sys,subprocess,tempfile,signal,hashlib,time,socket,json
from pathlib import Path as P
import r3_split as sp
ac=sp.ac
APP=P('/root/autodl-tmp/Tiantai_ASR_R03')
D=P('runs/R03_PW02')
def main():
    assert __debug__ and P.cwd()==APP.parent/'tt_asr_R01' and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
    os.umask(0o077)
    assert APP.resolve()==APP and ac.digest(APP/'review_pair.py')==ac.digest('review_pair.py')
    assert ac.digest(sp.PART/'dev1.ids')=='16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
    items=sp.subset('dev1')
    assert len(items)==487
    x=next(r for r in items if r['id']=='validation-4245')
    assert x['group']=='scene' and '110_audio' not in x['a'] and x['sec']<6
    assert P(x['a']).is_file()and P(x['a']).resolve().is_relative_to(ac.D.resolve())
    D.mkdir(exist_ok=True,mode=0o700)
    b=dict(helper=ac.digest('review_pair.py'),id=sp.m.alias(x['id']),code=ac.digest(__file__))
    sp.bind(D/'binding.json',b)
    if sys.argv[1:] == ['check']:
        print('[READY PW02]',b['id']);return
    assert sys.argv[1:]==['run'] and not(D/'summary.json').exists()
    assert ac.read(APP/'MODEL.json')['tag']=='R03_F1' and ac.read(APP/'guard51'/'MODEL.json')['control']=='vcontrol'
    with tempfile.TemporaryDirectory(dir=D)as tmp:
        env={k:v for k,v in os.environ.items()if k in ('PATH','LANG','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH')}
        env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1',
            PYTHONNOUSERSITE='1',PYTHONUTF8='1',HOME=str(P(tmp).resolve()),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
        cmd=[str(APP/'runtime/bin/python'),'-B',str(APP/'review_pair.py'),x['a'],'--json']
        t=time.monotonic()
        z=subprocess.run(cmd,cwd=APP,env=env,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,stdin=subprocess.DEVNULL,timeout=540)
        r=json.loads(z.stdout);elapsed=time.monotonic()-t
        result=dict(elapsed=elapsed,code=z.returncode,complete=r['complete'],cues=len(r['review']),**{k:v for k,v in b.items()if k!='code'})
        for k in ['guard51','r03']:
            q=r[k];hyp=q['text']
            scores=sp.m.score(dict(ref=x['ref'],hyp=hyp,status='ok'if q['complete']else 'error'))
            result[k]=dict(complete=q['complete'],segments=q['returned_segments'],unattempted=q['unattempted_segments'],
                counts={v:scores[v] for v in ('errors','delete','insert','neg_miss','drop6','uncertain')})
        sp.bind(D/'summary.json',result)
        print('[PAIR CHECK]',r['complete'],len(r['review']),elapsed)
        assert z.returncode==0 and r['complete'] and all(r[k]['returned_segments']==1 for k in ['guard51','r03'])
if __name__=='__main__':
    try:main()
    except BaseException as e:
        tb=e.__traceback__
        while tb.tb_next:tb=tb.tb_next
        print('[FAIL PW02]',type(e).__name__,P(tb.tb_frame.f_code.co_filename).name,tb.tb_lineno)
        sys.exit(2)
