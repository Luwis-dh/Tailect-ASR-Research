"""ED01. Replicate the observed edge mismatch with the very same full short and word.
Check true long validation review alerts. No hypothesis, private path or token leaves the process.
"""
import sys,socket,hashlib,json,os,tempfile,subprocess,time,signal
from pathlib import Path as P
import numpy as np
import soundfile as sf
import r3_split as sp
import r3_runtimecheck2 as rc
ac=sp.ac
APP=P('/root/autodl-tmp/Tiantai_ASR_R03')
D=P('runs/R03_ED01')
def env(tmp):
    e={k:v for k,v in os.environ.items()if k in ('PATH','LANG','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH')}
    e.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1',
            PYTHONNOUSERSITE='1',PYTHONUTF8='1',HOME=str(tmp),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    return e
def prog(done,what):
    ac.write(D/'progress.json',dict(done=done,tag=what,total=3,ts=time.time()))
def fixtures(tmp):
    cases,info=rc.case_plan(ac,sp,tmp,None)
    old=ac.read(P('runs/R03_runtime/summary.json'))
    assert old['selection']['anchors']==info['anchors'] and info['long_full_copy_checked']
    paths={k:P(o['audio']) for k,_,o,_ in cases if k in ('short','lex','edge','long')}
    a,b=[ac.read_audio(paths[k])for k in ('short','lex')]
    edge=ac.read_audio(paths['edge'])
    cut=round(24.2*16000)
    assert round(len(edge)/16000,4)==30.5384 and np.array_equal(edge[cut-9600-len(a):cut-9600],a)
    assert np.array_equal(edge[cut+9600:cut+9600+len(b)],b)
    inputs={k:v for k,v in paths.items()if k!='long'}
    def add(k,*pieces):
        x=np.concatenate(pieces)
        f=tmp/(k+'.wav')
        sf.write(f,x,16000,subtype='FLOAT')
        assert np.array_equal(x,ac.read_audio(f))
        inputs[k]=f
    zeros=lambda n:np.zeros(int(round(n*16000)),dtype=np.float32)
    add('front',edge[:cut]);add('back',edge[cut:])
    add('short_with_tail',a,zeros(.6));add('word_with_head',zeros(.6),b)
    add('word_with_tail',b,zeros(2))
    for i in (1,5,10,15,20):
        add('short_at_'+str(i),zeros(i),a,zeros(.6))
    add('both_short_pause',a,zeros(1.2),b,zeros(2))
    add('edge_shift',zeros(.4),edge)
    add('edge_replay',edge)
    return inputs,paths['long'],info['anchors']
def engine(tag,inputs,tmp):
    controller=tag=='guard51';who=APP/'guard51' if controller else APP
    cmd=[str(who/'run.sh'),'--session'] if controller else [str(APP/'runtime/bin/python'),'-B','-u',str(APP/'session.py')]
    lines=''.join(json.dumps({'audio':str(p)})+'\n'for p in inputs.values())
    t=time.monotonic()
    p=subprocess.Popen(cmd,env=env(tmp),cwd=who,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,start_new_session=True)
    try:data,_=p.communicate(lines,timeout=480)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=20);raise
    assert p.returncode==0
    rows=dict(zip(inputs,map(json.loads,data.splitlines()),strict=True))
    first,second=[rc.clean(rows[k]['text'])for k in ('short','lex')]
    out={}
    for k,y in rows.items():
        normalized=rc.clean(y['text'])
        seg=y['segments']
        out[k]=dict(seconds=sf.info(inputs[k]).duration,elapsed=y['elapsed'],complete=y['complete'],
            chars=len(normalized),has_first=bool(first and first in normalized),has_second=bool(second and second in normalized),
            ordered=bool(first and second and first in normalized and second in normalized.split(first,1)[1]),
            marked='[不确定]'in y['text']or'[听不清]'in y['text'],
            parts=[dict(start=r.get('start'),end=r.get('end'),chars=len(rc.clean(r['hyp'])),status=r['status'],
                conflict=bool(r.get('critical_conflict')),matches_first=rc.clean(r['hyp'])==first,matches_second=rc.clean(r['hyp'])==second,
                distance_first=sp.m.score(dict(ref=first,hyp=r['hyp'],status='ok'))['errors'],
                distance_second=sp.m.score(dict(ref=second,hyp=r['hyp'],status='ok'))['errors']) for r in seg])
    return dict(session_wall_s=time.monotonic()-t,rows=out,exact_replay=rows['edge']['text']==rows['edge_replay']['text'],
        match_isolated=rc.clean(rows['edge']['text'])==rc.clean(rows['front']['text']+rows['back']['text']))
def long_case(tmp,path):
    cmd=[str(APP/'runtime/bin/python'),'-B',str(APP/'review.py'),str(path),'--json']
    t=time.monotonic()
    p=subprocess.run(cmd,env=env(tmp),cwd=APP,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=590)
    result=json.loads(p.stdout)
    assert p.returncode in (0,2)
    out=dict(elapsed_wall_s=time.monotonic()-t,return_code=p.returncode,complete=result['complete'],alerts=len(result['review']))
    raw=json.loads((ac.D/'long_validation.jsonl').read_bytes().strip())
    ref=raw.get('text','').split('<asr_text>')[-1].strip()
    for k in ['guard51','r03']:
        y=result[k]
        part=[]
        for r in y['segments']:
            warned=any(x['start']==r.get('start')and x['end']==r.get('end') and any(y['name'] in w and '关键信息有冲突'in w for w in x['reasons'])for x in result['review'])
            part.append(dict(start=r.get('start'),end=r.get('end'),status=r['status'],
                chars=len(rc.clean(r['hyp'])),marked='[不确定]'in r['hyp'],has_alternate=bool(r.get('alternate_review')),
                conflict=bool(r.get('critical_conflict')),critical_alert=warned))
        out[k]=dict(complete=y['complete'],parts=part)
        if ref and y['complete']:
            stat=sp.m.score(dict(ref=ref,hyp=y['text'],status='ok'))
            out[k]['ref_counts']={v:stat[v]for v in ['chars','errors','delete','insert','drop6','neg_miss','number_miss','fact_miss']}
    return out
def go():
    os.umask(0o077)
    assert __debug__ and P.cwd()==APP.parent/'tt_asr_R01' and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
    assert ac.digest(APP/'review.py')==ac.digest('review.py') and ac.digest('review_pair.py')==ac.digest(APP/'review_pair.py')
    assert ac.digest(APP/'MODEL.json')=='0e27f25b8d7237c8a24324b7ae5190857d2322b1dd553c882dd0208afd0442af'
    assert ac.digest(APP/'guard51'/'MODEL.json')=='35657696265485d266c2e7f14b9afa9eebd0ae370f6fd6f096ea255d265f73d7'
    assert ac.digest('runs/R03_runtime/summary.json')=='0ac0502159740bb98e9a6284b0b7d34cbeb2ad199e261a1d042a84195d3bcdff'
    D.mkdir(mode=0o700,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=D.resolve())as home:
        tmp=P(home)
        inputs,long,anchors=fixtures(tmp)
        base=dict(script=ac.digest(__file__),review=ac.digest(APP/'review.py'),helper=ac.digest('review_pair.py'),
            anchors=anchors,initial=ac.digest('runs/R03_runtime/summary.json'),fixture_source=ac.digest(rc.__file__))
        sp.bind(D/'binding.json',base)
        if sys.argv[1:]==['check']:
            print('[ED01 ready]',len(inputs));return
        assert sys.argv[1:]==['run'] and not (D/'summary.json').exists()
        prog(0,'交付版首尾停顿')
        for j,tag in enumerate(('new','guard51')):
            base[tag]=engine(tag,inputs,tmp);prog(j+1,tag)
        base['long']=long_case(tmp,long);prog(3,'双稿首段冲突')
        sp.bind(D/'summary.json',base)
        print('[ED01]',base['long']['complete'],base['long']['alerts'])
        assert base['long']['complete'] and all(not z['conflict'] or z['critical_alert']for k in ('r03','guard51')for z in base['long'][k]['parts'])
if __name__=='__main__':
    try:go()
    except BaseException as e:
        tb=e.__traceback__
        while tb.tb_next:tb=tb.tb_next
        print('[ED01 ERROR]',type(e).__name__,P(tb.tb_frame.f_code.co_filename).name,tb.tb_lineno)
        sys.exit(2)
