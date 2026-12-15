"""Paired interactive examples from actual deployed sessions. Only allowlisted dev1 non-call rows.
The deploy sessions run separately. Dict values contain predictions for the loopback page only.
"""
import json,os,socket,sys,hashlib,time,tempfile,signal,subprocess,re
from pathlib import Path as P
import r3_split as sp
import r3_listening as li
ac=sp.ac
APP=P('/root/autodl-tmp/Tiantai_ASR_R03')
G=APP/'guard51'
D=P('runs/R03_Live')
HASH='b5fcf69419df53e9c893338cda655c0e6c7a012a1ed47b4b051b6b592648874b'
FREEZE='119a5a9365c1062409c2e04d2d976e58ceff6f09173758abaf16560c7be6ca8f'
def check():
    assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c' and P.cwd()==APP.parent/'tt_asr_R01'
    assert APP.resolve()==APP and G.resolve()==G
    assert ac.digest(G/'MODEL.json')=='35657696265485d266c2e7f14b9afa9eebd0ae370f6fd6f096ea255d265f73d7'
    assert ac.digest('state/R03_frozen.json')==FREEZE
    assert ac.digest(sp.PART/'dev1.ids')=='16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
    p=P('runs/R03_panel/cards.json')
    assert ac.digest(p)=='cd8ff5e7178145daef156389aaa4eecf469d5aaa37145802e8fe25aa70893e2b'
    panel=ac.read(p)
    assert len({x['pcm']for x in panel})==len(panel)==228
    valid=[]
    for i in range(228):
        pool=panel[:i]+panel[i+1:]
        if hashlib.sha256(''.join(sorted(x['pcm']for x in pool)).encode()).hexdigest()==HASH:valid.append(pool)
    assert len(valid)==1
    meta=ac.read(ac.A/'validation_private.json')
    subset={int(x['id'].split('-')[1]):x for x in sp.subset('dev1')}
    keep={}
    for card in valid[0]:
        j=card['index'];x=subset[j]
        assert x['group']==card['source'] and x['group'] in li.SOURCES and x['ref']==card['ref']
        assert '110_audio' not in x['a'] and P(x['a']).resolve().is_relative_to(ac.D.resolve())
        assert P(x['a']).is_file() and x['sec']<=30
        assert card['pcm']==meta[j-1][3]
        keep[card['pcm']]=x['a']
    assert len(keep)==227
    D.mkdir(mode=0o700,exist_ok=True)
    sp.bind(D/'binding.json',dict(freeze=FREEZE,allow=HASH,script=ac.digest(__file__),source=ac.digest(p),n=227))
    return keep
def session(k,keep):
    control=k=='guard51'
    root=G if control else APP
    model=ac.read(root/'MODEL.json')
    assert model['freeze']==FREEZE
    assert all(ac.digest(root/n)==h for n,h in model['script'].items())
    if not control:assert (model['tag'],model['step'])==('R03_F1',4000)
    prog=[str(G/'run.sh'),'--session'] if control else [str(APP/'runtime/bin/python'),'-B','-u',str(APP/'session.py')]
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        env={k:v for k,v in os.environ.items() if k in ('PATH','LANG','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH')}
        env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1',
            PYTHONNOUSERSITE='1',PYTHONUTF8='1',HOME=str(P(tmp).resolve()),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
        start=time.monotonic()
        p=subprocess.Popen(prog,cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True)
        data={};n=0;incomplete=0;filtered=0;last=-30
        import select
        try:
            for j,(pcm,path) in enumerate(keep.items()):
                p.stdin.write((json.dumps(dict(audio=path))+'\n').encode());p.stdin.flush()
                if not select.select([p.stdout],[],[],120 if j==0 else 65)[0]:raise TimeoutError('live')
                row=json.loads(p.stdout.readline())
                t=row['text']
                assert type(t)==str and type(row['complete'])==bool
                incomplete+=int(not row['complete'])
                if row['complete'] and 0<len(t)<=125 and li.safe(t):data[pcm]=t
                else:filtered+=1
                n+=1
                if n==len(keep) or time.monotonic()-last>=12:
                    t0=n+(0 if control else len(keep))
                    ac.write(D/'progress.json',dict(done=t0,total=2*len(keep),ts=time.time(),tag='交付版双稿复查'))
                    last=time.monotonic();print('[LIVE]',k,n,flush=True)
            p.stdin.close()
            assert p.wait(timeout=30)==0 and not p.stdout.read().strip()
        except BaseException:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                p.wait(timeout=15)
            raise
    return data,dict(model=ac.digest(root/'MODEL.json'),total=n,filtered=filtered,incomplete=incomplete,session_s=time.monotonic()-start)
def go(keep):
    assert not (D/'summary.json').exists()
    data={};info={}
    for k in ('guard51','f1'):data[k],info[k]=session(k,keep)
    pairs={pcm:{k:v[pcm] for k,v in data.items()}for pcm in keep if all(pcm in v for v in data.values())}
    assert pairs
    sp.bind(D/'paired_live.json',dict(freeze=FREEZE,models={k:v['model']for k,v in info.items()},items=pairs))
    sp.bind(D/'summary.json',dict(models=info,pairs=len(pairs),sha256=ac.digest(D/'paired_live.json'),binding=ac.digest(D/'binding.json')))
    print('[DELIVERY PAIRS]',len(pairs))
if __name__=='__main__':
    os.umask(0o077)
    try:
        items=check()
        if sys.argv[1:]==['run']:go(items)
        elif sys.argv[1:]==['check']:print('[READY]',len(items))
        else:raise ValueError('mode')
    except BaseException as e:
        w=e.__traceback__
        while w.tb_next:w=w.tb_next
        print('[FAIL]',type(e).__name__,P(w.tb_frame.f_code.co_filename).name,w.tb_lineno)
        sys.exit(2)
