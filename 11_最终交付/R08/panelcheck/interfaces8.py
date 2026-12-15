"""CPU-only, isolated synthetic interface checks. Execute selected method bodies, never module globals.
No imported model, no real query, no label file, no pre-existing score or prediction file.
"""
from lineage8 import R,ROOT,sha,commit
from types import SimpleNamespace as NS
from collections import Counter,defaultdict
from pathlib import Path
from rapidfuzz.distance import Levenshtein as L
from sklearn.metrics import average_precision_score
from contextlib import contextmanager,redirect_stdout
from tempfile import TemporaryDirectory
from torch.nn import functional as F
import ast,os,time,fcntl,re,json,hashlib,math,sys,io,traceback,numpy as np,torch

SOURCE={}
def source(file,defs,cls=None,env=None,constants=''):
    path=R/('panel' if file in ['score8','hearmetrics8','widemetrics8','rules8'] else 'core')/(file+'.py')
    stamp=sha(path)
    assert SOURCE.setdefault(file,stamp)==stamp
    body=ast.parse(path.read_bytes()).body
    if cls:body=next(x for x in body if isinstance(x,ast.ClassDef) and x.name==cls).body
    selected=[x for x in body if isinstance(x,ast.FunctionDef) and x.name in defs.split()]
    assert len(selected)==len(defs.split())
    if env is None:env=dict(np=np,NS=NS,torch=torch,F=F,math=math,hashlib=hashlib,time=time,os=os,json=json,re=re,fcntl=fcntl,L=L,average_precision_score=average_precision_score)
    for x in body:
        if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id in constants.split():
            env[x.targets[0].id]=ast.literal_eval(x.value)
    assert set(constants.split())<=set(env)
    exec(compile(ast.Module(body=selected,type_ignores=[]),file+'.py','exec'),env)
    return env

def expect_error(fn):
    try:fn()
    except AssertionError:return 1
    raise RuntimeError('unrejected simulated invalid input')
def tests():
    env=source('choice8','span_delta unpack')
    candidates=[dict(left=2,right=8)]
    scores=np.array([[[0,0],[-.2,0],[-.3,0]],[[0,0],[-.4,0],[-.2,0]]])
    r=env['unpack'](candidates,[[1,2,3],[1,4,3]],scores,scores)[0]
    assert r['right']==8 and abs(r['suffix_gain']-.1)<1e-6
    env=source('evidence8','average soundscore permutation')
    x=torch.zeros(30,1);x[2,0]=3.2
    a=torch.ones_like(x);a[25,0]=1.65
    actual=float(env['soundscore'](dict(gridB=x,an=a),{'gridB':1},2.8).item())
    joint=float((x+2.8*(a-1)).amax().item())
    assert actual>4.1>joint
    ep=dict(independent=round(actual,4),synchronized=round(joint,4),gap_frames=23,cut=4.1)
    env=source('lesson8','cues')
    d={k:torch.rand(2,23,8) for k in ['gridA','gridB','a','b']};mask=torch.ones((2,23),dtype=torch.bool)
    def same(a,b):return all(torch.equal(x,y) for x,y in zip(a,b,strict=True))
    for mode,changes in [('audio',['b']),('script',['a','gridA','gridB'])]:
        altered={**d,**{k:d[k]*110 for k in changes}}
        assert same(env['cues'](d,mask,mode=mode),env['cues'](altered,mask,mode=mode))
        assert not same(env['cues'](d,mask),env['cues'](altered,mask))
    sv=source('sensors8','descriptor motion related aggregate draw')
    ck=source('calibrate8','scope metrics')
    h=torch.randn(2,23,16);refs=torch.randn(7,16,16)
    head=(torch.randn(32,16),torch.randn(32));roll=torch.arange(32);roll[1:]=torch.roll(roll[1:],1)
    where=torch.randint(23,(2,7))
    def features(r):
        key=sv['descriptor'](refs,r)
        f=[v[None,:].expand_as(where) for v in sv['motion'](key)]
        f+=sv['related'](sv['descriptor'](h,r),key,mask,where)
        return torch.stack(f,-1)
    f=features(head);rollf=features(tuple(t[roll] for t in head))
    assert torch.allclose(f,rollf,atol=1e-5,rtol=1e-5)
    hf=features(tuple(torch.randn_like(t) for t in head))
    scopes=[]
    for unit,extra in [('',False),('',True),('u',False),('u',True)]:
        cols=5+8*(4+int(extra)+int(bool(unit)))+36
        spec=dict(unit=unit,extra=extra)
        retained=ck['scope'](spec,cols,'noctc');idx=retained[retained>=cols-36]-cols
        assert -23 not in idx and not torch.equal(f[...,[-23]],hf[...,[-23]])
        assert torch.equal(f[...,idx],hf[...,idx])
        assert ck['scope'](spec,cols,'sizeonly').tolist()==[0,cols-36]
        scopes.append(dict(all=cols,kept=len(retained),kept_tail=len(idx)))
    pre=np.array([.0001,0.]);post=pre+.001*np.array([0.,1.])
    assert pre.argmax()!=post.argmax()
    tie=np.array([[.5,.5]]);y=np.array([[True,False]])
    dev=source('hearddev8','report')['report'](y,tie,1.,[.5])
    train=ck['metrics'](tie[0],y[0]);ap=source('widemetrics8','ap8')['ap8'](y[0],tie[0])
    assert dev['p80'] is None and dev['bestf']==.6667 and not dev['top'] and dev['curve'][0][3]==.5 and ap==.5
    assert train['p75']==train['p90']==[0,None]
    return dict(choice_right=r['right'],suffix_gain=round(r['suffix_gain'],5),peaks=ep,
                lesson_controls=2,nonblank_invariant=True,feature_retention=scopes,
                residual_can_reorder_unlike_scores=True,dev_p80_threshold=dev['p80'],dev_bestf=dev['bestf'],
                train_p90_threshold=train['p90'][1],actual_precision=.5,actual_f1=round(2/3,6),actual_ap=ap)
def once(path,content):
    if path.exists():assert path.read_bytes()==content
    else:
        with path.open('xb') as stream:stream.write(content)
def simulate_acoustic(work,part,cols):
    primary=not part.startswith('wide')
    n=27
    e=source('sound8','record',cls='Acoustic')
    source('sound8','run',env=e)
    score=source('hearmetrics8','perm matrix')
    wide=source('widemetrics8','permutation readmatrix')
    sx=source('evidence8','permutation');source('sonar8','shuffled',env=sx)
    words=['S%04d'%i for i in range(cols)]
    ids=['Q%04d'%i for i in range(n)]
    # Deliberately reverse both axes in the mock engine.
    data=[dict(id=ids[i],audio=i) for i in range(n-1,-1,-1)]
    rich=NS(methods=['unicorn'],ids=words[::-1],configure=lambda p:None)
    base=np.arange(cols,dtype=np.float32)*.001
    def read(i):return np.repeat(np.array([0.,0.] if i==0 and primary else [i+1,i+101],dtype=np.float32),16000)
    def one(x):
        i=int(x[0]);assert i
        j=i%100
        raw=base+j+(12 if i<100 else 1);adj=base+j+(1 if i<100 else 5)
        loc=np.zeros(cols,dtype=np.float32)+(1 if i<100 else 4)
        return torch.tensor(np.stack([raw,adj,loc])[None,:,:])
    en=NS(bounds=lambda x,pauses:[(0,16000,False),(16000,len(x),False)],read_audio=read)
    rich.one=one;rich.record=lambda x:e['record'](rich,x)
    q=work/(part+'.mock');q.write_text('input')
    (work/(part+'.json')).write_text('bank')
    e.update(engine=en,floor=lambda y:not y.any(),queries=lambda p:data,query_source=lambda p:q,B=work,
             group=lambda p:p,write_or_check=once,sha=sha,__file__=R/'core/sound8.py')
    sample=rich.record(read(5))[0]
    assert np.allclose(sample[0],base+7) and np.allclose(sample[1],base+11) and np.allclose(sample[2],1+4/13)
    e['torch']=NS(stack=torch.stack,cuda=NS(max_memory_allocated=lambda:0))
    invoke=lambda:e['run'](rich,part,work)
    with redirect_stdout(io.StringIO()):invoke();invoke()
    file=work/part/'unicorn.npz'
    with np.load(file) as z:b={k:z[k] for k in z.files}
    assert b['raw'].shape==(n,cols)
    for mode in ('salt','swap'):
        path=work/part/(mode+'.npz')
        sx['shuffled'](file,path,mode);sx['shuffled'](file,path,mode)
        order=sx['permutation'](b['rid'].tolist(),mode)
        assert sorted(order)==list(range(cols)) and not any(i==v for i,v in enumerate(order))
        if mode=='salt':
            seq=sorted(range(cols),key=lambda i:hashlib.sha256(('R08-fixed-swap8|'+str(b['rid'][i])).encode()).hexdigest())
            assert [order[k] for k in seq]==seq[-1:]+seq[:-1]
        with np.load(path) as t:
            for k in ['qid','rid']:assert np.array_equal(t[k],b[k])
            for k in ['raw','score','t']:assert np.array_equal(t[k],b[k][:,order])
    rejects=0
    if primary:
        m=NS(n=n,m=cols,words=words,qid=ids,sec=np.full(n,2.),y=np.eye(n,cols,dtype=bool),active=np.ones(n,bool))
        consume=lambda path:score['matrix'](path,m,7.)
        out=consume(file)
        assert out.check['floor_rows']==1 and out.silent[0] and np.isneginf(out.raw[0]).all()
        assert out.ranks['raw'][0,0]==cols and out.ties['raw'][0,0] and not out.marks[0].any()
        assert np.array_equal(out.raw[1:],b['raw'][::-1,::-1][1:]) and out.marks[1,-1]
        bad_time=b['t'].copy();bad_time[0,0]=2.13
        np.savez(work/'bad.npz',**{**b,'t':bad_time})
        rejects+=expect_error(lambda:consume(work/'bad.npz'))
    else:
        consume=lambda path:wide['readmatrix'](path,dict(qid=ids,rid=words))
        r,s,c=consume(file)
        assert np.array_equal(r,b['raw'][::-1,::-1]) and np.array_equal(s,b['score'][::-1,::-1])
        assert c['reordered_references']>=cols-1 and c['reordered_queries']>=n-1
    for key,repl in [('qid',np.repeat(b['qid'][0],n)),('rid',np.repeat(b['rid'][0],cols)),
                    ('raw',np.zeros_like(b['raw'])),('score',np.full_like(b['score'],np.nan))]:
        np.savez(work/'bad.npz',**{**b,key:repl})
        rejects+=expect_error(lambda:consume(work/'bad.npz'))
    np.savez(file,**{**b,'raw':b['raw']+.5})
    with redirect_stdout(io.StringIO()):rejects+=expect_error(invoke)
    return dict(n=n,cols=cols,injected_bad_cases_rejected=rejects,sentinel=primary,axes_realigned=True,
                salt_swap_bijection=True,segment_by_score=True,restart_equal=True)
def simulate_asr(work):
    r=source('run8','dump once immutable_hash locked chunks unwind summarize one')
    s=source('score8','pred8',constants='REASON TAGS LAYERS')
    source('rules8','literal8 assign8',env=s)
    s.update(Counter=Counter,defaultdict=defaultdict,norm=lambda s:s,subset=lambda s,t:'',DIG=(),NEG=(),ALT8={})
    panel='core';root=work/'mocktext'
    q=work/'fake.in';q.write_text('synthetic')
    bank=work/'fake.bank';bank.write_text('synthetic bank')
    d=[dict(id=i,audio=i) for i in range(8)]
    vocab={'ab','cd','ef','gh'};target='abcd'
    cm=NS(max_memory_allocated=lambda:0,max_memory_reserved=lambda:0,synchronize=lambda:None,reset_peak_memory_stats=lambda:None)
    class Interruption(Exception):pass
    bucket=[]
    class Fake:
        def __init__(self,k):self.k=k
        def transcribe(self,x):
            assert type(x)==np.ndarray and x.shape==(32000,)
            t=int(x[0]);bucket.append((self.k,t))
            if len(bucket)==4:raise Interruption()
            ans=dict(text=target,complete=True,segments=[dict(start=0.,end=2.,status='ok',hyp=target)])
            if self.k!='asr':
                tag='reason' if self.k=='prior' else 'state'
                keys=list(s['REASON']) if self.k=='prior' else s['TAGS']
                ans['hits']=[dict(word=w,start=np.float32(.2),end=np.float32(.6),**{tag:key}) for key,w in zip(keys,sorted(vocab))]
            return ans
    en=NS(read_audio=lambda i:np.full(32000,i,np.float32))
    r.update(GOLD_FREE=('core',),DIAG=(),torch=NS(cuda=cm,is_tensor=torch.is_tensor),
             with_lock=contextmanager(r['locked']),sha_file=sha,bank8=lambda *args:bank,path8=lambda p:q,
             in8=lambda p:d,assignment=lambda *args:None,constructor=lambda cfg,_:(Fake(cfg['method']),en))
    gold=[dict(id=i,ref=target) for i in range(8)]
    frame=[dict(raw={'ab','cd'},allowed={'ab','cd'},digits='',neg='',sec=2.) for _ in d]
    for method,expected in [('current',4),('prior',3),('asr',0)]:
        call=lambda:r['one'](panel,method,dict(method=method),root,'mock')
        with redirect_stdout(io.StringIO()):
            if method=='current':
                try:call()
                except Interruption:pass
                else:raise AssertionError()
                path=root/'current.journal'
                assert len(r['chunks'](path))==3
                with path.open('ab') as f:f.write(b'{')
            call();call()
        path=root/(method+'.jsonl');a=r['chunks'](path)
        assert [k for name,k in bucket if name==method]==([0,1,2,3]+list(range(3,8)) if method=='current' else list(range(8)))
        assert json.loads((root/(method+'.summary.json')).read_text())['outputs']==sha(path)
        consume=lambda pred:s['pred8'](gold,pred,frame,vocab)
        out=consume(a[::-1])
        assert all(len(o['state'])==expected and o['window_errors']==o['invalid_write']==0 for o in out)
        if expected:
            assert all(o['mentions']['accept']=={'ab','cd'} and len(o['mentions']['all_states'])==expected for o in out)
        else:assert all('accept' not in o['mentions'] for o in out)
        expect_error(lambda:consume(a[:-1]+[a[0]]))
        expect_error(lambda:r['one'](panel,method,dict(method=method),root,'changed'))
    return dict(pipelines=3,rows_each=8,states=[4,3,0],broken_tail_recovered=True,rejects=6)
def main():
    assert not os.getenv('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(271828)
    with TemporaryDirectory(dir=ROOT,prefix='simulation-') as tmp:
        w=Path(tmp)
        data=dict(invariants=tests(),asr=simulate_asr(w),
                  acoustic={p:simulate_acoustic(w,p,n) for p,n in [('core',117),('cut',160),('wideA',181),('wideB',180)]},
                  sources=SOURCE,script=sha(__file__))
    commit('interfaces8.json',data)
if __name__=='__main__':
    try:main()
    except Exception as err:
        print('[STOP]',type(err).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(err.__traceback__)])
        sys.exit(1)
