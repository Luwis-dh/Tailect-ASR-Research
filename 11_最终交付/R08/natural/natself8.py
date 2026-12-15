"""Fully synthetic regression of all exported fields. Never loads a real panel or a model."""
from natmetrics8 import *
from tempfile import TemporaryDirectory
import contextlib,io
def reject(call):
    try:call()
    except AssertionError:return 1
    raise RuntimeError('invalid synthetic evidence accepted')
def simulate(base,width):
    n=196;k=width//2;count=64 if width==120 else 53
    words=['w%04dz'%i for i in range(width)]
    tags=[dict(word=w,grade=2 if i%k<11 else 0,freq=0 if k==60 else 2,edge=bool(i%3),
               sources=(i%5)+1,matched=i%k,pos=i<k) for i,w in enumerate(words)]
    g=[dict(id=str(i),ref='u'+(words[i%k] if i<count else 'q')+'z',sec=2.,group=str(i//2)) for i in range(n)]
    parts=dict(all=list(range(n)),strict=list(range(10,39)),clear=list(range(10,23)),
               tiny=list(range(4)),identity_sparse=list(range(8)),few_positives=list(range(count-4,count+15)))
    m=access(g,tags,parts)
    assert m.y.sum()==count and (m.y.any(1)==(np.arange(n)<count)).all()
    q=base/'demo.jsonl'
    def save(x):q.write_text(''.join(canonical(z)+'\n' for z in x))
    models={}
    for key in MODELS:
        raw=[]
        for i,z in enumerate(g):
            true=z['ref'];current=key in ('r07','r08','script','swap')
            text=(true if key=='r08' else ('uqz'+(words[-1] if i%10==0 else '')))
            row=dict(id=i,text=text,complete=True,perf=dict(time=.02,peak=2,duration=2.))
            if current:
                row['hits']=[]
                for a,w in enumerate(words[:3 if key=='r07' else 4]):
                    status=dict(reason=list(HISTORY)[a]) if key=='r07' else dict(state=STATES[a])
                    row['hits'].append(dict(word=w,start=.1,end=.3,**status))
            raw.append(row)
        save(raw[::-1]);models[key]=text_pipeline(g,m,q,key)
    count_bad=0
    save(raw[1:]+[raw[1]]);count_bad+=reject(lambda:text_pipeline(g,m,q,'r08'))
    save(raw[:-1]);count_bad+=reject(lambda:text_pipeline(g,m,q,'r08'))
    raw[-1]['hits'][0]['word']='foreign';save(raw);count_bad+=reject(lambda:text_pipeline(g,m,q,'r08'))
    assert all(models['r08'].mentions[l].sum()==n*(j+1) for j,l in enumerate(LEVELS))
    assert not models['r08'].err.any()
    assert np.array_equal(models['r08'].mentions['literal'],m.y)
    rng=np.random.default_rng(944)
    u=rng.uniform(0,.39,m.y.shape)
    u[m.y]=.5
    # One same-score competitor for a conservative rank check. The last row is silent.
    u[0,-1]=.5;u[-1]=-50.
    sound={};p=base/'demo.npz'
    stamp=None
    def inputs(values):
        return dict(qid=np.array(m.qid[::-1]),rid=np.array(words[::-1]),raw=values[::-1,::-1],
                    score=values[::-1,::-1].copy(),t=np.zeros_like(values))
    for key in ACOUSTIC:
        s=u if key=='primary' else np.roll(u,3,axis=1)
        stamp=inputs(s)
        np.savez(p,**stamp)
        sound[key]=acoustic_pipeline(m,p,None if key=='r07' else .5)
    assert sound['primary'].rank['score'][0,0]==2 and sound['primary'].ties['score'][0,0]
    assert sound['primary'].pred.sum()==count+1 and not sound['primary'].pred[-1].any()
    assert np.allclose(sound['primary'].score[:-1],u[:-1]) and sound['primary'].silent.sum()==1
    assert ap(np.array([True,False]),np.array([.5,.5]))==.5
    for a,v in [('score',np.ones_like(u)),('score',np.full_like(u,np.nan)),('raw',u.T),('t',np.full_like(u,2.2)),
                ('qid',np.repeat('0',n)),('rid',np.repeat('0',width))]:
        np.savez(p,**{**stamp,a:v});count_bad+=reject(lambda:acoustic_pipeline(m,p,.5))
    result=evaluate(m,models,sound)
    assert not set(result)&{'tiny','identity_sparse','few_positives'}
    assert {'all','strict','clear','all+negative_terms','no_annotation'}<=set(result)
    assert all(q['n']>=5 and q['groups']>=5 and (not q['events'] or q['positive_segments']>=5 and q['positive_groups']>=5) for q in result.values())
    r=result['all']
    assert r['asr']['r08']['literal']['recall']==r['asr']['r08']['literal']['f1']==1
    assert r['asr']['r08']['transcript']['cer']==0 and r['asr']['v51']['literal']['recall']==0
    assert r['sound']['primary']['score']['top1']==count-1 and r['sound']['primary']['score']['top5']==count
    assert r['sound']['primary']['reported']['fp']==1 and r['sound']['primary']['reported']['tp']==count
    assert r['sound']['primary']['reported']['fp_per_hour']==ratio(3600,392)
    assert 'reported' not in r['sound']['r07']
    assert r['changes']['text_minus_v51']['literal']['gain']==count
    assert r['changes']['sound_minus_swap']['score_top1']['gain']==count-1
    assert r['ci95']['block']['text_minus_r07']['recall']==[1.,1.]
    assert r['ci95']['matched']['text_minus_v51']['recall']==[1.,1.]
    # Exercise exactly the output scrubber on synthetic calculations, with no retained transcript.
    with contextlib.redirect_stdout(io.StringIO()):
        import natbase8
        save_n=natbase8.N
        try:
            natbase8.N=base
            fake=base/'score.json'
            public(fake,dict(results=result,performance={k:v.performance for k,v in models.items()}))
            assert all(w not in fake.read_text() for w in words[:3])
            count_bad+=reject(lambda:public(base/'bad.json',{'text':'invalid'}))
        finally:natbase8.N=save_n
    return dict(rows=n,labels=width,events=count,asr=len(models),acoustic=len(sound),rejects=count_bad,
            censored_small_tests=3,paired_intervals=True,verified_threshold=True,conservative_tie=True,series=len(result))
def main():
    assert sys.flags.optimize==0 and not os.getenv('CUDA_VISIBLE_DEVICES')
    report={}
    for width in (120,92):
        with TemporaryDirectory(dir=N,prefix='sim-') as tmp:report[str(width)]=simulate(Path(tmp),width)
    public(N/'simulation8.json',dict(sets=report,script=sha(__file__),metrics=sha(N/'natmetrics8.py'),base=sha(N/'natbase8.py')))
if __name__=='__main__':
    try:main()
    except Exception as e:fail(e)
