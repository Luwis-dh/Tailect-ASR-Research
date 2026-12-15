"""Offline reproducibility checks. No recordings, per-record predictions or model files."""
from pathlib import Path
import hashlib,itertools,sys,json
from lessons import TEACH,verify,redact
D=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf8'))
def basic():
    assert not sys.flags.optimize
    lock=D/'freeze.sha256'
    assert sha(lock)=='559a9c2122f71c96965849168bd5db793be97f6e618b02b582fdb21e518e8dbb'
    for line in lock.read_text().splitlines():
        h,k=line.split('  ',1)
        assert '/' not in k and '\\' not in k and sha(D/k)==h,k
    assert sha(D/'sampling.json')=='50358af347c45ecd2840d6853e491e86b8177d848cd61ec193e8efe9b568d245'
    assert sha(D.parent/'meaning/catalog.jsonl')=='80d2e3b516ccf3161fb8d8e04d43f3d1fdc062ec23fc402806b03fb4ab8d7fb4'
    assert sha(D.parent/'meaning/bank.jsonl')=='3dc13235e7767b9ae15ff2284aa8840ad08d6abb855ab845137556c7fa9ca673'
    g=verify()
    titles={json.loads(q)['word'] for q in (D.parent/'meaning/bank.jsonl').read_text(encoding='utf8').splitlines()}
    assert set(TEACH)==titles and len(titles)==82
    assert all(z not in redact(' '.join(titles)) for z in titles)
    counts=read(D/'sampling.json')
    assert len(g)==len(counts['cells'])==35 and sum(sum(s) for s in counts['cells'].values())==472
    for m in g:
        t=counts['cells'][m['id']]
        assert min(t)>0 and (t[0]+t[1]+1)//2==t[2]
    print('[VERIFY] predeclared files, 82 meanings, 35 questions, 472 events')
    return g,counts
def mock(g,counts):
    import numpy as np
    from probe import ARMS,ORDER,decode,build_inputs,maps,prompt
    from judge import decision,result,fake
    fake()
    names={d['id']:d for d in g};idx=0;data=[];plain={};reference={};sound={}
    for f,nums in counts['cells'].items():
        q=names[f]
        for c,n in enumerate(nums):
            for j in range(n):
                k=str(idx);idx+=1
                tag='sim_'+k
                title=q['words'][c][0] if c<2 and q['suite']=='pair' else q['words'][0][0] if c<2 else ''
                word=title or '生日'
                sound[k]=([word]+sorted(set(TEACH)-{word}),1.,{})
                plain[k]='人工检查'+word
                reference[k]={'reference':'模拟'}
                data.append(dict(id=k,grp=f,suite=q['suite'],target=c,seen=False,group='x',title=title,
                        prompt_seen=False,tier='pre',tag=tag,form='near',source='magic',script=k))
    jobs,links=build_inputs(names,data,plain,reference,sound)
    adj,random=maps(names)
    assert len(jobs)==len(set(jobs)) and len(links)==472
    for e,link in zip(data,links,strict=True):
        assert not any(w in prompt(names[e['grp']],*jobs[link['hear']][1:],0) for w in TEACH)
        y=e['target']
        def mock_output(z):
            logits=[[2. if i==z else .5 for i in order] for order in ORDER]
            return decision(logits)
        orig=mock_output(y);opp=mock_output(1-y if y!=2 else 2)
        forms={k:opp if k in ('cross','oracleCross','jointCross','mixedCross') else orig for k in link}
        forms.update(literal=orig,refLiteral=orig)
        e.update(ans=forms,rank=1,top1=True,top3=True,equiv=True,belongs=True,said=True,in_ref=True,named=True,nearcut=None,time_at=None)
    a=result(data,{})
    json.dumps(a,allow_nan=False)
    assert a['pair']['scores']['hear']['n']==321 and a['pair']['scores']['hear']['macro']==1.
    assert a['context']['scores']['hear']['n']==151
    assert a['relation']['all']['grounded_strict']==211
    assert a['pair']['scores']['cross']['poshit']==0
    print('[VERIFY] synthetic only, exact expected score for 472 events')
def verify_result(g,counts):
    f=D/'report.json'
    if not f.exists():
        print('[PENDING] scores are not present in this copy')
        return
    a=read(f);assert a['info']['lock']==sha(D/'freeze.sha256')
    for section in ('pair','context'):
        group=[d['id'] for d in g if d['suite']==section]
        assert sum(a['family'][k]['n'] for k in group)==a[section]['n']
        for arm,s in a[section]['scores'].items():
            matrix=s['matrix']
            assert sum(map(sum,matrix))==s['n']==s['pos']+s['null']
            assert s['correct']==s['poshit']+s['emptyhit']==sum(matrix[i][i] for i in range(3))
            assert s['consistent_hit']<=s['correct']
            if arm in ('oracle','oracleCross'):continue
            macro=[]
            for k in group:
                sub=a['family'][k];c=counts['cells'][k];p=sub['performance'][arm]
                assert sub['class_counts']==c and all(0<=v<=n for v,n in zip(p,c))
                macro.append(sum(v/n for v,n in zip(p,c))/3)
            assert abs(sum(macro)/len(macro)-s['macro'])<1.01e-6
            assert sum(sum(a['family'][k]['performance'][arm]) for k in group)==s['correct']
        for p in a[section]['contrasts']:
            x,y=(a[section]['scores'][r] for r in p['arms'])
            assert x['correct']-y['correct']==p['help']-p['hurt']
            assert abs(x['macro']-y['macro']-p['macro_delta'])<2.01e-6
    z=a['relation']['all']
    assert z['n']==211 and z['grounded_strict']<=z['grounded']<=z['top']<=z['top3']<=211
    assert z['grounded']<=z['flip'] and z['blind_hit']+z['reached']==z['hint_ok']
    print('[VERIFY] scores recomputed from cell counts and all contrasts reconciled')
if __name__=='__main__':
    g,c=basic()
    if '--synthetic' in sys.argv:mock(g,c)
    verify_result(g,c)
