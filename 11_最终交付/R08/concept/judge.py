"""Fixed statistics, no model selection. A top-1 match and a correct answer are different predicates."""
import collections, itertools, json, math, os, sys
import numpy as np
from panel import (ASR,HERE,P,sha,fixed,read,lines,old,authorize,TEACH)
from probe import (ARMS,ORDER,decode,panel,facts,build_inputs,frozen,SOUND,data_sha)
def pick(z):
    a=np.asarray(z,np.float64)
    if abs(np.sort(a)[-1]-np.sort(a)[-2])<1e-7:return 2
    return int(np.argmax(a))
def decision(logits):
    x=decode(logits).astype('float64')
    assert x.shape==(6,3) and np.isfinite(x).all()
    w=x.mean(0)
    full=[pick(row) for row in x]
    form=[pick(r.mean(0)) for r in np.split(x,2)]
    return dict(ans=pick(w),stable=len(set(full))==1,
                wording=form[0]==form[1],pair=pick(w[:2]),first=form[0],second=form[1])
def literal(s,g):
    a,b=g['words']
    match=[any(w!='+' and w in s for w in t) for t in (a,b)]
    return 2 if sum(match)!=1 else 0 if match[0] else 1
def analyze():
    g,ev=panel()
    asr,refs,audio=facts()
    jobs,links=build_inputs(g,ev,asr,refs,audio)
    info=read(P/'runtime.json')
    assert info['jobs']==data_sha(jobs) and info['links']==data_sha(links)
    assert info['result']==sha(P/'logits.npy') and info['sound']==sha(SOUND)
    raw=np.load(P/'logits.npy',allow_pickle=False)
    assert raw.shape==(len(jobs),6,3)
    answer=list(map(decision,raw))
    records=[]
    for e,ref in zip(ev,links,strict=True):
        j=e['id'];d=g[e['grp']];y=e['target']
        ranked,best,tm=audio[j]
        choices={a:answer[n] for a,n in ref.items()}
        for a,s in [('literal',asr[j]),('refLiteral',refs[j]['reference'])]:
            val=literal(s,d)
            choices[a]=dict(ans=val,stable=True,pair=val,first=val,second=val,wording=True)
        target=e['title']
        rr=1+ranked.index(target) if target in ranked else 83
        same=bool(target and ranked and TEACH.get(target)==TEACH[ranked[0]])
        exact=rr==1
        belongs=bool(y!=2 and ranked and ranked[0] in d['words'][y])
        row=dict(e,rank=rr,top1=exact,top3=rr<=3,equiv=same,belongs=belongs,
                  said=bool(target and target in asr[j]),in_ref=bool(target and target in refs[j]['reference']),
                  named=any(w in asr[j] for w in d['words'][0]),ans=choices,nearcut=None,time_at=None)
        q=next((x for x in refs[j]['checks'] if x['tag']==e['tag']),None)
        if q and q.get('span') and target in tm:
            a,b=q['span'];at=tm[target]
            row['time_at']=bool(a<=at<=b)
            row['nearcut']=bool(a-.20<=at<=b+.20)
        records.append(row)
    return records,info
def mean(a):
    vals=list(a)
    return round(float(np.mean(vals)),6) if vals else None
def y_ok(e,a):return e['target']==e['ans'][a]['ans']
def cell(e,k):return (e['grp'],e['target'])
def balanced(z,a):
    cells=collections.defaultdict(list)
    for e in z:cells[cell(e,a)].append(int(y_ok(e,a)))
    families=collections.defaultdict(list)
    for (g,y),v in cells.items():families[g].append(sum(v)/len(v))
    return {k:sum(x)/len(x) for k,x in families.items()}
def compare(z,a,b):
    # Group bootstrap of per-family, per-response-class macro differences.
    # Descriptive only. Reused audio and few hand-written prompts limit independent interpretation.
    x,y=balanced(z,a),balanced(z,b)
    keys=sorted(x)
    d=np.array([x[g]-y[g] for g in keys])
    bs=np.random.default_rng(81734).choice(d,(10000,len(keys)),replace=True).mean(1)
    return dict(arms=[a,b],help=sum(y_ok(e,a) and not y_ok(e,b) for e in z),
        hurt=sum(y_ok(e,b) and not y_ok(e,a) for e in z),n=len(z),
        macro_delta=mean(d),f_help=int((d>1e-8).sum()),f_hurt=int((d< -1e-8).sum()),
        ci=[round(float(q),6) for q in np.quantile(bs,[.025,.975])])
def score(z,a):
    v=[r for r in z if a in r['ans']]
    p=[r for r in v if r['target']!=2];b=[r for r in v if r['target']==2]
    def count(s,v):return sum(bool(s(e)) for e in v)
    def new(k):return count(lambda e:e['ans'][a][k]==e['target'],v)
    cells=collections.Counter((r['target'],r['ans'][a]['ans']) for r in v)
    return dict(n=len(v),pos=len(p),null=len(b),correct=count(lambda e:y_ok(e,a),v),
                poshit=count(lambda e:y_ok(e,a),p),emptyhit=count(lambda e:y_ok(e,a),b),
                unanswered=count(lambda e:e['ans'][a]['ans']==2,p),forced=count(lambda e:e['ans'][a]['pair']==e['target'],p),
                consistent=count(lambda e:e['ans'][a]['stable'],v),consistent_hit=count(lambda e:e['ans'][a]['stable'] and y_ok(e,a),v),
                consistent_poshit=count(lambda e:e['ans'][a]['stable'] and y_ok(e,a),p),
                first=new('first'),second=new('second'),same=count(lambda e:e['ans'][a]['wording'],v),
                macro=mean(balanced(v,a).values()),positive_macro=mean(balanced(p,a).values()),
                matrix=[[cells[i,j] for j in range(3)] for i in range(3)])
def flip(e,a='hear',b='cross',strict=False):
    assert e['target']!=2
    return int(y_ok(e,a) and e['ans'][b]['ans']==1-e['target'] and
               (not strict or (e['ans'][a]['stable'] and e['ans'][b]['stable'])))
def relation(p):
    if not p:return dict(n=0)
    known=[e for e in p if e['nearcut'] is not None]
    return dict(n=len(p),words=len({e['title'] for e in p}),speakers=len({e['group'] for e in p if e['seen'] is not None}),
        families=len({e['grp'] for e in p}),top=sum(e['top1'] for e in p),top3=sum(e['top3'] for e in p),
        same_meaning=sum(e['equiv'] for e in p),hint_ok=sum(y_ok(e,'hear') for e in p),
        reached=sum(y_ok(e,'hear') and e['top1'] for e in p),
        blind_hit=sum(y_ok(e,'hear') and not e['top1'] for e in p),
        plain=sum(y_ok(e,'plain') for e in p),joint=sum(y_ok(e,'joint') for e in p),
        flip=sum(flip(e) for e in p),strict_flip=sum(flip(e,strict=True) for e in p),
        grounded=sum(flip(e) and e['top1'] for e in p),
        grounded_strict=sum(flip(e,strict=True) and e['top1'] for e in p),
        noname_gain=sum(flip(e) and e['top1'] and not y_ok(e,'plain') for e in p),
        localized_n=len(known),localized_grounded=sum(flip(e) and e['top1'] and e['time_at'] for e in known),
        localized_near_grounded=sum(flip(e) and e['top1'] and e['nearcut'] for e in known),
        reference=sum(y_ok(e,'reference') for e in p),
        teacher=sum(y_ok(e,'oracle') for e in p),
        teacher_flip=sum(flip(e,'oracle','oracleCross') for e in p),
        teacher_strict=sum(flip(e,'oracle','oracleCross',True) for e in p))
def table(z):
    p=[e for e in z if e['target']!=2]
    return dict(n=len(z),pos=len(p),voices=len(set(e['id'] for e in z)),
        scores={a:score(z,a) for a in ARMS+['literal','refLiteral'] if a in p[0]['ans']},
        contrasts=[compare(z,a,b) for a,b in [('hear','shuffle'),('hear','cross'),('hear','empty'),('hear','readKey'),
                    ('three','hear'),('mixed','veil'),('mixed','mixedCross'),('joint','plain'),
                    ('joint','jointCross'),('plain','veil'),('plain','literal'),('reference','plain')]],
        contrasts_pos=[compare(p,a,b) for a,b in [('hear','shuffle'),('hear','cross'),('hear','empty'),('mixed','veil'),
                    ('mixed','mixedCross'),('joint','plain'),('joint','jointCross')]])
def result(records,info):
    pair=[e for e in records if e['suite']=='pair']
    context=[e for e in records if e['suite']=='context']
    p=[e for e in pair if e['target']!=2]
    cond={'all':lambda e:True,'pre':lambda e:e['tier']=='pre','near':lambda e:e['form']=='near',
          'unseen':lambda e:e['seen'] is False,'prompt_held':lambda e:e['prompt_seen'] is False,
          'cautious':lambda e:e['tier']=='pre' and e['form']=='near' and e['seen'] is False and e['prompt_seen'] is False,
          'preUnseen':lambda e:e['tier']=='pre' and e['seen'] is False and e['prompt_seen'] is False,
          'out_of_draft':lambda e:not e['said'],'in_draft':lambda e:e['said'],
          'nonmagic':lambda e:e['source']!='magic','near_time':lambda e:e['form']=='near' and e['time_at'] is not None,
          'top':lambda e:e['top1'],'not_top':lambda e:not e['top1']}
    rel={k:relation([e for e in p if op(e)]) for k,op in cond.items()}
    g={d['id']:d for d in __import__('lessons').verify()}
    family={}
    for k,q in g.items():
        subset=[e for e in records if e['grp']==k]
        vals=[e for e in subset if e['target']!=2]
        out=dict(n=len(subset),pos=len(vals),class_counts=[sum(e['target']==j for e in subset) for j in range(3)],
                 performance={a:[sum(y_ok(e,a) and e['target']==j for e in subset) for j in range(3)] for a in ARMS[:13]+['literal','refLiteral']})
        if q['suite']=='pair':out['link']=relation(vals)
        family[k]=out
    cpos=[e for e in context if e['target']!=2]
    shared=[e for e in cpos if g[e['grp']]['words'][1]==['+']]
    words=[e for e in shared if e['named']]
    more={}
    for a,sub in [('all',cpos),('favor', [e for e in cpos if e['target']==0]),('contrary',[e for e in cpos if e['target']==1]),
                      ('shared',shared),('namedshared',words),('hitTop',[e for e in cpos if e['top1']])]:
        if sub:more[a]=dict(n=len(sub),families=len({e['grp'] for e in sub}),voices=len({e['id'] for e in sub}),
                      performance={k:score(sub,k) for k in ARMS[:13]+['literal','refLiteral']})
    # Deliberately fixed, previously documented listening codes, no strings or acoustic content exported.
    selected=set('E43 E44 N08 F04 N04 H13 W01 W02 W03 W04 W05 C14 C22 C21 C26 C09 M045.q01 M068.q01 H11 U273 H20 F08 F10 X07 Y01 X01 H07 M074.q04 E08 E07'.split())
    examples=[]
    for e in context:
        if e['tag'] in selected:
            examples.append(dict(tag=e['tag'],group=e['grp'],label=e['target'],
                                 top=e['top1'],name=e['named'],answers={a:e['ans'][a]['ans'] for a in ['hear','veil','plain','joint','reference','literal']}))
    examples.sort(key=lambda e:(e['group'],e['tag']))
    return dict(info=info,pair=table(pair),context=table(context),relation=rel,shared=more,family=family,old=examples)
def fake():
    for i in range(3):
        t=np.array([[1. if i==j else 0. for j in p] for p in ORDER],np.float32)
        u=decision(t)
        assert u['ans']==i and u['stable'] and u['wording'] and u['first']==u['second']==i
    x=decision(np.tile([3.,1.,0.],(6,1)))
    assert x['ans']==2 and not x['stable']
    r0=dict(target=0,grp='f',ans=dict(hear=decision(np.array([[3. if j==0 else 1. for j in z] for z in ORDER])),
                      cross=decision(np.array([[3. if j==1 else 1. for j in z] for z in ORDER]))))
    assert flip(r0,strict=True)
    assert score([r0],'hear')['correct']==1
    assert compare([r0],'hear','cross')['macro_delta']==1.
    rows=[dict(r0,target=0,grp='b') for _ in range(10)]+[dict(r0,target=1,grp='b')]+[dict(r0,target=2,grp='b')]
    assert score(rows,'hear')['macro']==.333333
    assert literal('苹果手机',dict(words=[['苹果'],['+']]))==0
    print('[TEST] 3 classes, all orders, constant response, counterfactual, imbalance, literal collision')
if __name__=='__main__':
    os.umask(0o077);fake()
    if sys.argv[1]=='check':sys.exit(0)
    assert sys.argv[1]=='score'
    lock=sys.argv[2];frozen(lock)
    z,info=analyze();assert info['lock']==lock
    out=result(z,info)
    fixed(HERE/'report.json',out)
    print('[DONE]',sha(HERE/'report.json'),out['relation']['all'])
