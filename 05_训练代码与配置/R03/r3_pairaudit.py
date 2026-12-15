"""Exploratory event-level screening cost for the optional side-by-side reviewer.
Uses the already completed dev2 traces only. Does not write or train a model.
"""
from pathlib import Path as P
from collections import Counter
import os,sys,hashlib,socket,time,importlib.util,json
import R02_metrics as m
ROOT=P('/root/autodl-tmp/tt_asr_R01')
APP=ROOT.parent/'Tiantai_ASR_R03'
TRACE=P('runs/R03_reg_dev2')
D=P('runs/R03_PW01')
def sha(f):
    with P(f).open('rb')as g:return hashlib.file_digest(g,'sha256').hexdigest()
def read(f):return json.loads(f.read_bytes())
KEYS=['drop6','sentence_miss','clause_miss','neg_miss','correction_miss','approx_miss','number_miss','fact_miss']
EXTRA=['neg_extra','correction_extra','approx_extra','number_extra','fact_extra']
def classify(p,q,flag):
    target=any(p[k]for k in KEYS)
    any_gain=any(p[k]>q[k]for k in KEYS)
    some_cost=any(p[k]<q[k]for k in KEYS)
    no_notice=not p['uncertain'] and not p['blank'] and not p['failed']
    extra=any(p[k] for k in EXTRA)
    r=dict(n=True,marked=not no_notice,diff=flag,extra=extra,loss=target,missing_warning=target and no_notice,
           some_gain=any_gain,some_cost=some_cost,gain_and_cost=any_gain and some_cost,exact=not p['errors'],rare_bad=p['failed']or p['blank'])
    for k in KEYS:r[k]=bool(p[k])
    for k,v in list(r.items()):
        r['flag_'+k]=v and flag
        r['new_'+k]=v and flag and no_notice
    r['no_loss_signal']=not target and flag
    r['no_critical_signal']=not(target or extra or p['failed'] or p['blank'] or p['echo']) and flag
    return Counter({k:int(bool(v)) for k,v in r.items()})
def evaluate(flagger):
    assert sha(TRACE/'report.json')=='5674040e9f2045600f2531043cb6a8a1f8a265a4903098d781a007dcb228b1c8'
    d=read(TRACE/'report.json')
    assert sha(TRACE/'receipts.json')==d['outputs']
    rec=read(TRACE/'receipts.json')
    results={}
    for mode in ['batch','single']:
        rows=[]
        for k in ['vcontrol','F1']:
            s=k+'_'+mode;p=TRACE/(s+'.jsonl')
            assert sha(p)==rec[s]['sha256']
            rows.append([json.loads(line)for line in p.open()])
        assert len(rows[0])==len(rows[1])==(1428 if mode=='batch' else 93)
        seen=set();table={};nflag=0
        for u,v in zip(*rows,strict=True):
            assert u['id']==v['id'] and u['ref']==v['ref'] and u['a']==v['a'] and u['id']not in seen
            seen.add(u['id'])
            r=flagger(u['hyp'],v['hyp'])
            assert isinstance(r,list) and all(type(x)==str and x for x in r)
            a,b=m.score(u),m.score(v)
            nflag+=int(bool(r))
            for group in ('all','no_reading' if u['group']not in ['magic','luyin']else 'reading'):
                tab=table.setdefault(group,dict(guard51=Counter(),f1=Counter()))
                tab['guard51'].update(classify(a,b,bool(r)))
                tab['f1'].update(classify(b,a,bool(r)))
        assert table['all']['guard51']['diff']==table['all']['f1']['diff']==nflag
        results[mode]=table
        print('[PW01]',mode,len(seen),nflag)
    return results
if __name__=='__main__':
    assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c' and P.cwd()==ROOT
    os.umask(0o077)
    assert not (D/'summary.json').exists()
    p=APP/'review_pair.py';h=sha(p)
    assert h==sha(P('review_pair.py')) and p.resolve()==p
    sys.path.insert(0,str(APP))
    import review_pair as rv
    assert P(rv.__file__).resolve()==p
    result=evaluate(rv.flags)
    doc=dict(results=result,script=sha(__file__),helper=h,metric=sha(m.__file__),source=sha(TRACE/'report.json'),keys=KEYS,extra=EXTRA)
    D.mkdir(mode=0o700,exist_ok=True)
    with (D/'summary.json').open('x') as f:json.dump(doc,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
