"""Score frozen single-file sound-only matrices on core, cut, playback, general or phone."""
from hearboot8 import *
from group8 import commit,json8
import zipfile
SEALS={'seal8.sha256':'55c25bbf584e8268876d0b409f34c012946f88a68e90399342330a7e86e3da02',
       'seal_extra8.sha256':'143f1aa24f93cbb717938aebdafa5fa17c04d31472363ab179bceee8f217e11a',
       'seal_quality8.sha256':'c92fd673bf17d19d0439650756b746d0460c87e68dfd6a9caa0f086b5537d4a9'}
POS_CI=('relation/same_id','relation/unverified','different_held_double','no_history','no_fixed_contact','different_held_no_fixed_contact')
def check(locked):
    for name,fp in SEALS.items():
        assert sha(ROOT8/name)==fp
        seal8(ROOT8/name)
    if locked:seal8(ROOT8/'seal_hear8.sha256')
def compute(m,d,base,detail=False):
    assert not (detail and m.private)
    sections={};summary=dict(threshold=d.cut,check=d.check,groups=sections)
    for k,v in m.banks.items():
        sections[k]=cell_report(m,d,base,cell(m,v),2)
    if not m.active.all():
        summary['quality']={k:cell_report(m,d,base,cell(m,v&m.active[:,None]),1) for k,v in m.banks.items()}
        if 'different_held' in m.masks:
            summary['quality']['different_held']=cell_report(m,d,base,cell(m,m.masks['different_held']&m.active[:,None]),1)
    summary['positives']={k:positive_report(m,d,base,i,j,k in POS_CI) for k,(i,j) in m.events.items()}
    summary['exposure']={}
    for k,v in m.masks.items():
        if v.any():
            depth=2 if k in ('different_held','all_banks_unseen','held_restricted') else 1
            summary['exposure'][k]=cell_report(m,d,base,cell(m,v),depth)
    summary['strata']={}
    for k,words in m.strata.items():
        if m.private:continue
        level=1 if k in ('new/no_fold_or_alias','new/restricted','new/below_median','new/median_or_above') else 0
        summary['strata'][k]=cell_report(m,d,base,cell(m,m.banks['new']&words),level)
    summary['regions']={}
    for k,r in m.regions.items():
        report={}
        names=('new','factory','bank') if m.private else ('new','bank')
        for kind in names:
            a=cell(m,m.banks[kind]&r[:,None])
            if a is None:continue
            level=int(k in ('long_qualified','long_qualified_unlinked','phone/long_train','bank_absent') and kind=='bank')
            report[kind]=cell_report(m,d,base,a,level)
        if report:summary['regions'][k]=report
    if 'all' in summary['positives']:
        p=summary['positives']['all'];s=sections['new']
        assert p['n']==s['n'] and p['raw']['top1']==s['raw']['top1'] and p['score']['top5']==s['score']['top5']
        if d.marks is not None:assert p['accept']['hit']==s['accept']['hit']
    if m.private:
        for region in [sections,*summary['regions'].values()]:
            for k,x in region.items():
                assert x is not None and x['rows']>=5 and not 0<x['positive_rows']<5
        assert all(q['rows']>=5 for q in summary['positives'].values())
    return summary,private_details(m,d) if detail else None
def synthetic(m):
    rng=np.random.default_rng(89013)
    x=rng.uniform(-.6,-.1,(m.n,m.m)).astype('f');x[m.y]=.75
    t=np.zeros_like(x)+.1
    def data(**kw):
        b=io.BytesIO()
        fields=dict(qid=np.array(m.qid),rid=np.array(m.words),raw=x,score=x,t=t)
        fields.update(kw)
        np.savez(b,**{k:v[::-1,::-1] if v.ndim==2 else v[::-1] for k,v in fields.items()})
        b.seek(0);return b
    d=matrix(data(),m,.75)
    assert np.array_equal(d.raw,x) and np.array_equal(d.score,x)
    tagged=x.copy();tagged[0,0]=np.nan
    z=x.copy();z[0,:]=.75
    for broken in (data(raw=tagged),data(score=tagged),data(qid=np.full(m.n,m.qid[0])),
                   data(rid=np.full(m.m,m.words[0])),data(qid=np.array(m.qid[:-1])),
                   data(raw=x[:-1]),data(score=x[:,:-1]),data(raw=z),data(t=t-2),data(t=t+1000),
                   data(t=tagged),data(raw=x.astype('i')),data(failed=np.ones(m.n,bool))):
        try:matrix(broken,m,.75)
        except (AssertionError,ValueError):pass
        else:raise AssertionError('invalid matrix accepted')
    oracle,records=compute(m,d,d,not m.private)
    if m.private:assert records is None
    else:
        assert len(records['terms'])==m.m and len(records['events'])==int(m.y.sum())
        assert sum(r['n'] for r in records['terms'])==int(m.y.sum())
        assert sum(r['accept']['fp'] for r in records['terms'])==0
        json.dumps(records,allow_nan=False)
    for mode,ref in m.banks.items():
        out=oracle['groups'][mode]
        assert out['pairs']==ref.sum() and out['n']==(ref&m.y).sum()
        assert out['accept']['hit']==out['n'] and out['accept']['fp']==0
        if out['n']:assert out['raw']['ap']==out['score']['ap']==out['accept']['f1']==1
        else:assert out['score']['ap'] is None and out['accept']['recall'] is None
    # Deliberate false hits in every row, and removal of every other positive.
    bad=x.copy();i,j=np.nonzero(m.y);bad[i[::2],j[::2]]=.5
    false_j=np.array([np.flatnonzero(~z)[u%int((~z).sum())] for u,z in enumerate(m.y)])
    bad[np.arange(m.n),false_j]=.85
    f=matrix(data(score=bad),m,.75)
    trap=cell_report(m,f,d,cell(m,m.banks['bank']),2)
    assert trap['accept']['fp']==m.n and trap['accept']['hit']==len(i)//2
    assert trap['changes']['hit']['decreased']==len(i)-len(i)//2 and trap['changes']['fp']['increased']==m.n
    assert trap['score']['top1']==0 and trap['accept']['fp_row_rate']==1
    if not m.private:
        extra=private_details(m,f)
        assert sum(x['accept']['fp'] for x in extra['terms'])==m.n
        assert len(extra['events'])==int(m.y.sum())+m.n
    # A legitimate all-silent row is retained as an abstention, even at a threshold below its sentinel.
    xx=x.copy();tt=t.copy();idx=0 if not len(i) else i[0]
    xx[idx]=-50;tt[idx]=0
    quiet=matrix(data(raw=xx,score=xx,t=tt),m,-70)
    assert quiet.silent[idx] and not quiet.marks[idx].any()
    assert (quiet.ranks['raw'][idx,m.y[idx]]==m.m).all()
    assert quiet.marks.sum()==(m.n-1)*m.m
    no=matrix(data(),m,None)
    r=cell_report(m,no,d,cell(m,m.banks['bank']),0)
    assert 'accept' not in r
    payload=json.dumps(oracle,allow_nan=False)
    assert all(z not in payload for z in ('"qid":','"rid":','"id":','"ref":','"audio":','"text":'))
    assert not re.search(r'"word"\s*:\s*"|[\u4e00-\u9fff]|\.wav|/root/',json.dumps(oracle,ensure_ascii=False,allow_nan=False))
    r=dict(rows=m.n,bank=m.m,new=int(m.new.sum()),events=int((m.y&m.new).sum()),factory_events=int((m.y&~m.new).sum()),
           pairs=m.n*m.m,invalid_cases=13,masked=int((~m.active).sum()),contexts=len(m.events),regions=len(oracle['regions']),
           exposure={k:dict(n=q['n'],pairs=q['pairs'],rows=q['rows']) for k,q in oracle['exposure'].items()})
    print('[SIMULATED]',m.part,r,flush=True)
    return r
def test_ap():
    # Verify the grouped AP implementation by explicit expansion of repeated rows, including ties.
    rng=np.random.default_rng(89817);checked=0
    for n in (12,103,803):
        g=9;cid=rng.integers(g,size=n)
        y=rng.random(n)<.17;y[0]=True
        score=rng.integers(-3,5,n).astype(float);score[0]=-np.inf
        W=weights8(g)[:37]
        got=apweights(y,score,cid,W)
        for a,b in zip(W,got,strict=True):
            ix=np.repeat(np.arange(n),a[cid].astype(int))
            value=ap8(y[ix],score[ix])
            if value is None:assert not np.isfinite(b)
            else:assert abs(value-b)<1.e-11
            checked+=1
    return checked
def verify():
    check(False)
    info=dict(expanded_ap_cases=test_ap(),panels={p:synthetic(metadata(p)) for p in PARTS},
              simulation_only=True,replicates=TRIALS)
    print('[DONE]',json8('hearsim8.json',info),flush=True)
def freeze():
    check(False)
    generated=json.loads((ROOT8/'hearsim8.json').read_text())
    assert set(generated['panels'])==set(PARTS) and generated['simulation_only']
    names='hearmetrics8.py hearboot8.py hearscore8.py heare2e8.py protocol_hear8.md hearsim8.json score8.py strata8.py widemetrics8.py group8.py rules8.py pool8.py quality8.private.json strata8.private.json'.split()+list(SEALS)
    files=[ROOT8/name for name in names]
    manifest=''.join(sha(path)+'  '+str(path)+'\n' for path in sorted(files)).encode()
    print('[LOCKED]',len(files),commit('seal_hear8.sha256',manifest),flush=True)
    check(True);mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w') as archive:
        for k in ('seal_hear8.sha256','hearsim8.json'):
            archive.writestr(zipfile.ZipInfo(k,date_time=(2026,12,15,0,0,0)),(ROOT8/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    print('[BUNDLE]',len(mem.getvalue()),commit('panel8-hear.zip',mem.getvalue()))
def execute():
    a=argparse.ArgumentParser()
    a.add_argument('part',choices=PARTS);a.add_argument('methods',nargs='+')
    a.add_argument('--out',type=Path,required=True);a.add_argument('--private',type=Path)
    p=a.parse_intermixed_args()
    check(True);m=metadata(p.part)
    if p.private is not None:
        assert not m.private and p.private.resolve()!=p.out.resolve() and not p.private.exists()
    assert not p.out.exists()
    out=dict(part=m.part,rows=m.n,new_terms=int(m.new.sum()),factory_terms=len(SOLO),bank=m.m,rank_chance=q8(1,m.m),
             input_sha=sha(ROOT8/(m.part+'.inputs.jsonl')),seal=sha(ROOT8/'seal_hear8.sha256'),resamples=TRIALS,models={})
    details={}
    for spec in p.methods:
        name,source=spec.split('=',1);threshold,fn=source.split(',',1)
        assert re.fullmatch('[A-Za-z0-9_.+-]+',name) and name not in out['models']
        cut=None if threshold.lower()=='none' else float(threshold)
        assert cut is None or math.isfinite(cut)
        path=Path(fn);fp=sha(path);model=matrix(path,m,cut)
        assert sha(path)==fp
        if not out['models']:out['base']=name;base=model
        result,detail=compute(m,model,base,p.private is not None)
        result['sha256']=fp;out['models'][name]=result
        if p.private is not None:details[name]=detail
        print('[SCORED]',m.part,name,flush=True)
    for path,result in ((p.out,out),(p.private,details)):
        if path is None:continue
        payload=json.dumps(result,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
        fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,'w',encoding='utf8') as f:f.write(payload)
        print('[DONE]',sha(path),flush=True)
if __name__=='__main__':
    try:
        if sys.argv[1:]==['--verify']:verify()
        elif sys.argv[1:]==['--lock']:freeze()
        else:execute()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[a.lineno for a in traceback.extract_tb(ex.__traceback__)],flush=True)
        raise SystemExit(1)
