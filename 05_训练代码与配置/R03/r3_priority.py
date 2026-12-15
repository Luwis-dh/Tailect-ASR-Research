"""D01. Developer audit. Gated non-call panel only, no transfer of calls, paths or identifiers."""
if not __debug__:raise RuntimeError('checks required')
import os,sys,json,re,math,hashlib
from pathlib import Path as P
from collections import Counter
import r3_register6 as reg
import r3_warning_probe as wp
from r3_listening import safe,SOURCES,hashname
ac=reg.ac;sp=reg.sp;m=sp.m
def near(r):
    a,b=m.norm(r['ref']),m.norm(r['hyp'])
    op,_,bd=m.align(a,b)
    ev=wp.loc.deviations(r['ref'],r['hyp'],r['status'])
    ev['drop6']=[bd[q.start()]for q in re.finditer("D{6,}",op)]
    sites=[i for f in wp.MISSES for i in ev[f]]
    old=wp.marks(r['hyp'])
    return dict(miss=int(bool(sites)),no_local=int(bool(sites) and not (b and any(wp.near(i,sites) for i in old))),
                no_mark=int(bool(sites) and not old))
def prepare(phase):
    plan={'E3':1280,'EC0':512,'EC1':512,'F1':4000,'E4':4000}
    if phase>=2:plan['E5']=4000
    if phase>=3:plan['F2']=1280
    paths={'v51':P('runs/R02_mid/v51.jsonl'),'base':P('runs/R02_mid/base.jsonl'),'r02':P('runs/R02_lastdev/release.jsonl'),
           'vcontrol':P('runs/R03_same_dev1_vcontrol_best/pred.jsonl')}
    proof=ac.read('runs/R03_Controls/summary.json')['hashes']
    for tag in paths:assert ac.digest(paths[tag])==proof[tag if tag!='vcontrol' else 'new']
    for tag,step in plan.items():
        folder=P('runs')/('R03_'+tag+'_dev_'+str(step))
        f=folder/'new.jsonl' if not tag.startswith('F') else P('runs')/('R03_c_dev1_R03_'+tag+'_'+str(step))/'pred.jsonl'
        assert ac.digest(f)==ac.read(folder/'summary.json')['hashes']['new']
        paths[tag]=f
    ref={r['id']:r for r in sp.subset('dev1')}
    data={}
    for tag,f in paths.items():
        raw=list(map(json.loads,f.open()))
        table={x['id']:x for x in raw}
        assert len(raw)==len(ref)==487 and set(ref)==set(table)
        assert all(all(x[k]==ref[i][k]for k in ('ref','a','sec','group','in_source_train'))for i,x in table.items())
        data[tag]=table
    return data,ref,{k:ac.digest(f)for k,f in paths.items()}
def main(phase,act):
    os.umask(0o077)
    assert phase in (1,2,3) and act in ('audit','panel')
    out=P('runs/R03_D01_'+str(phase));out.mkdir(mode=0o700,exist_ok=True)
    data,ref,paths=prepare(phase)
    ids=sorted(ref,key=m.alias)
    scores={t:{i:{**m.score(q[i]),**near(q[i])}for i in ids}for t,q in data.items()}
    filters={'all':ids,'short':[i for i in ids if ref[i]['sec']<3],
             'long':[i for i in ids if ref[i]['sec']>=8],
             'lex':[i for i in ids if ref[i]['group']=='yubao_sentence' and 1<=len(m.norm(ref[i]['ref']))<=4],
             'outside_read':[i for i in ids if ref[i]['group'] not in ('magic','luyin')],
             'unknown_text':[i for i in ids if not ref[i]['in_source_train']],
             'calls':[i for i in ids if '110_audio' in ref[i]['group']],
             'noncalls':[i for i in ids if '110_audio' not in ref[i]['group']]}
    tables={}
    for k,v in filters.items():
        tables[k]={}
        for t,z in scores.items():
            terms={key:sum(z[i][key]for i in v)for key in z[ids[0]]}
            terms['exact']=sum(not z[i]['errors']and not z[i]['failed']for i in v)
            terms['pair']={}
            for other in ('E3','EC0','E4','F1','v51','vcontrol'):
                b=scores[other]
                terms['pair'][other]={f:[sum(z[i][f]<b[i][f]for i in v),sum(z[i][f]>b[i][f]for i in v)]for f in ('errors','delete','miss','no_local','number_miss','neg_miss')}
            tables[k][t]=terms
    priority=[];visited=set();boundary={}
    for kind in ['correction_n','correction_extra','drop6','sentence_miss','neg_miss','number_miss','neg_extra','fact_extra']:
        picked=[]
        for i in ids:
            if i in visited or not any(z[i][kind]for z in scores.values()):continue
            if kind not in ('correction_n','correction_extra','drop6','sentence_miss'):
                if not any(z[i][kind]for t,z in scores.items()if t in ('E3','EC0','F1','F2','E5','vcontrol')):continue
                if all(z[i][kind]for t,z in scores.items()if t in ('E3','EC0','F1','F2','E5','vcontrol')):continue
            visited.add(i)
            picked.append((kind,i))
        priority+=picked
    md=ac.read(ac.A/'validation_private.json')
    cards=[];cases=[];private={};display={}
    for kind,i in priority:
        x=ref[i];idx=int(i.split('-')[1])
        t=dict(kind=kind,alias=m.alias(i),source=x['group'],seconds=x['sec'],
            flags={k:[f for f in ['correction_n','correction_miss','correction_extra','drop6','neg_miss','neg_extra','number_miss','number_extra','miss','no_local','uncertain']if z[i][f]]for k,z in scores.items()})
        if x['group']in SOURCES and '110_audio' not in x['a'] and x['sec']<=21 and safe(x['ref']) and all(safe(q[i]['hyp']) for q in data.values()) and len(cards)<24:
            label='C%02d'%(len(cards)+1);t.update(panel=label)
            cards.append(dict(alias=label,seconds=round(x['sec'],5),pcm=md[idx-1][3],filename_sha=hashname(x['a'])))
            display[label]={k:q[i]['hyp'] for k,q in data.items()}
            private[label]=i
        cases.append(t)
    proof=dict(source=ac.digest(__file__),pool=sp.guard.PARTITION,files=paths)
    sp.bind(out/'draw.json',dict(scope='priority'+str(phase),cards=cards,proof=proof))
    sp.bind(out/'summary.json',dict(binding=proof,groups=tables,cases=cases,card_count=len(cards)))
    sp.bind(out/'private.json',private)
    if act=='panel':
        sp.bind(out/'display.json',display)
    print('[D01]',phase,act,len(cards),len(cases))
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
