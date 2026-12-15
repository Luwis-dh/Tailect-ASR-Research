"""Build paired questions from the old, already opened non-call examples only.
Sampling reads no ASR results or acoustic scores.
"""
import os, json, hashlib, math, unicodedata, collections, re, sys
from pathlib import Path
from lessons import TEACH,verify
HERE=Path(__file__).resolve().parent
R=HERE.parent
M=R/'meaning'
P=HERE/'private'
SEED='concept-8.v1.tiangao'
ASR=R/'training/daily/meaning.v51.normal.before.jsonl'
SIG={
'models/hearB.pt':'9c73aee85c6b44f42085162a7f02aa62cdf788f470ff1955ba060b6146b381dc',
'models/manyA.pt':'60efd1daa849bb968ba099dd125a31abeb052082ff5f6faf5e42f8ff38310ad7',
'models/null8_640.pt':'df321842ad7ea9ea41d5c6884529c4a900b17dbe1bb4a293590009c256e6bf51',
'rival/grid8/gridA.pt':'17d103897bed8a06e086b9b241c49312bcb6b2381ddb64d631d411e146f01a86',
'rival/grid8/gridB.pt':'7524cf61df00c7accee6ef88a4ee50d9397a05fe191280a5bf2ea7c9c75a65dc',
'core/fetchcontext8.py':'f2700101e95b47d1d39796603f5fbc74ada91eb99b3c1bdf5aa2f526e38f8471',
'core/ear8.py':'bd6b7b7e366d79e834db4d5c8842b81cc6eddfdf3fb46ad4f5c7ec1cae95d699',
'core/sensors8.py':'d4e5608ffe8549e677cdc39b51c6f6cd104b1523d74a0978f8acff978a4ed92d',
'core/forest8.py':'d5303612df30f68042c58fda8086e2a146f4cd1919a1fed54ec250ece06f2730',
'core/evidence8.py':'516e4f2a4b069e5ed263e4f4054936570d12ad3fe0359697c0b451a7c0c02274',
'meaning/catalog.jsonl':'80d2e3b516ccf3161fb8d8e04d43f3d1fdc062ec23fc402806b03fb4ab8d7fb4',
'meaning/bank.jsonl':'3dc13235e7767b9ae15ff2284aa8840ad08d6abb855ab845137556c7fa9ca673',
'meaning/meaning.summary.json':'ceb5012f3941cb1a357cb870930c56a6125b4806172f0f87f6866606bc3a2be9',
'meaning/meaning.gold.jsonl':'473a57a2df2f593d6f007ffa38a27c95c50b732ee800bb1f77b9cfbb5387746d',
'meaning/meaning.inputs.jsonl':'4ee9e0da313ae9a051bf5b27f871e34429edefb248c8e39d4fcd3bb405fd47f7',
'meaning/meaning.overlap.jsonl':'b04eac3ac99e1aaa8af2dba9c7a7617ca4410fe7f68d827ef52b213a71273263',
'training/daily/meaning.v51.normal.before.jsonl':'6108b155dd8a0f55f4b6dff5d9fda7a6f1545d6880a7d3e03b916dd8594266a0',
'banks/meaning.json':'c446b9b924e0bdc8edd8816faa50080eda5c411370ae9f472eb9f4320b98fc03',
'models/factory8.json':'7bbe1dd1c8ca045c4f860a170e63330e1c073c2aabbc83caf9f54162f62319d5',
'models/soundThin.json':'eedec387619daa269fbbd716a6d8e85246d4da1161202b1e5849d6858404bf76',
'concept/sonarsnap.py':'b94544dc24fc3666b5b98d134be5ccd0b3d43e595e6e3c17e405037d01016692'
}
def norm(t):return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',t.lower()))
def textsha(t):return hashlib.sha256(t.encode()).hexdigest()
def sha(f):
    with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def fix(f,b):
    if f.exists():assert f.read_bytes()==b,f.name
    else:
        with open(f,'xb') as dst:dst.write(b)
def fixed(f,data):
    fix(f,(json.dumps(data,allow_nan=False,ensure_ascii=False,sort_keys=True,indent=1)+'\n').encode('utf8'))
def read(f):return json.loads(f.read_text(encoding='utf8'))
def lines(f):
    with f.open(encoding='utf8') as stream:return [json.loads(s) for s in stream]
def authorize(full=True):
    for f,v in SIG.items():
        if full or f.startswith('meaning/'):assert sha(R/f)==v,f
    assert {x['word'] for x in lines(M/'bank.jsonl')}==set(TEACH)
    return verify()
def old():
    authorize(False)
    summary=read(M/'meaning.summary.json')
    subjects=lines(M/'meaning.gold.jsonl')
    assert len(subjects)==len({r['pcm'] for r in subjects})==406
    assert all(z['source'] in {'magic','douyin','scene','luyin','ttrjs','yubao_sentence'} for z in subjects)
    ids={z['record']:z for z in subjects}
    assert len(ids)==406
    allow=R.parent/'runs/R02_audit/train.ids'
    assert sha(allow)==summary['sources']['runs/R02_audit/train.ids']
    keep=set(map(int,allow.read_text().split()))
    for split in ['train','validation']:
        path='../tiantai_ready_1214/'+split+'.jsonl'
        source=R.parent/path
        assert sha(source)==summary['sources'][path]
        with source.open('rb') as f:
            for j,line in enumerate(f,1):
                key=split+'-'+str(j)
                if key not in ids:continue
                assert split=='validation' or j in keep
                assert b'110_audio' not in line
                row=ids[key]
                metadata=json.loads(line)
                assert row['source'] in Path(metadata['audio']).parts
                txt=norm(metadata['text'].split('<asr_text>')[-1])
                assert textsha('r08t/'+txt)[:20]==row['overlap']['script']
                row['reference']=txt
    assert all(row.get('reference') for row in subjects)
    assert set(z['id'] for z in subjects)==set(z['id'] for z in lines(M/'meaning.inputs.jsonl'))
    return {z['id']:z for z in subjects}
def exposed(o):return any(o[k] for k in ('pcm_seen','script_seen','embedded','similar','id_seen'))
def order(f,*x):return textsha('|'.join([SEED,f]+list(x)))
def deck():
    groups=verify()
    subjects=old()
    roles={x['word']:exposed(x) for x in lines(M/'meaning.overlap.jsonl') if x['word']}
    assert len(roles)==82
    drops=collections.Counter()
    bytag={c['tag']:(k,c) for k,z in subjects.items() for c in z['checks']}
    assert len(bytag)==440
    events=[]
    samples={}
    # Hold all counts until both sides and negatives have been fixed. Neither ASR nor sound is read here.
    for g in groups:
        fid=g['id'];family=g['suite']
        cand=[];bank={word:j for j,u in enumerate(g['words']) for word in u if word in TEACH}
        if family=='pair':
            for name,(k,c) in bytag.items():
                if c['word'] in bank and c['kind']=='support':
                    cand.append((k,name,bank[c['word']],c))
        elif family=='context':
            for j,tags in enumerate(g['tags']):
                for name in tags:
                    k,c=bytag[name];assert c['kind']!='review'
                    cand.append((k,name,j,c))
        else:raise ValueError
        seen=set()
        def frame(k,j,c):
            data=subjects[k];o=data['overlap']
            return dict(id=k,grp=fid,suite=family,target=j,seen=o['speaker_seen'],group=o['speaker'] or 'unknown_'+data['source'],
                title=c['word'] if c else '',prompt_seen=roles.get(c['word']) if c else None,
                tier=c['tier'] if c else 'blank',tag=c['tag'] if c else '',form=c['form'] if c else 'blank',
                source=data['source'],script=o['script'])
        accepted=[];unused=[]
        for k,name,j,c in sorted(cand,key=lambda a:order(fid,a[0],a[1])):
            z=subjects[k];o=z['overlap'];s=o['script']
            if exposed(o):drops['contact']+=1;continue
            if family=='pair':
                other=g['words'][1-j]
                if any(w in z['reference'] or any(t['word']==w for t in z['checks']) for w in other):
                    drops['both']+=1;continue
            if s in seen:drops['duplicate']+=1;continue
            seen.add(s)
            accepted.append(frame(k,j,c))
        n=[sum(e['target']==j for e in accepted) for j in range(2)]
        m=math.ceil(sum(n)/2)
        for k,z in sorted(subjects.items(),key=lambda kv:order(fid,'blank',kv[0])):
            o=z['overlap'];s=o['script']
            if exposed(o) or s in seen or re.search(g['ignore'],z['reference']):continue
            if any(t['word'] in bank for t in z['checks']) or any(w in z['reference'] for w in bank):continue
            if not z['checks']:continue
            seen.add(s);unused.append(frame(k,2,None))
            if len(unused)==m:break
        assert len(unused)==m
        assert not set(q['id'] for q in unused)&set(q['id'] for q in accepted)
        assert len(accepted+unused)==len(seen)
        samples[fid]=n+[len(unused)]
        events.extend(accepted+unused)
    events.sort(key=lambda e:order('questions',e['id'],e['grp']))
    assert len({(e['id'],e['grp']) for e in events})==len(events)
    return events,samples,dict(drops)
def counts(ev,n,d):
    def group(x):
        pos=[q for q in x if q['target']!=2]
        return dict(n=len(x),wave=len({q['id'] for q in x}),positive=len(pos),positive_wave=len({q['id'] for q in pos}),
            words=len({q['title'] for q in pos if q['title'] in TEACH}),
            old_speaker_absent=sum(q['seen'] is False for q in pos),
            speaker_number=len({q['group'] for q in pos if q['seen'] is not None}),
            speaker_unknown=sum(q['seen'] is None for q in pos),
            simple_near=sum(q['form']=='near' for q in pos),tier=dict(collections.Counter(q['tier'] for q in x)),
            new_voice_near=sum(q['form']=='near' and q['prompt_seen'] is False and q['seen'] is False and q['tier']=='pre' for q in pos))
    return dict(cells=n,drop=d,suites={s:group([q for q in ev if q['suite']==s]) for s in ['pair','context']},
                overall=group(ev),sha=textsha(json.dumps(ev,ensure_ascii=False,sort_keys=True)))
def prepare():
    os.umask(0o077)
    ev,n,d=deck()
    P.mkdir(mode=0o700,exist_ok=True)
    assert not P.is_symlink() and P.parent==HERE
    fixed(P/'questions.json',ev)
    info=counts(ev,n,d)
    fixed(HERE/'sampling.json',info)
    print('[COUNT]',json.dumps(info,sort_keys=True),flush=True)
if __name__=='__main__':prepare()
