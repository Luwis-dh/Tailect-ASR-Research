"""Old recordings only. Keep all meaning + cold/coldold. Add all historical literal and alias exposures.
No current test panels, model predictions, test split, telephone text or telephone recordings."""
from history8 import *
from rules_gloss import *
from rapidfuzz.distance import Levenshtein as Lev
from rapidfuzz import process
import numpy as np
import soundfile as sf
from itertools import chain
assert sha(P/'history8.py')=='47e10f81a47a3347b0955d34a32d65f8fb5c887b6994bee108e0f85151153238'
assert sha(P/'rules_gloss.py')=='f71ac93448add5fd7372052c7cca3df179ff50553991b2c3aacd16673f61bc16'
pins.update({
    C/'fresh.gold.jsonl':'77f79a630412b306fa47088b796254bc9ab866db83048cf271a07fe239bec4fc',
    C/'fresh.inputs.jsonl':'9155ceb4088f3ba7430057942c2be7d1ddac83a3cc7eb42eb7028a2932d07e71',
    C/'foil.gold.jsonl':'6c8b00d439eb8bab8c3a2444f33ce283594552ff15099415a3d6addf1ebb9496',
    C/'foil.inputs.jsonl':'2c7de9bc1753a2002510d6c9e519f97596f272bcd789ac068f33926b7c20ef17'})
def emit(name,b):
    path=P/name
    if path.exists():assert path.read_bytes()==b
    else:
        with path.open('xb') as f:f.write(b)
    return sha(path)
def dump(name,obj):
    return emit(name,(json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=1)+'\n').encode())
def lines(name,obj):
    return emit(name,''.join(json.dumps(r,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n' for r in obj).encode())
def wave(path):
    s=source(path)
    a,sr=sf.read(path,dtype='float32',always_2d=True)
    assert sr==16000 and a.shape[1]==1 and np.all(np.isfinite(a))
    d=len(a)/sr;assert .1<=d<=60
    return hashlib.sha256(str((sr,a.shape)).encode()+a.tobytes()).hexdigest(),d
def audit_bank(q,b):
    train=set(map(int,open('R08/sets/cleantrain.ids')))
    allow=set(map(int,open(A/'train.ids')))
    assert train<=allow and len(train)==55801
    qids=set(q); qids.update(y['record'] for y in b.values())
    target={**q,**{z['record']:z for z in b.values()}}
    assert len(qids)==len(target)==len(q)+len(b)
    assert all(int(k[6:]) in allow for k in qids if k.startswith('train-'))
    paths={};transcripts=[];verified=set();nonphone=set()
    for split in ('train','validation'):
        for i,line in enumerate((D/(split+'.jsonl')).open('rb'),1):
            key=split+'-'+str(i)
            learn=split=='train' and i in train
            if not learn and key not in qids:continue
            if b'110_audio' in line:
                assert key not in qids
                continue
            path=json.loads(re.search(rb'"audio"\s*:\s*("(?:[^"\\]|\\.)*")',line)[1])
            src=source(path)
            t=norm(json.loads(line)['text'].split('<asr_text>')[-1])
            if src=='magic':paths[key]=path
            if key in target:
                z=target[key]
                assert t==z['ref'] and z['audio']==path and src==z['source']
                verified.add(key)
            if learn:
                transcripts.append(t);nonphone.add(key)
    assert verified==qids and len(nonphone)==53901
    # Restrict the PCM index to allowed, verified non-call training records.
    keys=set()
    for f in ('R06/learn.jsonl','R08/panel/augment.jsonl'):
        with open(f,'rb') as r:
            for line in r:
                ident=int(re.search(rb'"id"\s*:\s*(\d+)',line)[1])
                if 'train-'+str(ident) in nonphone:
                    keys.add(re.search(rb'"sha"\s*:\s*"([a-f0-9]{64})"',line)[1].decode())
    assert len(keys)>=53000
    links={}
    def root(k):
        links.setdefault(k,k)
        if links[k]!=k:links[k]=root(links[k])
        return links[k]
    who={}
    for key,path in paths.items():
        a=re.fullmatch(r'MagicData_CLAM_(S[0-9]+)(?:-(.+))?',Path(path).parent.name)
        if not a:continue
        x=root(a[1]);who[key]=x
        if a[2]:
            y=root('alias/'+a[2]);links[max(x,y)]=min(x,y)
    voice={root(w) for k,w in who.items() if k in nonphone}
    occupied=sorted(set(transcripts))
    for key,z in target.items():
        voice_id=root(who[key]) if key in who else None
        z['group']=h('gloss8|voice|'+voice_id)[:16] if voice_id else None
        z['training_voice']='unknown' if not voice_id else 'shared' if voice_id in voice else 'unmatched'
        z['training_pcm']=z['pcm'] in keys
        z['training_ref']=z['ref'] in occupied
        if key not in q:continue
        t=z['ref']
        z['training_near']=bool(process.extractOne(t,occupied,scorer=Lev.normalized_similarity,score_cutoff=.8))
        if not z['training_near'] and len(t)>=6:
            z['training_near']=any(min(len(t),len(r))>=6 and (t in r or r in t) for r in occupied)
    summary={w:dict(original=sum(w in t for t in transcripts),label=sum(v in t for t in transcripts),
                    label_chars=[sum(c in t for t in transcripts) for c in v],
                    teacher_wave=b[w]['training_pcm'],teacher_script=b[w]['training_ref']) for w,v in TEACH.items()}
    return summary
def derive():
    m,bank,cold=old()
    b={w:z for w,z in bank.items() if w in TEACH};assert len(b)==12
    for w,z in b.items():
        assert not any(v in z['audio'] for v in TEACH)
        pcm,d=wave(z['audio']);assert z.get('pcm',pcm)==pcm and .2<=d<=10
        z.update(pcm=pcm,sec=d)
    q={}
    for k,z in m.items():
        q[k]=dict(z,cohort='meaning',tags=[r['tag'] for r in z['checks']])
    overlap=set(cold)&set(m)
    for idx,z in cold.items():
        if idx in q:
            assert z['pcm']==q[idx]['pcm'] and z['ref']==q[idx]['ref']
            q[idx]['tags'].append(z['tag']);continue
        q[idx]=dict(z,cohort='coldold' if z['tag'].startswith('coldold') else 'cold',tags=[z['tag']],checks=[])
    assert len(q)==660 and len(overlap)==30
    for part in ('fresh','foil'):
        for r,a in zip(rows(C/(part+'.gold.jsonl')),rows(C/(part+'.inputs.jsonl')),strict=True):
            assert source(a['audio'])==r['source'] and r['id']==a['id']
            idx=getid(r['origin']);t=r['ref']
            if not any(w in t or v in t for w,v in TEACH.items()):continue
            if idx in q:
                assert r['pcm']==q[idx]['pcm'] and q[idx]['ref']==t
                continue
            q[idx]=dict(r,cohort=part,record=idx,audio=a['audio'],tags=[],checks=[])
    assert len(set(z['pcm'] for z in q.values()))==len(q)
    assert len(set(z['pcm'] for z in b.values()))==len(b)
    assert not {z['pcm'] for z in b.values()}&{z['pcm'] for z in q.values()}
    assert len(set(z['audio'] for z in q.values()))==len(q)
    for z in q.values():
        pcm,d=wave(z['audio'])
        assert pcm==z['pcm'] and abs(d-z['sec'])<.005
        z['sec']=d
    return q,b
def evidence(z):
    t=z['ref'];cohort=z['cohort']
    positives=[];negatives=[];unknown=[];screens=[]
    for r in z['checks']:
        k=r['tag'];w=r['word']
        if k in PRE:
            kind=PRE[k]
            assert w in TEACH and r['tier']=='pre' and r['kind']=='support' and r['form']=='near'
            if kind=='unknown':
                unknown.append(k)
            else:
                a,b,src,opts=anchor(w,kind,t)
                assert src in opts and all(opt in src or opt not in t for opt in opts)
                assert not r['span'] or 0<=r['span'][0]<r['span'][1]<=z['sec']+.001
                positives.append(dict(tag=k,w=w,kind=kind,a=a,b=b,forms=opts,window=r['span']))
        if k in NEGATIVES:
            v,need,avoid,typ=NEGATIVES[k]
            # M008 also contains a separate legitimate occurrence of 'mother'. Do not forbid the word globally.
            if k=='M008.q03':
                assert '妈妈' in t and '老娘' in t
                unknown.append(k);continue
            assert re.search(need,t) and not re.search(avoid,t)
            negatives.append(dict(tag=k,w=v,need=need,avoid=avoid,kind=typ))
        if k in CHANGE:unknown.append(k)
    for w in TEACH:
        if w not in t or t.count(w)!=1 or TEACH[w] in t:continue
        if avoid_compound(w,t):continue
        if cohort in ('fresh','foil') or w in ('拉肚子','肚子疼') and any(k.startswith('coldold') for k in z['tags']):
            kind='symptom' if w in ('拉肚子','肚子疼') else 'surface'
            a,b,src,opts=anchor(w,kind,t)
            screens.append(dict(tag=kind,w=w,kind=kind,a=a,b=b,forms=opts,window=None))
    assert all(w not in t or all(r['w']!=w for r in screens) for w in {r['w'] for r in positives})
    return positives,negatives,screens,unknown
def arrange():
    os.umask(0o077)
    q,b=derive()
    studies=audit_bank(q,b)
    raw=[];hidden=[];ref=[];wrong=[]
    allpre=set();other=set()
    for w in sorted(TEACH,key=lambda w:h('gloss8|alias|'+TEACH[w])):
        name=TEACH[w]
        i='r'+h('teach8|meaning|'+name)[:20]
        ref.append(dict(id=i,word=name,audio=b[w]['audio']))
        wrong.append(dict(id=i,word=name,audio=b[PAIR[w]]['audio']))
    assert len({r['word'] for r in ref})==12
    assert {r['audio'] for r in ref}=={r['audio'] for r in wrong}
    assert all(r['audio']!=s['audio'] and r['word']==s['word'] for r,s in zip(ref,wrong,strict=True))
    for key,z in q.items():
        i='g'+h('query8|meaning|'+z['pcm'])[:20]
        t=z['ref'];pos,neg,sc,skip=evidence(z)
        allpre.update(set(z['tags'])&set(PRE))
        other.update(set(z['tags'])&set(NEGATIVES))
        raw.append(dict(id=i,audio=z['audio']))
        fields=('pcm','sec','source','cohort','group','training_voice','training_pcm','training_ref','training_near')
        hidden.append(dict(id=i,ref=t,script=h('gloss8|script|'+t)[:20],positives=pos,negatives=neg,
                            screen=sc,unknown=skip,allowed=sorted(w for w in TEACH if permitted(w,t)),
                            **{f:z[f] for f in fields}))
    assert allpre==set(PRE) and other==set(NEGATIVES)
    assert len({r['id'] for r in raw})==len(raw)
    for a in (raw,hidden):a.sort(key=lambda v:v['id'])
    assert all(a['id']==z['id'] and set(a)=={'id','audio'} for a,z in zip(raw,hidden,strict=True))
    assert not set(''.join(w['word'] for w in ref))&set(''.join(TEACH))
    def group(field,kind):
        z=[(g,v) for g in hidden for v in g[field] if kind=='all' or v['kind']==kind]
        return dict(n=len(z),terms=len({v['w'] for g,v in z}),scripts=len({g['script'] for g,v in z}),
                  nonmagic=sum(g['source']!='magic' for g,v in z),voice=Counter(g['training_voice'] for g,v in z),
                  supervised_demo=sum(studies[v['w']]['teacher_wave'] for g,v in z),
                  supervised_query=sum(g['training_pcm'] for g,v in z),supervised_script=sum(g['training_near'] for g,v in z),
                  windows=sum(bool(v.get('window')) for g,v in z))
    metrics={f:{k:group(f,k) for k in sorted({'all'}|{z['kind'] for g in hidden for z in g[f]})}
             for f in ('positives','negatives','screen')}
    assert metrics['positives']['all']['n']==25 and metrics['negatives']['all']['n']==27
    summary=dict(n=len(raw),terms=len(ref),query_seconds=round(sum(z['sec'] for z in hidden),5),
                 metrics=metrics,source=Counter(g['source'] for g in hidden),cohort=Counter(g['cohort'] for g in hidden),
                 voice=Counter(g['training_voice'] for g in hidden),training_pcm=sum(g['training_pcm'] for g in hidden),
                 training_near=sum(g['training_near'] for g in hidden),scripts=len({g['script'] for g in hidden}),
                 no_support=sum(not g['allowed'] for g in hidden),unknown=sum(len(g['unknown']) for g in hidden),exposure=studies,
                 old_candidates=27,shared_characters=0,registered_chars=len(set(''.join(TEACH.values()))),
                 input_sha=lines('gloss.inputs.jsonl',raw),ref_sha=lines('gloss.refs.jsonl',ref),
                 rival_sha=lines('gloss.rival.refs.jsonl',wrong),answers_sha=lines('gloss.gold.private.jsonl',hidden))
    dump('gloss.json',summary)
    print(json.dumps(summary,ensure_ascii=False,sort_keys=True,allow_nan=False))
if __name__=='__main__':
    try:arrange()
    except Exception as ex:fail(ex)

