"""Preregister and re-encode every eligible R07 cold donor. No R08 holdout access."""
from ceval8 import *
from native8 import old_gold,Q
from crop8 import charpath,bounds8
from tapes8 import getctc,engine
from cropset8 import extract_ref
from rapidfuzz.distance import Levenshtein as L
from cases8 import IDS,FILES
from isolate8 import WINS
from collections import defaultdict
from cache8 import S
def roster():
    q=old_gold('cold')
    assert len(q)==250 and {z['source'] for z in q}<={'magic','scene','luyin','douyin','ttrjs'}
    assert all((z['source']=='magic')==bool(z['known']) for z in q)
    w=[z['word'] for z in getpart('coldref')]
    assert len(w)==10 and len(set(w))==10
    return q,w
def conflict(a,b):
    ta,tb=a['ref'],b['ref']
    return (a['id']==b['id'] or a['pcm']==b['pcm'] or a['group']==b['group'] or
            a['script_id']==b['script_id'] or ta==tb or L.normalized_similarity(ta,tb)>=.80 or
            min(len(ta),len(tb))>=6 and (ta in tb or tb in ta))
def eligible(q,i):
    return np.array([bool(z['known']) and not conflict(q[i],z) for z in q],dtype=bool)
def clip_digest(t):
    return hashlib.sha256(t.astype('<f4',copy=False).tobytes()).hexdigest()
def planpath():return HERE/'donors.plan.json'
def plan_sha(p):
    return hashlib.sha256(json.dumps(p,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def stratify(q,auto,w):
    data={}
    for j,t in enumerate(w):
        rows=[e for e in auto if e[0]==j]
        ii=sorted({e[1] for e in rows})
        ok=set();counters=Counter()
        for idx in ii:
            valid=eligible(q,idx)
            ok.update(i for i in ii if valid[i])
            counters[int(valid[ii].sum())]+=1
        data[t]=dict(clips=len(rows),sources=len(ii),people=len({q[i]['group'] for i in ii}),
            cross_available=len(ok),query_count_by_source={str(n):v for n,v in sorted(counters.items())})
    return data
def audio_id(y):
    return hashlib.sha256(str((16000,(len(y),1))).encode()+y.astype('f').tobytes()).hexdigest()
@torch.inference_mode()
def setup():
    torch.set_num_threads(2)
    q,w=roster()
    v=getpart('cold')
    assert [r['id'] for r in v]==[r['id'] for r in q]
    _,clf,chars=getctc('hearB','cpu')
    idx={s:i for i,s in enumerate(chars)}
    xs=geth('hearB','cold')
    audio={}
    def stream(i):
        if i not in audio:
            assert q[i]['known'] and q[i]['source']=='magic'
            y=engine.read_audio(v[i]['audio'])
            assert audio_id(y)==q[i]['pcm']
            audio[i]=y
        return audio[i]
    windows=[];clips=[];oov=[]
    def add(j,i,a,b,ref):
        t=stream(i)[a:b].copy()
        assert len(t)>800 and np.isfinite(t).all()
        windows.append([int(j),int(i),int(a),int(b),ref,clip_digest(t)])
        clips.append(np.pad(t,(1920,1920)))
    for j,t in enumerate(w):
        for i,z in enumerate(q):
            if t not in z['positive']:continue
            assert t in z['ref']
            path=charpath(xs[i],clf,z['ref'],idx);assert path
            y=stream(i)
            for s in range(len(z['ref'])-len(t)+1):
                if z['ref'][s:s+len(t)]!=t:continue
                a,b=bounds8(path,s,s+len(t),len(xs[i]))
                left=max(0,int(a*16000/13));right=min(len(y),int(round(b*16000/13)))
                add(j,i,left,right,'automatic')
                oov.append(any(k not in idx for k in t))
    assert len(windows)==54 and len({t[1] for t in windows})==50
    summary=stratify(q,windows,w)
    witnesses=[]
    for key,uid in zip(FILES,IDS,strict=True):
        i=next(n for n,z in enumerate(q) if z['id']==uid)
        code=key[:-4];l,r=WINS[code]
        add(w.index('柚子'),i,round(l*16000),round(r*16000),code)
        witnesses.append(i)
    assert len(windows)==59 and len(clips)==59
    details=dict(code=digest(Path(__file__)),listener=digest(D/'hearB.pt'),window=digest(CORE/'crop8.py'),
        automatic=54,manual_count=5,unknown_character=sum(oov),groups=len({z['group'] for z in q if z['known']}),
        confirmed=sum(bool(z['known']) for z in q),source=summary,all=plan_sha(windows),
        clips=plan_sha([clip_digest(u) for u in clips]),cold=digest(S/'panel/cold.gold.jsonl'),
        seed=19891,word_order=w,witnesses=plan_sha(witnesses),
        rule='Archive rule 2026-12-15. Historical only. 54/54 exact spellings in 50 labelled rows; no selection on predictions.',
        primary='GridB. Single replacement among 74. Average cuts within donor, donors within person, people within target; equal target weight per word, equal word weight over evaluable disyllables. Unchanged bank reference on same queries.',
        transfer='Require distinct known person, PCM, script id, text. Exclude normalized edit similarity >=.8 and inclusion of >=6 character texts. Hold out all non-magic groups. Repeated targets counted once per utterance.',
        outcomes='First-rank change, top-five, location within two CTC frames, and strict whole-bank threshold calibrated using 1024 train backgrounds. Count missing coverage and false positives. Also tabulate original misses.',
        decision='Support mismatch evidence if mean first-rank change exceeds .10 across eligible double-character words and both individual terms gain. Report losses and false alarms separately. No production decision.',
        joint='128 unconditional dictionaries for words having verified cross-person transfer. Select donor speaker, utterance, then occurrence uniformly. Reject the union of overlaps for every trial, score reference on identical rows.',
        manual='Window choices fixed previously by ear. P1-P4 and Oil1 are a separate adversarial check. Do not mix manual and automatic boundaries. Oil1 is a false sense control. Never count repeated use of the same voice as transfer.',
        quality='Written-label identity is a proxy; actual dialect reading and sense uncertain. Only PCM-controlled padding and recropping keep the exact same vocal token.',
        encoding='Independent audio clips. Add exactly 120ms of zeros on each side, then apply the standard energy trimming after hearB. No full-utterance tokens supplied to the encoder.',
        other='GridC secondary and same-person exploratory. R07 masks only. No blind material.')
    return details,windows,clips
def main(check_only):
    t=time.monotonic()
    d,windows,clips=setup()
    if check_only:
        write(planpath().name,d)
        note('[SUMMARY]',d['source'],d['unknown_character'])
        return
    assert json.loads(planpath().read_text())==d
    path=HERE/'donors.pt'
    assert not path.exists()
    torch.cuda.set_per_process_memory_fraction(min(.30,9.7*1024**3/torch.cuda.get_device_properties(0).total_memory))
    e=engine.Engine(Q);net,_,_=getctc('hearB')
    z=torch.cat([extract_ref(e,net,clips[i:i+24]) for i in range(0,len(clips),24)])
    assert tuple(z.shape)==(59,16,384) and torch.isfinite(z).all()
    save(dict(windows=windows,features=z,plan=digest(planpath())),path)
    note('[DONE]',digest(path),path.stat().st_size,'MiB',torch.cuda.max_memory_allocated()//1048576,
         'seconds',round(time.monotonic()-t,2))
if __name__=='__main__':main('--seal' in sys.argv)
