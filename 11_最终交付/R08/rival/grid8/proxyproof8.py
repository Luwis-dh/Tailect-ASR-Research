"""Source, grouping and near-text audit of the historical proxy only."""
from gridscore8 import *
from native8 import R,select,getpart,rows
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as L
import hashlib
from collections import Counter,defaultdict
import soundfile as sf
sys.path.insert(0,str(R.parent/'R06/panel'))
import capacity
def sha(s):return hashlib.sha256(s.encode('utf-8')).hexdigest()
def pcm(p):
    a,s=sf.read(p,dtype='float32',always_2d=True)
    return hashlib.sha256(str((s,a.shape)).encode()+a.tobytes()).hexdigest()
def nearest(held,train):
    out=[]
    for i in range(0,len(held),32):
        z=process.cdist(held[i:i+32],train,scorer=L.normalized_similarity,score_cutoff=.79999,workers=2)
        out.extend(z.max(1).tolist())
    return np.array(out)
def rates(v):
    return dict(n=len(v),nearest80=int((v>=.8).sum()),nearest90=int((v>=.9).sum()),same=int((v>=.99999).sum()))
def audit():
    train,_=select(['learn','augment'])
    source={x['id']:x for x in rows(R/'sets/source.jsonl')}
    support=getpart('mine');query=getpart('practice')
    old=[source[r['id']] for r in support]
    labels=[r['word'] for r in support]
    allrows=train+old+query
    audio={r['id']:r['audio'] for r in allrows}
    assert len(allrows)==len(audio)
    sp=capacity.speakers(audio,{r['id']:(None,r.get('src','magic')) for r in allrows})
    group_map={}
    for z in train:
        i=z['id']
        if i not in sp:
            assert z.get('group') is None
            continue
        assert sha('R08people'+sp[i])[:20]==z['group']
        group_map[sha(sp[i])[:16]]=z['group']
    # Training labels are verified for all 51060 known records. Compare held rows by the original
    # 16-digit capacity label, including one row whose canonical alias relies on an external folder.
    def match(r):return sha(sp[r['id']])[:16]==r['group']
    train_sha={r['sha'] for r in train}
    hsup={pcm(r['audio']) for r in support}
    hold={pcm(r['audio']) for r in old}
    hq={pcm(r['audio']) for r in query}
    texts=[r['ref'] for r in train]
    held=[r['ref'] for r in old+query]
    near=nearest(held,texts)
    known={r['group'] for r in train if r.get('group')}
    assert len(group_map)==len(known)
    def diag(q,v):
        return dict(n=len(q),groups=len({z['group'] for z in q}),seen=sum(z['group'] in group_map for z in q),
                    reconstructible=sum(match(z) for z in q),seen_groups=len({z['group'] for z in q}&set(group_map)),training_text=rates(v))
    train_spans=set()
    support_set=set(labels)
    for s in texts:
        for n in (2,3,4,5):
            for j in range(len(s)-n+1):
                if s[j:j+n] in support_set:train_spans.add(s[j:j+n])
    assert not train_spans
    found={w in train_spans for w in labels};assert found=={False}
    y=np.array([[w in z['ref'] for w in labels] for z in query],bool)
    assert y.sum()==201
    neartext=[];rowflag=[];srcflag=[];mixed=[]
    for i,j in zip(*np.where(y)):
        q,s=query[i],old[j]
        assert q['group']!=s['group'] and q['ref']!=s['ref']
        neartext.append(L.normalized_similarity(q['ref'],s['ref']))
        rowflag.append(q['group'] in group_map)
        srcflag.append(s['group'] in group_map)
        mixed.append((near[i+len(old)]>=.8)|(near[j]>=.8))
    r=np.array(rowflag);s=np.array(srcflag);t=np.array(neartext)
    flags=dict(query_new=~r,query_seen=r,support_new=~s,both_new=~r&~s,either_new=~r|~s,
               neither_near=(t<.8)&~np.array(mixed),strict_query_new=(t<.8)&~np.array(mixed)&~r)
    stats=dict(support=diag(old,near[:len(old)]),query=diag(query,near[len(old):]),
           positive=dict(n=len(t),same_group=0,word_in_training=0,text_similarity=rates(t),
                         active_query_groups=len({r['group'] for r,v in zip(query,y.any(1)) if v}),
                         query_groups=len({z['group'] for z in query})),
           overlap=dict(held_files=[len(hsup),len(hold),len(hq)],with_train=[len(hsup&train_sha),len(hold&train_sha),len(hq&train_sha)],
                       with_query=[len(hsup&hq),len(hold&hq)]),
           train=dict(n=len(train),known_records=sum(r.get('group') is not None for r in train),known_groups=len(known)),
           code=digest(Path(__file__)),counts={k:int(v.sum()) for k,v in flags.items()})
    print('[AUDIT]',stats)
    write('proxyproof8.json',stats)
    file=HERE/'strata8.npz'
    if not file.exists():
        with file.open('xb') as out:np.savez_compressed(out,y=y,**flags)
    else:
        with np.load(file) as z:
            for k,v in flags.items():assert np.array_equal(z[k],v)
    print('[DONE]',digest(HERE/'proxyproof8.json'),digest(file))
if __name__=='__main__':audit()
