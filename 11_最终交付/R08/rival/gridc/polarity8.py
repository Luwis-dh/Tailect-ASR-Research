"""Old, known-group challenge for one lexical polarity pair.
No waveform and no R08 evaluation set are read. Score only historical matching clips.
"""
from expand8 import *
from native8 import old_gold,R
from sklearn.metrics import roc_auc_score
POS='认识';NEG='不认识'
OLDER=('fresh','foil','dev','lock')
PLAN='polarity-rule.json'
FILTERS=(
    '不 没 無 无 勿 弗 未 别 莫 甭 非 否 难 免 从来 孬 未必 不能'.split(),
    '谁 么 吗 呢 啥 哪 怎么 ? ？ 为何 是否 几 多少 何处 什么 多久 难道 岂 能不能'.split(),
    '如果 要是 假如 虽然 即使 除非 认为 以为 好像 可能 应该 觉得 据说 听说 说 问 记得 希望 看来 想 再 假装 明明'.split())
def rule():
    return dict(script=digest(Path(__file__)),historical=OLDER,source='magic, known only',
        objective='Both directions of one spelling contrast after the known negative-only prefix diagnostic. No sense labels and no independent claim.',
        positive='exactly one 认识, no 不认识; excludes repeated affirmative or mixed spelling',
        negative='27 previously identified cold sentences with exactly one 不认识 and no other 认识',
        controls=FILTERS,
        filter='Drop any trigger outside the contrast from each complete transcript. Crude orthographic proxy only.',
        duplicates='Skip duplicated PCM, count equal transcripts and overlap with training and the opposite group.',
        metrics='fixed gridB/C, all 74, original cutoff, both directions, equal-class accuracy, within-speaker pairs and AUROC for score difference',
        sanity='compare gridB/C negative-side standalone ranks to the frozen prior outputs, never use new data to tune.')
def guarded(t):
    return not any(k in t for part in FILTERS for k in part)
def ph(s):return hashlib.sha256(s.encode()).hexdigest()
def groupbook():
    # Old aliases link folder-level groups. Only metadata of authorized non-phone rows.
    sys.path.insert(0,str(R.parent/'R05/panel'))
    from create import speakers
    _,train,_=getfit('hearB')
    train=[r for r in train if r['kind']!='phone']
    assert all(POS not in r['ref'] for r in train)
    speech={z['id']:z for z in train if z['src']=='magic' and z.get('group')}
    groups=speakers({i:r['audio'] for i,r in speech.items()},{i:(None,'magic') for i in speech})
    keys={ph(actor)[:16] for i,actor in groups.items() if ph('R08people'+actor)[:20]==speech[i]['group']}
    valid={speech[i]['group'] for i,actor in groups.items() if ph('R08people'+actor)[:20]==speech[i]['group']}
    known={z['group'] for z in speech.values()}
    return keys,dict(train_known=len(known),train_checked=len(valid),absent=len(known-valid),old_keys=len(keys),bridge=digest(R.parent/'R05/panel/create.py')),{r['sha'] for r in train}
def cohort():
    keys,report,pcm=groupbook()
    used=set();rows=[];skip=Counter()
    for tag in ('cold',)+OLDER:
        g=old_gold(tag)
        candidates=[]
        for i,v in enumerate(g):
            if v['source']!='magic' or not v['known']:continue
            t=v['ref']
            if POS not in t:continue
            if tag=='cold':
                if t.count(POS)!=1 or NEG not in t:skip['cold_mixed']+=1;continue
                word=NEG
            else:
                if t.count(POS)!=1 or NEG in t:skip['other_mixed_or_literal_negative']+=1;continue
                word=POS
            if v['pcm'] in used:skip['duplicate_pcm']+=1;continue
            used.add(v['pcm'])
            row=dict(part=tag,negative=bool(tag=='cold'),guard=guarded(t.replace(word,'')),g=v['group'],
                     known=v['group'] in keys,prior=v.get('in_prior'),sha=v['pcm'] in pcm,text=ph(t))
            candidates.append((i,row))
        if candidates:
            h=geth('hearB',tag)
            assert len(h)==len(g) and [z['id'] for z in getpart(tag)]==[z['id'] for z in g]
            rows.extend((q,h[i].float().clone()) for i,q in candidates)
    assert sum(x['negative'] for x,y in rows)==27
    hints=[z for z,h in rows]
    metadata=Counter(z['part'] for z in hints)
    counts=Counter(z['part'] for z in hints if z['guard'])
    note('[COHORT]',dict(metadata),dict(counts),dict(skip),report)
    return rows,dict(groups=report,excluded=dict(skip),all=dict(metadata),guarded=dict(counts))
def branch(keep,t,raw,ip,ineg,limit):
    labels=np.array([z['negative'] for z in t])
    margin=raw[:,ineg]-raw[:,ip]
    top=raw.argmax(1)
    people=np.array([z['g'] for z in t]);seen=np.array([z['known'] for z in t])
    result={}
    for name,correct,sel in [('affirmative',ip,keep&~labels),('negative',ineg,keep&labels)]:
        wrong=ip if correct==ineg else ineg
        subset=[z for z,ok in zip(t,sel) if ok]
        result[name]=dict(rows=len(subset),groups=len(set(people[sel])),
                trained_group=int((sel&seen).sum()),training_pcm=sum(q['sha'] for q in subset),
                unique_text=len(set(z['text'] for z in subset)),prior_true=sum(q['prior'] is True for q in subset),
                prior_unknown=sum(q['prior'] is None for q in subset),
                pair_wins=int((raw[sel,correct]>raw[sel,wrong]).sum()),ties=int((raw[sel,correct]==raw[sel,wrong]).sum()),
                first=int((top[sel]==correct).sum()),inverse_first=int((top[sel]==wrong).sum()),
                accepted=int((raw[sel,correct]>limit).sum()),inverse_accepted=int((raw[sel,wrong]>limit).sum()),
                margin_median=round(float(np.median(margin[sel])),6) if sel.any() else None)
    yes=keep&labels;no=keep&~labels
    shared=set(people[yes])&set(people[no]);result['shared']=len(shared)
    if yes.any() and no.any():
        result['auc']=round(float(roc_auc_score(labels[keep],margin[keep])),6)
        rate=lambda x:float(((x>0)+.5*(x==0)).mean())
        result['balanced']=round(.5*(rate(margin[yes])+rate(-margin[no])),6)
        if shared:
            probs=[]
            for person in sorted(shared):
                u=margin[yes&(people==person)];v=margin[no&(people==person)]
                probs.append(rate((u[:,None]-v[None,:]).ravel()))
            result['mean_within_person']=round(float(np.mean(probs)),6)
    return result
@torch.inference_mode()
def main():
    if '--seal' in sys.argv:write(PLAN,rule());return
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert json.loads((HERE/PLAN).read_text())==json.loads(json.dumps(rule()))
    rows,co=cohort()
    info=[z for z,h in rows];queries=[h for z,h in rows]
    allrows=np.ones(len(info),dtype=bool)
    guard=np.array([z['guard'] for z in info],bool)
    unseen=np.array([not z['known'] for z in info],bool)
    bank,r,h,v,y=material('hearB','cold')
    refs=torch.stack([resample(t,16) for t in r]).float()
    out=dict(rule=digest(HERE/PLAN),cohort=co,systems={})
    for name in ('gridB','gridC'):
        net=restore(name)
        with np.load(MODELHOME[name]/f'scores.{name}.cold.npz') as z:
            assert z['words'].tolist()==bank
            limit=cutoff(z['bg'])
        s,_=score(net,net.key(refs),queries)
        sub=lambda mask:branch(mask,info,s,bank.index(POS),bank.index(NEG),limit)
        summary=dict(all=sub(allrows),guard=sub(guard),no_known_match=sub(unseen),threshold=round(limit,6))
        note('[BOTH]',name,summary['all'])
        out['systems'][name]=summary
    write('polarity8.json',out)
if __name__=='__main__':main()
