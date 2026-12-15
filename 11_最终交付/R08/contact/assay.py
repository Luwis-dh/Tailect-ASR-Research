"""Pre-specified old-panel diagnostics. Produces no transcript, speech, speaker or media key.
The forced rank for a conflicting meaning measures potential confusion, never a correct edit.
"""
from scope import *
from collections import Counter,defaultdict
import numpy as np
AUDIO=HERE/'private1';WORDS=HERE/'private2'
GLOSSES=['自己','本人','老婆','祖母','祖父']
ROLES=['自己','母亲','奶奶','婆婆']
ROLE_MAP={'M080.q03':'奶奶','M067.q03':'婆婆','M008.q03':'自己','M013.q03':'母亲'}
RIVAL={'M017.q02':'爷爷','M019.q02':'爷爷',**ROLE_MAP}
OPS=['natural','silence','elsewhere','alone']
def test_kind(c):
    if c['strict'] and c['form']=='near' and c['kind']=='support':return 'positive'
    if c['strict'] and c['form']=='near' and c['kind']=='foil':return 'foil'
    return 'other'
def metric(score,key,right):
    assert np.isfinite(score).all() and score.shape==(82,)
    count=int((score>=score[key]).sum())      # pessimistic for ties
    return [count,int(count==1),int(count<=5),int(right),int(count==1 and right)]
def order(labels,v):
    return [labels[j] for j in np.argsort(-np.asarray(v),kind='stable')]
def channel(terms,key,raw,peak,here,score,allctx,where,obs,wide=False):
    # p maps each label to a support. q maps each support to a gloss.
    ids=np.arange(len(terms));same=ids[np.array([len(w)==2 for w in terms])]
    assert len(terms[key])==2
    p=np.repeat(ids[None,:],len(same),0)
    for j in range(len(same)):p[j,same]=np.roll(same,j)
    assert (p[1:,same]!=same[None,:]).all()
    assert np.array_equal(np.sort(p,axis=1),np.broadcast_to(ids,p.shape))
    lift=np.clip(score,-3.,3.)
    result={}
    normal=raw+lift[ids,ids]
    result['joint']=metric(normal,key,here[key])
    result['words_at_own_peak']=metric(score[ids,ids],key,here[key])
    if wide:return result
    wrong_demo=raw[p]+lift[p,ids[None,:]]
    wrong_gloss=raw[None,:]+lift[ids[None,:],p]
    assert np.allclose(wrong_demo[0],normal) and np.allclose(wrong_gloss[0],normal)
    for name,t,times in [('different_demo',wrong_demo,here[p[:,key]]),('different_meaning',wrong_gloss,here[key].repeat(len(same)))]:
        rank=(t>=t[:,key,None]).sum(1)
        assert rank[0]==result['joint'][0]
        first=rank==1
        counts=np.c_[rank,first,rank<=5,times,first&times]
        # Keep joint shifts paired across utterances; these are complete cyclic controls, not fresh independent trials.
        result[name]=counts[1:]
    for j,tag in enumerate(['given_window','earlier','later']):
        result[tag]=metric(allctx[j,:82],key,True)
    result['no_prior_subtraction']=metric((allctx[0]+obs['prior'])[:82],key,True)
    if terms[key]=='妻子':
        alt=len(terms)+GLOSSES.index('老婆')
        new=normal.copy()
        new[key]=raw[key]+lift[key,alt]
        result['wife_alias']=metric(new,key,here[key])
        new=allctx[0,:82].copy();new[key]=allctx[0,alt]
        result['wife_alias_given_window']=metric(new,key,True)
    return result
def inspect(i,case,terms):
    c,_,g,d=case
    key=terms.index(c['word']);label=test_kind(c)
    a,b=c['span']
    f='%03d.npz'%i
    with np.load(AUDIO/f) as sound,np.load(WORDS/f) as obs:
        assert int(sound['index'])==i==int(obs['index'])
        assert str(sound['identity'])==sha(AUDIO/'identity.json') and str(obs['identity'])==sha(WORDS/'identity.json')
        assert str(obs['source'])==sha(AUDIO/f)
        tracks=sound['grid']
        assert tracks.ndim==3 and tracks.shape[0]==4 and tracks.shape[2]==len(terms)==82
        times=np.arange(tracks.shape[1])/13.
        raw=tracks.max(1).astype('float64')
        peak=tracks.argmax(1)
        target=(times>=a)&(times<=b)
        here=target[peak]
        origtime=float(times[peak[0,key]])
        local=tracks[:,target,key].max(1).astype('float64')
        assert np.all(raw[:,key]>=local)
        can=float(sound['off'])>=0
        off_db=float(sound['db'])
        ranks={n:metric(x,key,h[key]) for n,x,h in zip(OPS,raw,here,strict=True) if can or n!='elsewhere'}
        T=obs['score']
        assert T.shape==(167,len(terms)+len(GLOSSES))
        for radius,j in [('narrow',0),('wide',1)]:
            r=channel(terms,key,raw[0],peak[0],here[0],T[j*82:(j+1)*82],T[-3:],key,obs,wide=bool(j))
            ranks.update({('wide_' if j else '')+k:v for k,v in r.items()})
        character_seen=[int(obs['leak'][j,key]) for j in (key,82+key,-3)]
        cut=[int(obs['cut'][j,key]) for j in (key,82+key,-3)]
        cut_n=[int(obs['stats'][j,2]) for j in (key,82+key,-3)]
        # Baselines use only the original V5.1 response, without registry hints.
        text=d['parts'][0]['raw']
        literal=c['word'] in text
        gloss=bool(c['need']) and all(re.search(p,text) for p in c['need']) and not (c['forbid'] and re.search(c['forbid'],text))
        alt=None
        bank=terms+GLOSSES
        if c['tag'] in RIVAL:
            right=RIVAL[c['tag']]
            alt=dict(tag=c['tag'],expected=right,matched=terms[key],natural=ranks['natural'],joint=ranks['joint'],
                     raw_score=round(float(raw[0,key]),3),position=round(origtime,3),window=[a,b])
            labs=ROLES if c['tag'] in ROLE_MAP else ['爷爷','公公']
            block=[bank.index(w) for w in labs]
            obs_indices=[-3,-2,-1,key,82+key]
            alt['context_order']=[order(labs,T[j,block]) for j in obs_indices]
            alt['context_rounded']=[round(float(v),3) for v in T[-3,block]]
            alt['ctx_has_label_outside']=[bool(obs['leak'][j,block].any()) for j in obs_indices]
            alt['aligned_count']=cut_n
            # An exact alternate BERT tokenization could leave a different grammatical slot.
            if c['tag'] in ROLE_MAP:
                other=['本人','妈妈','祖母','婆婆']
                alt['alternate']=order(other,[T[-3,bank.index(w)] for w in other])
        at=obs['stats'][-3]
        assert (len(sound['ctc'])==len(__import__('unicodedata').normalize('NFKC',''.join(c for c in text if c.isalnum())).lower())) or not at[-1]
        src=g['source']
        overlap=g['overlap']
        touch=any(overlap[k] for k in ('id_seen','pcm_seen','script_seen','similar','embedded'))
        speaker=overlap.get('speaker')
        paired=can and -3<=off_db<=3
        raw_four=raw[:,key]
        if label=='positive':
            assert not c.get('forbid')
        return dict(tag=c['tag'],label=label,word=c['word'],ranks=ranks,span=[a,b],src=src,
                    can=can,paired=paired,db=off_db,touch=touch,tier=c['tier'],speaker=speaker,
                    seen=overlap.get('speaker_seen'),stats=[literal,gloss],alt=alt,
                    aligned=bool(at[-1]),leak=character_seen,removed=cut,cut_n=cut_n,
                    frac=float(target.mean()),main_time=origtime,
                    raw=raw_four,local=local,all_glosses=T[-3,:82],
                    avg_other=float((np.delete(here[0],key)).mean()),
                    own_error=round(abs(origtime-(a+b)/2),5))
def stats(records):
    out={};n=len(records)
    if not n:return None
    out['n']=n;out['words']=dict(Counter(r['word'] for r in records));out['src']=dict(Counter(r['src'] for r in records))
    out['known_groups']=len({r['speaker'] for r in records if r['speaker']})
    out['id_unknown']=sum(not r['speaker'] for r in records)
    out['local_window_chance']=round(float(sum(r['frac'] for r in records)),3)
    out['other_peak_chance']=round(float(sum(r['avg_other'] for r in records)),3)
    out['aligned']=sum(r['aligned'] for r in records)
    for k in ['leak','removed','stats']:out[k]=np.sum([r[k] for r in records],0).astype(int).tolist()
    out['no_char_cut']=np.sum(np.array([r['cut_n'] for r in records])==0,axis=0).astype(int).tolist()
    for name in sorted(set().union(*(r['ranks'] for r in records))):
        items=[r['ranks'][name] for r in records if name in r['ranks']]
        v=np.array(items)
        if v.ndim==3:
            metrics=v.sum(0)[:,1:]
            out[name]=dict(n=len(v),cyclic=len(metrics),mean=[round(float(t),3) for t in metrics.mean(0)],
                           minimum=metrics.min(0).tolist(),maximum=metrics.max(0).tolist())
        else:
            values=v[:,1:].sum(0).tolist()
            out[name]=dict(n=len(v),median=float(np.median(v[:,0])),count=values)
    for k in ['raw','local']:
        t=np.stack([r[k] for r in records if r['can']]) if any(r['can'] for r in records) else None
        if t is None:continue
        dif=t[:,2]-t[:,1]
        out[k]=dict(n=len(t),median=np.round(np.median(t,0),3).tolist(),
                    mean=np.round(t.mean(0),3).tolist(),more=int((dif>0).sum()),equal=int((dif==0).sum()),
                    less=int((dif<0).sum()),paired_median=round(float(np.median(dif)),3),
                    paired_mean=round(float(dif.mean()),3))
    out['context_effect']={}
    for a,b in [('natural','joint'),('natural','wide_joint'),('natural','silence'),('natural','elsewhere'),
                ('joint','wide_joint'),('joint','wife_alias')]:
        ds=[(t['ranks'][a],t['ranks'][b]) for t in records if b in t['ranks']]
        if not ds:continue
        d=np.array([np.asarray(x)-np.asarray(y) for x,y in ds])
        out['context_effect'][a+'->'+b]=dict(n=len(d),better_first=int((d[:,1]<0).sum()),worse_first=int((d[:,1]>0).sum()),
                    better_joint=int((d[:,-1]<0).sum()),worse_joint=int((d[:,-1]>0).sum()),
                    improved_rank=int((d[:,0]>0).sum()),lowered_rank=int((d[:,0]<0).sum()))
    return out
def run():
    ref,tests=fixed();terms=[r['word'] for r in ref]
    assert sha(AUDIO/'identity.json')=='96af8e567e66375324455c9441f079f3dc890fad81db2bed75282e7c24f1b61e'
    assert sha(WORDS/'identity.json')=='ee910b7bdda5c43f168fa622b10d9f35d80f0bd692cc71b00e4b1371905ea96e'
    records=[inspect(i,r,terms) for i,r in enumerate(tests)]
    pos=[r for r in records if r['label']=='positive']
    neg=[r for r in records if r['label']=='foil']
    misc=[r for r in records if r['label']=='other']
    assert [len(pos),len(neg),len(misc)]==[36,5,28] and sum(r['word']=='妻子' for r in pos)==30
    groups={'positive':pos,'foil':neg,'other':misc,'repeat':[r for r in pos if r['word']=='妻子'],
            'uncommon':[r for r in pos if r['word']!='妻子'],'contact':[r for r in pos if r['touch']],
            'other_group':[r for r in pos if r['seen'] is False],'pre':[r for r in pos if r['tier']=='pre'],
            'similar_db':[r for r in pos if r['paired']],'no_prior_word':[r for r in pos if not r['stats'][0]],
            'hidden_outside':[r for r in pos if not r['leak'][0] and r['cut_n'][0] and r['aligned']],
            'no_given_leak':[r for r in pos if not r['leak'][2] and r['cut_n'][2] and r['aligned']]}
    groups.update({'source_'+s:[r for r in pos if r['src']==s] for s in sorted({r['src'] for r in records})})
    data={k:stats(v) for k,v in groups.items()}
    byword={k:[r for r in pos if r['word']==k] for k in sorted({r['word'] for r in pos})}
    macro={}
    for name in ('natural','joint','wide_joint','silence','alone','given_window'):
        m=[np.mean([r['ranks'][name][1:] for r in grp],0) for grp in byword.values()]
        macro[name]=np.round(np.mean(m,0),6).tolist()
    examples=[]
    for r in pos+neg:
        examples.append({k:r[k] for k in ['tag','word','label','span','leak','cut_n']}|
                        dict(time=round(r['main_time'],3),other=bool(r['can']),
                             scores=[round(float(q),3) for q in r['raw']],
                             ranks={k:r['ranks'][k][0] for k in ['natural','silence','alone','joint','wide_joint','given_window','wife_alias','elsewhere'] if k in r['ranks']}))
    out=dict(schema='contact8-1',hashes={k:sha(HERE/k) for k in ('scope.py','probe.py','contexts.py',Path(__file__).name)},
             definitions='counts [rank1,rank<=5,peak-in-window,rank1-and-peak]. Window-given rows have no independent timing credit.',
             sums=data,words={k:stats(v) for k,v in byword.items()},macro=macro,examples=examples,
             pairs=[r['alt'] for r in records if r['alt']])
    write_once(HERE/'result.json',out)
    print('[CONTACT]',len(pos),len(neg),len(misc),sha(HERE/'result.json'))
    for k in ['positive','repeat','uncommon','foil']:
        print('[RANK]',k,[(name,v['count']) for name,v in data[k].items() if name in ('natural','silence','elsewhere','alone','joint','given_window')])
if __name__=='__main__':run()
