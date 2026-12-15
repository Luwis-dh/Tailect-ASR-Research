"""Blindly place two identical masks. Then ask a single frozen language model which
position gives higher posterior lift to the same word. Inputs stay on the host.
"""
from contexts import *
from assay import test_kind
def values(reader,items):
    """Each input holds ordered segments split at one or two gaps, all gaps predict the same string."""
    unique=[];pairs=[]
    for parts,w in items:
        ids=[reader.start];locations=[]
        for j,part in enumerate(parts):
            if j:
                indices=reader.tokens(w)
                locations.append([(len(ids)+i,token) for i,token in enumerate(indices)])
                ids+=[reader.mask]*len(indices)
            ids+=reader.tokens(part)
        ids+=[reader.end]
        assert len(ids)<=512
        unique.append(ids);pairs.append(locations)
    result=[]
    for start in range(0,len(unique),28):
        pack=unique[start:start+28];group=pairs[start:start+28]
        a=torch.nn.utils.rnn.pad_sequence([torch.tensor(ids) for ids in pack],batch_first=True)
        h=reader.m.bert(input_ids=a,attention_mask=(a!=0).long()).last_hidden_state
        loc=[(i,k,t) for i,p in enumerate(group) for sub in p for k,t in sub]
        i,k,t=map(torch.as_tensor,zip(*loc))
        assert (a[i,k]==reader.mask).all()
        logits=reader.m.cls(h[i,k]).float().log_softmax(-1)
        candidates=logits[torch.arange(len(i)),t].numpy().astype('float64')
        offset=0
        for q in group:
            x=[]
            for s in q:
                x.append(float(candidates[offset:offset+len(s)].mean()))
                offset+=len(s)
            result.append(x)
        assert offset==len(candidates)
    return result
def sign(a):
    if a>1e-5:return 1
    if a< -1e-5:return -1
    return 0
def context(test,audio,word):
    c,_,g,history=test
    raw=flat(stripped(history['parts'][0]['raw']))[0]
    pos=audio['ctc'].astype('float64')/13.
    assert len(raw)==len(pos)
    a,b=c['span'];t=float(audio['off'])
    assert t>=0
    goals=[(a-SIDE,b+SIDE),(t-SIDE,t+b-a+SIDE)]
    inds=[(int(np.searchsorted(pos,l)),int(np.searchsorted(pos,h,side='right'))) for l,h in goals]
    first=int(t<a);second=1-first
    q,w=inds[first];e,r=inds[second]
    assert q<=e and w<=r
    # For extended windows that overlap, place no observed token in the gap.
    two=(raw[:q],raw[w:e] if e>w else '',raw[r:])
    both=[raw[l:h] for l,h in inds]
    side=[(raw[:l],raw[h:]) for l,h in inds]
    phrases={'妻子':'老婆|太太|妻子|媳妇|爱人|配偶|娘卡','父亲':'爸|父亲',
             '爸爸':'爸|父亲|老头','爷爷':'爷|祖父|公公|老易','奶奶':'奶奶|祖母|婆婆|老娘',
             '婆婆':'母亲|妈妈|奶奶|祖母|婆婆|老娘|自己','公公':'爷|祖父|公公|老易',
             '零钱':'零钱|钞票|散钱|硬币|零钱包'}
    expr=phrases.get(c['word'],c['word'])
    clean=not any(re.search(expr,s) for pair in side for s in pair)
    checks=dict(valid=int(min(map(len,both))>0),disjoint=int(w<=e),clean=int(clean),
                both_clean=int(not any(re.search(expr,s) for s in two)))
    return [(p,word) for p in [*side,two]],first,checks
def count(sub):
    if not sub:return None
    ans=dict(n=len(sub))
    for name in ['one','two']:
        v=[float(z[name]) for z in sub]
        ans[name]=dict(wins=sum(sign(d)>0 for d in v),lost=sum(sign(d)<0 for d in v),ties=sum(sign(d)==0 for d in v),
                       mean=round(float(np.mean(v)),4),median=round(float(np.median(v)),4))
    return ans
@torch.inference_mode()
def main():
    ref,tests=fixed()
    assert prepare()=='ee910b7bdda5c43f168fa622b10d9f35d80f0bd692cc71b00e4b1371905ea96e'
    all_cases=[];inputs=[]
    for i,case in enumerate(tests):
        c=case[0]
        if test_kind(c)=='other':continue
        with np.load(AUDIO/('%03d.npz'%i)) as v:
            if float(v['off'])<0:continue
            for word in [c['word']]+(['老婆'] if c['word']=='妻子' else []):
                xs,first,flags=context(case,v,word)
                inputs.extend(xs)
                all_cases.append(dict(word=word,kind=test_kind(c),order=first,**flags))
    reader=Read('cpu')
    vals=values(reader,inputs)
    for i,r in enumerate(all_cases):
        a,b,both=vals[3*i:3*i+3]
        r.update(one=a[0]-b[0],two=both[r['order']]-both[1-r['order']])
    pos=[r for r in all_cases if r['kind']=='positive' and r['word']!='老婆']
    assert len(pos)==34
    sets={'positive':pos,'alias':[r for r in all_cases if r['word']=='老婆'],
          'foil':[r for r in all_cases if r['kind']=='foil'],
          'repeat':[r for r in pos if r['word']=='妻子'],'uncommon':[r for r in pos if r['word']!='妻子'],
          'words_both':[r for r in pos if r['valid']],'disjoint':[r for r in pos if r['disjoint']],
          'both_clear':[r for r in pos if r['valid'] and r['disjoint'] and r['both_clean']],
          'singles_clear':[r for r in pos if r['valid'] and r['disjoint'] and r['clean']]}
    result=dict(schema='contact8-context.1',identity=sha(ROOM/'identity.json'),script=sha(Path(__file__)),
                labels={k:count(v) for k,v in sets.items()})
    write_once(HERE/'places.json',result)
    print('[SLOTS]',len(pos),sha(HERE/'places.json'))
if __name__=='__main__':main()
