"""Only new clean train rows. Exclude the 30 held person components and every proposed challenge phrase."""
from seeds8 import *
def augment(p):
    prior=exposures(p.x)
    # Even unused possible holdouts from a held-out person are removed by both signal hash and near-script.
    future={i for i in p.strict if p.g[i] not in p.voice}|p.used
    held=prior|future
    scripts={p.t(i) for i in held}
    pcms={p.m[i][3] for i in held|p.learn}
    for z in rows(Path('R04/natural/gold.jsonl')):
        if z['id'].startswith('long_train-'):
            scripts.add(norm(z['ref']));pcms.add(z['pcm'])
    near=near_check(scripts)
    rx=re.compile('|'.join(map(re.escape,sorted(p.prior_words,key=lambda w:(-len(w),w)))))
    train=rows(Path('../tiantai_ready_1214/train.jsonl'))
    out=[];why=Counter();stored=set()
    for i in sorted(p.sp):
        if i>=offset:continue
        _,s,d,pcm,t,*_=p.m[i]
        assert s=='magic'
        if p.g[i] not in p.voice:why['held_voice']+=1;continue
        if i in p.learn:why['learn']+=1;continue
        if i in held:why['prior_or_candidate']+=1;continue
        if pcm in pcms or pcm in stored:why['pcm']+=1;continue
        if not .45<=d<=22 or not .75<=len(t)/d<=7.5 or len(t)>108 or SENSITIVE.search(t):why['length_or_sensitive']+=1;continue
        if rx.search(t):why['teaching_word']+=1;continue
        if t in scripts or len(t)>=4 and near(t):why['same_or_near']+=1;continue
        assert train[i-1]['audio']==p.audio[i]
        text=train[i-1]['text'].split('<asr_text>')[-1].strip()
        if rx.search(norm(text)):why['raw_word']+=1;continue
        out.append(dict(id=i,src=s,sec=d,sha=pcm,audio=p.audio[i],text=text,ref=t,kind='general',group=gid(p.g,i)))
        stored.add(pcm)
    out.sort(key=lambda z:(z['sec'],z['id']))
    assert len({z['id'] for z in out})==len(out)
    assert not ({z['id'] for z in out}&(p.learn|held))
    assert all(not rx.search(z['ref']) for z in out)
    assert all(v['group'] for v in out)
    assert all(p.m[i][1]=='magic' for i in p.sp)
    assert len(out)+sum(why.values())==sum(i<offset for i in p.sp)
    ordered=''.join(str(z['id'])+'\n' for z in out).encode('ascii')
    outinfo=dict(n=len(out),sec=round(sum(z['sec'] for z in out),3),groups=len({z['group'] for z in out}),texts=len({z['ref'] for z in out}),history_rows=len(prior),future_rows=len(future),blocked_words=len(p.prior_words),excluded=why,estimated_6k_int8_gib=round(sum(z['sec']*13*6144 for z in out)/2**30,3),files={'augment.jsonl':lines8('augment.jsonl',out),'augment.ids':commit('augment.ids',ordered)})
    print('[AUGMENT]',outinfo)
    json8('augment.json',outinfo)
if __name__=='__main__':
    plan=prepare();share(plan);augment(plan)
