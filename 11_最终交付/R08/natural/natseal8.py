"""Create once, or verify, the independent natural-dialogue source and scoring manifest."""
from natscore8 import *
def audit():
    host()
    for p,d in PINS2.items():assert sha(p)==d
    assert sha(N/'simulation8.json')=='6a9f01d3644058f87182a892528e74b53464f6adac4163b4dcf4b250ee6f060f'
    simulation=json.loads((N/'simulation8.json').read_text())
    assert sha(N/'natmetrics8.py')==simulation['metrics']
    assert sha(N/'natself8.py')==simulation['script']
    assert sha(N/'natplan8.py')==json.loads((N/'plan8.json').read_text())['script']
    assert not S.is_symlink() and S.stat().st_mode&0o777==0o700
    old=[];src=set();used=set()
    for arm,(_,file) in BANKS.items():
        g,m=checkpanel(arm)
        assert not any(w in t or t in w for w in m.words for t in old)
        old.extend(m.words)
        data=rows(S/file);labels=rows(S/(arm+'.tags.jsonl'))
        assert len({z['id'] for z in labels})==len(data)
        for z in labels:
            assert z['pcm'] not in src
            src.add(z['pcm'])
            assert not z['freq'] if arm=='natural' else 1<=z['freq']<=5 and z['grade']>0
        for z in data:
            assert z['audio'] not in used and '110_audio' not in z['audio']
            used.add(z['audio'])
        for k in range(len(labels)//2):
            pair=[z for z in labels if z['matched']==k]
            assert len(pair)==2 and len({(z['freq'],z['grade'],len(z['word'])) for z in pair})==1
        assert not any(z['pcm'] in src for z in g)
    assert len(old)==len(src)==len(used)==212
    for p in sources():
        assert p.is_file()
        if N in p.parents:assert not p.is_symlink() and p.stat().st_mode&0o777==0o600
    for g in [N,S]:assert g.stat().st_mode&0o777==0o700
def main():
    assert len(sys.argv)==2
    token=sys.argv[1]
    if token=='create':
        audit()
        raw=''.join(sha(p)+'  '+str(p)+'\n' for p in sorted(sources())).encode()
        token=atomic(SEAL,raw)
    verify(token);audit()
    print('[VERIFIED]',token,len(sources()),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:fail(e)
