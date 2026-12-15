"""Verify every fixed signal before running the blind panel. Never print paths or IDs."""
from score8 import *
from qc8 import sound
def preflight():
    seal=ROOT8/'seal8.sha256'
    seal8(seal)
    print('[CHECK] fixed files',len(seal.read_text().splitlines()),sha(seal),flush=True)
    seen=set();n=0
    def verify(src,digest):
        assert digest not in seen
        sound(src,digest);seen.add(digest)
    old=[z for z in rows(Path('R06/learn.jsonl')) if z['id'] not in (93063,98279,82597) and z['ref'] in SOLO]
    assert len(old)==64
    for z in old:verify(z['audio'],z['sha'])
    for part in ('core','cut','reserve'):
        refs=rows(ROOT8/(part+('.refs.jsonl' if part=='core' else '.source.jsonl')))
        ev=rows(ROOT8/(part+'.evidence.jsonl'))
        for a,z in zip(refs,ev,strict=True):
            assert a['id']==z['id'] and a['word']==z['word']
            verify(a['audio'],z['pcm'])
    assert len(seen)==261
    for part in SCOPE:
        seeds,gold=mappings(part)
        if part=='playback':continue
        raw=rows(ROOT8/(part+'.inputs.jsonl'))
        for a,z in zip(raw,gold,strict=True):
            assert set(a)=={'audio','id'} and a['id']==z['id']
            verify(a['audio'],z['pcm']);n+=1
    assert len(seen)==2490 and n==2229
    print('[AUDIO] PCM verified',len(seen),'separate cut files verified in seal',96,'queries',n,flush=True)
if __name__=='__main__':
    try:preflight()
    except Exception as e:
        print('[ERROR]',type(e).__name__,[v.lineno for v in traceback.extract_tb(e.__traceback__)])
        raise SystemExit(1)
