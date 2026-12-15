"""Freeze old diagnostic and run its artificial text checks before actual scores exist."""
from judge_gloss import *
PIN={
'history8.py':'47e10f81a47a3347b0955d34a32d65f8fb5c887b6994bee108e0f85151153238',
'rules_gloss.py':'f71ac93448add5fd7372052c7cca3df179ff50553991b2c3aacd16673f61bc16',
'panel_gloss.py':'3e3e28083d8ce03360862080ed78237d0302b7b11528ec6c22d3e8d4ebdd6215',
'score_gloss.py':'5adf87e4505788a15d72fa81a301875485452d8d2f8dbeea173b0d2ae39034cc',
'test_gloss.py':'e139ea3f4b0fb26125963b3afabf97910a54cceaa6eccc910a875bd2873a95e3',
'judge_gloss.py':'b749359cbe543af0c6910c7ad1562545e715fbbf1ea61ca3f901052a7e2a0550',
'protocol_gloss.md':'2fa262af0ebdfc1da473773ca350887bb7921bd1ea52b12c6fcd35c66e6af359',
'gloss.json':'6f4d96e3c2923c7eb0779872f2b6f4c3539bf8b3c4b3ad69b1fc9d0d72633670',
'controls.json':'0c78c4f7a9a95acd235dac5bd3878c9af28b341c4bbc9a1fa9ee92018720db19',
'gloss.inputs.jsonl':'d58f11ccd6de25762da149c8bea9429c1b07278f6155bb62d642a9a34f23d8f8',
'gloss.refs.jsonl':'7e86a84bf709fabe85353d7eab0a428d528835328a775e7dc2274c64788fa6d5',
'gloss.rival.refs.jsonl':'ff5d6839497339e599176c18c3ec28f9156d27aa7cacee3365b35b21a80ac56f',
'gloss.gold.private.jsonl':'9adddcd031329259704dce0fd826edf2d4b7b375af93b59a0ba4f279e4cfd092'}
def seal():
    os.umask(0o077)
    assert not os.getenv('CUDA_VISIBLE_DEVICES')
    assert all(sha(P/f)==digest for f,digest in PIN.items())
    assert all(sha(f)==digest for f,digest in pins.items())
    meta,gold=prepare()
    assert meta['metrics']['positives']['core']['n']==12
    assert meta['metrics']['negatives']['all']['n']==27
    assert not set(''.join(TEACH))&set(''.join(TEACH.values()))
    verify()
    files={P/f for f in PIN}|{P/'seal_gloss.py',P/'counterfactual.json'}|{p for p in pins if p.parts[0] in ('R07','R08')}
    content=''.join(sha(item)+'  '+str(item)+'\n' for item in sorted(files)).encode()
    digest=emit('gloss8.sha256',content)
    out=dict(seal=digest,locked=len(files),n=len(gold),refs=len(TEACH),original_chars_in_labels=0,
             no_predictions=True,no_test=True)
    dump('seal.json',out)
    print(json.dumps(out,sort_keys=True))
if __name__=='__main__':
    try:seal()
    except Exception as exc:fail(exc)

