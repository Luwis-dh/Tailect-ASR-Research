"""Frozen CLI. Aggregate-only. Run after the project-level freeze with the verified scoring SHA."""
from natmetrics8 import *
from natplan8 import PINS2,BANKS
import argparse
SEAL=N/'natural8.sha256'
BASEPLAN='d2a638f90b1597d223b7065e8a7f490a862c79a6b3d3592dd772faaaf6f4dc32'
PRIVATE={'natural':'70e2b37d600d48552f9323e4d05a484a031a7d9dd547b65f0e40162e34a30be0',
         'scarce':'c2e15a5ff65b3b5ef0e9ed1e81bcfdcb91969d308f5179a777758b9c4ef63677'}
def sources():
    files=set(PINS)|set(PINS2)
    files.update(N/k for k in ['natplan8.py','natmetrics8.py','natscore8.py','natself8.py','natseal8.py','natprotocol8.md',
                                'plan8.json','simulation8.json'])
    for part,(_,file) in BANKS.items():files.update([S/file,S/(part+'.tags.jsonl')])
    return files
def verify(seal):
    assert sys.flags.optimize==0 and re.fullmatch('[0-9a-f]{64}',seal)
    assert SEAL.is_file() and not SEAL.is_symlink() and sha(SEAL)==seal
    files=sources();lines=SEAL.read_text().splitlines();seen=set()
    assert len(lines)==len(files)
    for line in lines:
        sig,rel=line.split('  ',1);path=Path(rel)
        assert path in files and path not in seen and sha(path)==sig
        seen.add(path)
    assert seen==files
def checkpanel(part):
    assert sha(N/'plan8.json')==BASEPLAN
    info=json.loads((N/'plan8.json').read_text())['summary'][part]
    f=S/BANKS[part][1];k=S/(part+'.tags.jsonl')
    assert sha(f)==info['donor_digest']==PRIVATE[part] and sha(k)==info['annotation_digest']
    tags=rows(k);source=rows(f);g=panel()
    assert len(source)==len(tags)==info['forms']==(120 if part=='natural' else 92)
    assert all(set(z)=={'id','word','audio','ref','a','b'} and z['ref'][z['a']:z['b']]==z['word'] for z in source)
    assert {z['id']:z['word'] for z in source}=={z['id']:z['word'] for z in tags}
    assert len({z['pcm'] for z in tags})==len(tags) and not {z['pcm'] for z in tags}&{z['pcm'] for z in g}
    m=access(g,tags,slices(g))
    assert int(m.y.sum())==(64 if part=='natural' else 53)
    assert not any(a in b for a in m.words for b in m.words if a!=b)
    for tag,c in cells(m):
        if tag in ('all','long','strict','clear'):
            checks=info['coverage']['all'][tag]
            assert int(c.y.sum())==checks['events'] and int(c.r.sum())==checks['rows']
    return g,m
class SafeParser(argparse.ArgumentParser):
    def error(self,message):raise ValueError('invalid CLI')
def inputs(supplied,expected,kind):
    values={};cuts={}
    for line in supplied:
        k,v=line.split('=',1)
        assert k in expected and k not in values
        if kind=='sound':
            threshold,v=v.split(',',1)
            cuts[k]=None if threshold=='none' else float(threshold)
            if cuts[k] is not None:assert math.isfinite(cuts[k])
        p=Path(v)
        assert p.is_file() and p.resolve().is_relative_to(Path('R08/formal').resolve())
        assert p.suffix==('.npz' if kind=='sound' else '.jsonl')
        assert not any(part.lower() in ('test','reserve','panel','private') for part in p.resolve().relative_to(Path('R08').resolve()).parts)
        values[k]=p
    assert set(values)==set(expected)
    return values,cuts
def main():
    p=SafeParser()
    p.add_argument('bank',choices=tuple(BANKS))
    p.add_argument('--seal',required=True)
    p.add_argument('--text',nargs='+',required=True)
    p.add_argument('--sound',nargs='+',required=True)
    a=p.parse_args()
    host();verify(a.seal)
    g,m=checkpanel(a.bank)
    files,_=inputs(a.text,MODELS,'text')
    scores,cuts=inputs(a.sound,ACOUSTIC,'sound')
    def stamps():
        return dict(asr={k:sha(files[k]) for k in MODELS},acoustic={k:sha(scores[k]) for k in ACOUSTIC})
    before=stamps()
    models={k:text_pipeline(g,m,files[k],k) for k in MODELS}
    sound={k:acoustic_pipeline(m,scores[k],cuts[k]) for k in ACOUSTIC}
    result=evaluate(m,models,sound)
    assert before==stamps()
    contents=dict(seal=a.seal,plan=BASEPLAN,forms=m.m,segments=m.n,inputs=before,thresholds=cuts,
        performance={k:v.performance for k,v in models.items()},alignment={k:v.alignment for k,v in sound.items()},results=result)
    public(N/(a.bank+'_score.json'),contents)
if __name__=='__main__':
    try:main()
    except Exception as e:fail(e)
