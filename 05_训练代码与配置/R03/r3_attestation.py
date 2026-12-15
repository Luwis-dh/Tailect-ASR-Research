"""Commit the exact blind review bytes and one hash per audio alias. Never emits the notes."""
if not __debug__:raise RuntimeError('checks required')
import json,hashlib,sys,re
from pathlib import Path as P
home=P(__file__).resolve().parents[2]
def read(f):
    assert not f.is_symlink()
    return json.loads(f.read_bytes())
def sha(x):return hashlib.sha256(x).hexdigest()
def make(scope,event):
    assert scope in ('lock','dev2') and event in ('observation','judgments')
    d=home/'06_实验记录'/'R03'/('blind_'+scope)
    draw=read(d/'draw.json')
    assert draw['scope']==scope and re.fullmatch('[a-f0-9]{64}',draw['freeze'])
    k='draw' if event=='observation' else 'blinded'
    notes=d/(event+'_local.json')
    a=read(notes)
    assert set(a)=={x['alias']for x in draw['cards']} and len(a)==len(draw['cards'])
    if event=='observation':
        assert not (d/'blinded.json').exists()
    else:
        assert read(d/'blinded.json')['observation']==sha((d/('R03_'+scope+'_observation.json')).read_bytes())
        assert set(read(d/'blinded.json')['comparison'])==set(a) and not (d/'reveal.json').exists()
    assert all(isinstance(z,(dict,str)) and z for z in a.values())
    x=dict(scope=scope,event=event,freeze=draw['freeze'],local_file_sha256=sha(notes.read_bytes()),
           records={i:sha(json.dumps(z,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False).encode())for i,z in a.items()})
    x[k]=sha((d/(k+'.json')).read_bytes())
    return x
if __name__=='__main__':print(json.dumps(make(*sys.argv[1:]),ensure_ascii=False,sort_keys=True))
