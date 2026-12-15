"""Export a fixed allowlist of redacted aggregates and immutable digests only."""
from seal8 import *
import io,zipfile
def validate(o):
    if isinstance(o,list):
        for el in o:validate(el)
    elif isinstance(o,dict):
        for key,v in o.items():
            assert key not in {'id','word','speaker','rawid','actor','name','audio','ref','path','hyp','text','filename','record','origin','pcm','utterance','transcript','token','password'}
            assert not key.startswith('/') and not key.endswith('.wav')
            validate(v)
    elif isinstance(o,str):
        assert not o.startswith('/') and '.wav' not in o.lower() and not re.search(r'[\u4e00-\u9fff]',o)
def pack():
    seal=ROOT8/'seal8.sha256';seal8(seal)
    members={'seal8.sha256':seal.read_bytes()}
    for stem in SMALL:
        name=stem+'.json';blob=(ROOT8/name).read_bytes()
        data=json.loads(blob)
        if stem=='audit8':
            assert data.pop('text')==dict(near80=0,contain6=0,within_near=0)
        validate(data)
        members[name]=blob
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,b in sorted(members.items()):z.writestr(zipfile.ZipInfo(name,date_time=(2026,12,15,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED)
    print('[BUNDLE]',len(members),len(mem.getvalue()),commit('panel8-results.zip',mem.getvalue()))
if __name__=='__main__':
    try:pack()
    except Exception as e:
        print('[ERROR]',type(e).__name__,[v.lineno for v in traceback.extract_tb(e.__traceback__)])
        raise SystemExit(1)
