"""Freeze the independently derived sensitivity protocol. Do not read model outputs."""
from side8 import *
import io,contextlib,zipfile
from group8 import commit
def validate_sources():
    import reread8,variants8
    quiet=io.StringIO()
    with contextlib.redirect_stdout(quiet):
        reread8.review()
        variants8.main8()
    body,forms=quiet.getvalue().strip().splitlines()
    assert body.startswith('[ADAPT8] ') and forms.startswith('[SENSITIVITY] ')
    saved=json.load(open(ROOT8/'reread8.json'))
    wave=saved.pop('wave')
    assert wave==dict(duration_diff=0,frames=4564803016,records=55801,sha_difference=0)
    assert json.loads(body.split(' ',1)[1])==saved
    assert json.loads(forms.split(' ',1)[1])==json.load(open(ROOT8/'variants8.json'))
def seal():
    verify(False)
    assert sha(ROOT8/'strata8.json')=='98d13467494c083c170c6b204f4c4694a3bd0e2e412b2da3fc17a3c8652209d2'
    assert sha(ROOT8/'power8.json')=='4f1dbc09ab457326870b8268fd6248a361940e6e766606a851a1fc96040105b3'
    validate_sources()
    sources='reread8.py variants8.py strata8.py power8.py side8.py seal_extra8.py protocol_extra8.md'.split()
    final='strata8.private.json strata8.json power8.json reread8.json variants8.json seal8.sha256'.split()
    other='adapt.py R08/core/cleantrain8.py R08/core/native8.py R08/core/practice8.py R08/sets/cleantrain.ids R08/sets/cleandev.ids R08/sets/practice.jsonl R08/sets/source.jsonl R06/panel/dev.gold.jsonl R07/panel/cold.refs.jsonl R07/panel/coldold.refs.jsonl runs/R02_audit/train.ids'.split()
    files=[ROOT8/f for f in sources+final]+[Path(f) for f in other]
    payload=''.join(sha(f)+'  '+str(f)+'\n' for f in sorted(files))
    receipt=commit('seal_extra8.sha256',payload.encode())
    verify()
    print('[LOCKED]',len(files),receipt)
    members=['seal_extra8.sha256','strata8.json','power8.json','reread8.json','variants8.json']
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(members):
            data=(ROOT8/name).read_bytes()
            if name.endswith('.json'):
                assert not re.search(r'[\u4e00-\u9fff]|\.wav|/root/|"(id|audio|word|text|ref|actor|pcm|path)"\s*:\s*"',data.decode())
            archive.writestr(zipfile.ZipInfo(name,date_time=(2026,12,15,0,0,0)),data,compress_type=zipfile.ZIP_DEFLATED)
    print('[BUNDLE]',len(members),len(mem.getvalue()),commit('panel8-extra.zip',mem.getvalue()))
if __name__=='__main__':
    try:seal()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
