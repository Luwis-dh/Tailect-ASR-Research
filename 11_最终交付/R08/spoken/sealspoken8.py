"""Read-only checks of existing inputs plus an exclusive, reproducible local seal.
Execution never opens any actual model output. No calls or test data."""
from assess8 import *

FILES=('inventory8.py','recheck8.py','sources8.py','pack8.py','assess8.py','sealspoken8.py',
       'protocol.md','spoken.inputs.jsonl','spoken.gold.private.jsonl','signal.json',
       'wave_exclude.private.json','sources.json','spoken.json','controls.json')
PIN={'protocol.md':'eb5e3f51b53d23876eae09b9ec29f2d21e73cd6a292d1f80f606cf43840fc88b',
    'assess8.py':'137fa209ce70b15a5b6ab9a2c3e98b28e5944dc58201b69bdddfd10e9eb5ade1',
    'pack8.py':'0030ed7da51392d541d825bea0a793c38af2a9d3140c968ca05d7c9f6fde765f',
    'spoken.inputs.jsonl':'765ddb8e2e6fb770b196d79c13cc937a286ed62977b415ce7f95d2f04c7e1571',
    'spoken.gold.private.jsonl':'62faad747c7baa57590f9ecc93fc603e030c5c19ac21d84fabf93f9196394a04',
    'spoken.json':'8852f74a0ddafa17cbf262ae7334207e474efc8e8df5eedfe36034ef439f667e',
    'controls.json':'eea6d4ea78cfa480623d46f1ce7e6ead776303570b1fc14f68eab20f1c295455'}
def freeze():
    os.umask(0o077)
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert all(sha(SELF/f)==d for f,d in PIN.items())
    obj,gold,wb,frame,groups=index()
    assert len(wb)==53 and len(gold)==451 and len(groups['bank_absent'])==434
    assert len(groups['strict5'])==396 and len(groups['strict4'])==257 and len(groups['strict3'])==116
    assert not any(wb&v['allowed'] for v in frame)
    assert controls()==json.loads((SELF/'controls.json').read_text())
    paths={SELF/f for f in FILES}
    paths.update([C,D/'core.refs.jsonl',D/'seal8.sha256',D/'block197.sha256',D/'blockwide361.sha256',
        D/'eligible.private.ids',Path('R06/solo.json'),Path('R05/panel/banned.txt')])
    for mod in list(sys.modules.values()):
        src=getattr(mod,'__file__',None)
        if not src or not str(src).endswith('.py'):continue
        path=Path(src).resolve()
        if not path.is_relative_to(Path.cwd()):continue
        rel=path.relative_to(Path.cwd())
        if rel.parts[0] in ('R05','R06','R07','R08'):paths.add(rel)
    assert {D/'score8.py',D/'rules8.py',Path('R07/panel/score7.py'),Path('R06/panel/score.py')}<=paths
    b=''.join(sha(p)+'  '+str(p)+'\n' for p in sorted(paths)).encode('utf8')
    if LOCK.exists():assert LOCK.read_bytes()==b
    else:
        with LOCK.open('xb') as f:f.write(b)
    seal=integrity()
    out=dict(items=len(paths),seal=seal,input_sha=obj['input_sha'],samples=len(gold),bank_absent=len(groups['bank_absent']),
             script=sha(Path(__file__)),no_predictions=True)
    commit('seal.json',out)
    print(json.dumps(out,sort_keys=True,allow_nan=False))
if __name__=='__main__':
    try:freeze()
    except Exception as ex:
        print('ERROR',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)

