"""A separate read-only comparison copy of V5.1 for the new inference path. No weight adaptation."""
import socket,os,sys,shutil,hashlib,json,ast,subprocess
from pathlib import Path as P
ROOT=P('/root/autodl-tmp')
APP=ROOT/'Tiantai_ASR_R03'
G=APP/'guard51'
OLD=ROOT/'Tailect_v5.1'
FREEZE=P('state/R03_frozen.json')
LOCK='119a5a9365c1062409c2e04d2d976e58ceff6f09173758abaf16560c7be6ca8f'
STAGE=APP/'.guard51_prepare'
def digest(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest():
    assert __debug__ and P.cwd()==ROOT/'tt_asr_R01' and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
    assert (APP/'.R03').read_text()=='R03 runtime' and not (APP/'SHA256SUMS').exists()
    assert all(p.resolve()==p for p in [G,APP,OLD,STAGE])
    assert digest(FREEZE)==LOCK
    fr=json.loads(FREEZE.read_bytes())
    control=fr['manifest']['vcontrol']['model']
    bas=fr['manifest']['v51']['model']['model']['weights']
    assert control['model']==dict(weights=bas,same_pipeline=True)
    expected={k:v for k,v in bas.items() if k!='trainer_state.json'}
    assert set(expected)==set('config.json added_tokens.json chat_template.json generation_config.json merges.txt model.safetensors preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json'.split())
    scripts={n:digest(APP/n) for n in ('transcribe.py','session.py','r3_stream.py','r3_reviewengine.py','engine.py','policy.json')}
    assert all(scripts[n]==control['scripts'][n] for n in scripts if n not in ('transcribe.py','session.py'))
    nodes=ast.parse(P('r3_export6.py').read_text()).body
    pins=next(ast.literal_eval(n.value)for n in nodes if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='files')
    assert all(pins[k]==v for k,v in scripts.items())
    launcher="""#!/usr/bin/env bash
set -eo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$D:$D/.." PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 PYTHONIOENCODING=UTF-8
umask 077
PY="$D/../runtime/bin/python"
if [[ ! -x "$PY" ]]; then PY=python; fi
test -f "$D/model/model.safetensors"
test -f "$D/engine.py"
ENTRY=transcribe.py
if [[ "$1" == --session ]]; then ENTRY=session.py; shift; fi
exec "$PY" -B -u "$D/$ENTRY" "$@"
""".encode()
    info=dict(system='R03_guard51',control='vcontrol',weights='Tailect_v5.1',trained=False,
        freeze=LOCK,identity=fr['all_models']['vcontrol'],model=expected,
        script={**scripts,'run.sh':hashlib.sha256(launcher).hexdigest()},builder=digest(__file__))
    return info,launcher
def assemble():
    info,launch=manifest()
    os.umask(0o077)
    target=G if G.exists()else STAGE
    assert not G.exists() or not STAGE.exists()
    if not target.exists():
        assert shutil.disk_usage(APP).free > (15 if not (APP/'model').exists() else 12)*1024**3
        target.mkdir()
    (target/'model').mkdir(exist_ok=True)
    def put(f,h,orig=None,raw=None):
        assert f.resolve()==f
        if not f.exists():
            tmp=f.with_name(f.name+'.creating')
            if orig:
                assert orig.is_file() and orig.resolve()==orig
                if not tmp.exists():
                    with orig.open('rb')as a,tmp.open('xb')as b:shutil.copyfileobj(a,b,length=4*1024**2)
            else:
                if not tmp.exists():
                    with tmp.open('xb')as b:b.write(raw)
            assert digest(tmp)==h
            os.link(tmp,f);tmp.unlink()
        assert digest(f)==h
        if orig:assert not f.samefile(orig)
    for name,h in info['model'].items():put(target/'model'/name,h,OLD/name)
    for name,h in info['script'].items():
        if name=='run.sh':put(target/name,h,raw=launch)
        else:put(target/name,h,APP/name)
    (target/'run.sh').chmod(0o700)
    r=json.dumps(info,sort_keys=True,indent=2).encode()
    put(target/'MODEL.json',hashlib.sha256(r).hexdigest(),raw=r)
    assert {f.name for f in (target/'model').iterdir()}==set(info['model'])
    assert {f.name for f in target.iterdir()}==set(info['script'])|{'model','MODEL.json'}
    if target==STAGE:target.rename(G)
    env=dict(PATH=os.environ['PATH'],PYTHONPATH=str(G)+':'+str(APP),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUDA_VISIBLE_DEVICES='')
    subprocess.run([str(APP/'runtime/bin/python'),'-B','-c',"""import r3_stream,engine,transcribe,session
from pathlib import Path
assert engine.HERE==Path.cwd()
for mod in (r3_stream,engine,transcribe,session):assert Path(mod.__file__).parent==Path.cwd()
assert (engine.HERE/'model/model.safetensors').is_file()
"""],check=True,cwd=G,env=env,timeout=50)
    print('[GUARD51 verified]',len(info['model']),digest(G/'MODEL.json'),shutil.disk_usage(APP).free)
if __name__=='__main__':assemble()
