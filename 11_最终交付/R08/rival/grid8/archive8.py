"""Allow-listed research summaries only. No weights, raw audio, private hypotheses or activations."""
from pathlib import Path
import sys,json,hashlib,zipfile,io,re
BASE=Path(__file__).resolve().parents[1]
GRID=BASE/'grid8'
PITCH=BASE/'pitch8'
ARCHIVE=GRID/'research8.zip'
def hash8(b):return hashlib.sha256(b).hexdigest()
def sha8(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def allowed():
    a=['grid8/'+x+'.json' for x in ('traces8','occlude.gridA-gridB','proxyproof8','timing.gridA.cpu','timing.gridA.cuda','timing.gridB.cpu','report.gridA-500.proxy','jury.gridA-500.patchA.proxy')]
    for model in ('gridA','gridB'):
        for p in ('cold','dev','old','proxy'):
            a.append('grid8/report.'+model+'.'+p+('.rev' if p=='proxy' else '')+'.json')
            for ref in ('patchA','manyA'):
                a.append('grid8/jury.'+model+'.'+ref+'.'+p+'.json')
        for tag in ('legacy','local','growth'):a.append('grid8/'+tag+'.'+model+'.json')
        a+=[f'grid8/{model}.log',f'grid8/{model}.eval.log',f'grid8/{model}.eval.rc']
    for n in ('traceB','locationA','locationA2','locationB','growthA','growthB','legacyA','legacyB','timeA_cpu','timeB_cpu','proofA','checkmute','quickA500','confEarly'):
        a+=[f'grid8/{n}.log',f'grid8/{n}.rc']
    a+=[f'pitch8/{n}.json' for n in ('signal8','data8','pair8','fit8','proxy8','context8')]
    for n in ('dataA','pairsA','fitA','proxyA','contextsA'):
        a+=[f'pitch8/{n}.log',f'pitch8/{n}.rc']
    return sorted(a)
def pack():
    assert BASE==Path('/root/autodl-tmp/tt_asr_R01/R08/rival')
    extra={f'logs/{n}.log':BASE.parent/'logs'/f'{n}.log' for n in ('gridtime1','occlude1')}
    files={p.relative_to(BASE).as_posix():p for folder in (PITCH,GRID) for p in folder.iterdir()
           if p.is_file() and p.suffix in {'.py','.sh','.npz','.pt','.log','.resume','.json','.rc'}}
    files.update(extra)
    for name in ('hearB','patchA','manyA'):
        files[f'models/{name}.pt']=BASE.parent/'models'/f'{name}.pt'
    for n in ('patch8','metatrain8','dialogue8','ear8','cropset8','gauges8','crop8','inspectmeta8','native8','proxy8','tapes8','listener8'):
        files['core/'+n+'.py']=BASE.parent/'core'/(n+'.py')
    for k,p in files.items():
        if p.is_symlink():
            assert k in ('grid8/gridA.log','grid8/gridB.log')
            assert p.resolve().parent==BASE.parent/'logs'
    manifest={n:sha8(p) for n,p in sorted(files.items())}
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as z:
        for n in allowed()+sorted(extra):
            p=files[n];b=p.read_bytes()
            if n.endswith('.json'):json.loads(b)
            assert not re.search(rb'(?i)private_key|/root/.ssh|/magic/|/home/|BEGIN RSA|password=|[.](wav|flac)(?![A-Za-z])',b),n
            z.writestr(zipfile.ZipInfo(n),b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
        z.writestr(zipfile.ZipInfo('manifest.json'),(json.dumps(manifest,sort_keys=True,indent=1)+'\n').encode(),compress_type=zipfile.ZIP_DEFLATED)
    blob=out.getvalue()
    if ARCHIVE.exists():assert ARCHIVE.read_bytes()==blob
    else:
        with ARCHIVE.open('xb') as f:f.write(blob)
    print('[DONE]',ARCHIVE.name,len(blob),hash8(blob),len(manifest),len(allowed())+3)
def check():
    with zipfile.ZipFile(ARCHIVE) as z:
        assert sorted(z.namelist())==sorted(allowed()+['logs/gridtime1.log','logs/occlude1.log','manifest.json'])
        manifest=json.loads(z.read('manifest.json'));summary={}
        for n in z.namelist():
            if n=='manifest.json':continue
            assert hash8(z.read(n))==manifest[n],n
            if n.endswith('.json'):summary[n]=json.loads(z.read(n))
            if n.endswith('.rc'):assert int(z.read(n))==(1 if n.endswith('/locationA.rc') else 0),n
        for n,h in manifest.items():
            if n.endswith(('.py','.sh')) and not n.startswith('core/'):
                assert sha8(BASE/n)==h,n
        assert sha8(GRID/'traces8.json')==manifest['grid8/traces8.json']
        return summary,manifest
if __name__=='__main__':
    if sys.argv[1:]==['pack']:pack()
    else:
        s,m=check()
        print('Records',len(s),'signatures',len(m))
