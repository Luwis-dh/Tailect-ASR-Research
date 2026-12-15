"""Explicit allow-list for non-audio reproducibility records. Keep raw examples on instance."""
from pathlib import Path
import json,hashlib,zipfile,re,sys,io
HERE=Path(__file__).resolve().parent
SUMMARIES=('fit8 scan8 select8 metrics8 detail8 swap8 driftdemo8 driftstats8 frontend8 text8.lock textstats8 textaudit8 cases8').split()
RUNS=('fit8 fit8b scan8 metrics8 detail8 swap8 factor8a factor8b front8 text8a text8b isolate8').split()
RECORDS=sorted([s+'.json' for s in SUMMARIES]+[n+e for n in RUNS for e in ('.log','.rc')]+['textaudit8.log'])
SIG='remote8.sha256'
def hash8(data):return hashlib.sha256(data).hexdigest()
def pack():
    assert HERE==Path('/root/autodl-tmp/tt_asr_R01/R08/rival')
    paths=sorted(p for p in HERE.iterdir() if p.is_file() and p.suffix in {'.json','.pt','.py','.npz','.zip','.log','.rc'} and p.name!='evidence8.zip')
    assert all(re.fullmatch(r'[a-zA-Z0-9_.]+',p.name) and not p.is_symlink() for p in paths)
    sig=''.join(hash8(p.read_bytes())+'  '+p.name+'\n' for p in paths).encode()
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as z:
        for name in RECORDS+[SIG]:
            b=sig if name==SIG else (HERE/name).read_bytes()
            if name.endswith('.json'):json.loads(b)
            assert not re.search(rb'(?i)private_key|/root/.ssh|/magic/|/home/|BEGIN RSA|password=|[.](wav|flac)(?![A-Za-z])',b) or name=='cases8.json',name
            z.writestr(zipfile.ZipInfo(name),b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    f=HERE/'evidence8.zip';raw=out.getvalue()
    if f.exists():assert f.read_bytes()==raw
    else:
        with f.open('xb') as w:w.write(raw)
    print(f.name,len(raw),hash8(raw),len(paths),len(RECORDS))
def check():
    f=HERE/'evidence8.zip'
    with zipfile.ZipFile(f) as z:
        assert z.namelist()==RECORDS+[SIG]
        sig={line[66:]:line[:64] for line in z.read(SIG).decode().splitlines()}
        for n in RECORDS:
            b=z.read(n)
            assert hash8(b)==sig[n],n
            if n.endswith('.json'):json.loads(b)
        for n,d in sig.items():
            if n.endswith('.py') or n=='cases8.json':
                assert hash8((HERE/n).read_bytes())==d,n
        ret={n:json.loads(z.read(n+'.json')) for n in SUMMARIES}
        ret['signatures']=sig
        return ret
if __name__=='__main__':
    if sys.argv[1:]==['pack']:pack()
    else:
        z=check()
        print('Pass',len(RECORDS),'entries +',len(z['signatures']),'signatures')
