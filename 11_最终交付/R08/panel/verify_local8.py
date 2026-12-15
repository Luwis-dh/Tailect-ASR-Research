"""Verify the public local R08 panel subset without contacting the instance.
No third-party modules or model records. This is not a verification of remote-only files.
"""
from pathlib import Path,PurePosixPath
import hashlib,zipfile,json
ROOT=Path(__file__).resolve().parent
LOCKS={
 'seal8.sha256':('55c25bbf584e8268876d0b409f34c012946f88a68e90399342330a7e86e3da02',198,46),
 'seal_extra8.sha256':('143f1aa24f93cbb717938aebdafa5fa17c04d31472363ab179bceee8f217e11a',25,12),
 'seal_quality8.sha256':('c92fd673bf17d19d0439650756b746d0460c87e68dfd6a9caa0f086b5537d4a9',21,20),
 'seal_hear8.sha256':('6cd2a265a1a8b26caf02d8260948f810b32f5d65a0515b9b2f075cf24af0771d',17,15),
 'seal_wide8.sha256':('850a19a869806b48eeb8438d4f7bb892660e378b3c774cfa4b22b604e3c532f3',40,19)}
BUNDLES={
 'panel8-results.zip':'66bb1d9c863080ab59ad8addf8aad9b37c75a81b14117df3e578bc0ee2f680d2',
 'panel8-extra.zip':'84db9103fe5abcfd588e36c80b460ff41d4122ab7261a77e6c721e7274aea5f7',
 'panel8-quality.zip':'b8f99d50a278e1d4aa722a40a4130ab3b2f787525841021e4ddc7de9185fc691',
 'panel8-hear.zip':'86a2fd1b042c143cb436ee5e001cdb2b6151fa0275bb9097839d09cdae956d35',
 'panel8-wide.zip':'2c1a19e579b9540cdebc1f5a5d92df893e35307016b4859a3b95eb28c4d46bea'}
def need(ok,label):
    if not ok:raise RuntimeError('local data mismatch '+label)
def read(name):
    q=ROOT/name
    need(q.parent==ROOT and q.is_file() and not q.is_symlink(),name)
    return q.read_bytes()
def verify_file(name,digest):
    value=read(name)
    need(hashlib.sha256(value).hexdigest()==digest,name)
    return value
def main():
    used=set()
    for fn,(digest,n,local) in LOCKS.items():
        lines=verify_file(fn,digest).decode('ascii').splitlines()
        need(len(lines)==len(set(lines))==n,fn)
        ok=0
        for line in lines:
            d,path=line.split('  ',1);p=PurePosixPath(path)
            if p.parent!=PurePosixPath('R08/panel') or not (ROOT/p.name).is_file():continue
            verify_file(p.name,d)
            ok+=1;used.add(p.name)
        need(ok==local,fn)
        print('OK',fn,'local',ok,'manifest',n)
    need(len(used)==96,'file count')
    for fn,digest in BUNDLES.items():
        verify_file(fn,digest)
        with zipfile.ZipFile(ROOT/fn) as z:
            for name in z.namelist():
                need(PurePosixPath(name).name==name and z.read(name)==read(name),name)
                if name.endswith('.json'):json.loads(read(name))
        print('OK',fn)
    verify_file('capacity8.py','86e62bb9fb2322e704df86f61bb1eeff5436c873c0eb50ba039f7e345b395afc')
    print('PASS',len(used|set(LOCKS)|set(BUNDLES)|{'capacity8.py'}),'distinct local files')
if __name__=='__main__':main()
