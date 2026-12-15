"""Stage-one seal on the independent CPU audits. Transfer eight aggregate tables only."""
from carchive8 import *
SMALL=HERE/'growth8.zip'
TABLES=tuple(x+'.json' for x in ('scale8','expand8','tail8','tail-rule','prefix8','polarity8','polarity-rule','exposure8'))
def available():
    return [n for n in files() if not n.startswith(('donor.grid','donorB.','donorC.','logs/redemo2.'))]
def pack_now():
    root=HERE.parents[1]
    assert HERE==Path('/root/autodl-tmp/tt_asr_R01/R08/rival/gridc')
    allow={'.py','.sh','.json','.log','.rc','.pt','.npz','.resume'}
    selection={p.name:p for p in HERE.iterdir() if p.suffix in allow and p.is_file()
               and not p.name.startswith(('donor.grid','donorB.','donorC.','donors.pt'))}
    selection.update({'logs/'+p+'.log':root/'logs'/(p+'.log') for p in GPU if p!='redemo2'})
    selection['grid8/gridB.pt']=B/'gridB.pt';selection['models/hearB.pt']=root/'models/hearB.pt'
    for name in NAMES:
        for p in ('cold','proxy'):
            k=f'scores.{name}.{p}.npz'
            if name=='gridB':selection['grid8/'+k]=B/k
    assert set(available())<=set(selection)
    assert not any(q.is_symlink() for q in selection.values())
    hashes={k:sha(p) for k,p in sorted(selection.items())}
    for name in available():
        data=selection[name].read_bytes()
        if name.endswith('.rc'):assert int(data)==(1 if name[:-3] in FAILED else 0)
        if name.endswith('.json'):json.loads(data)
    raw=io.BytesIO()
    with zipfile.ZipFile(raw,'w') as z:
        for n in TABLES:
            data=selection[n].read_bytes()
            assert not re.search(rb'(?i)private_key|/root/.ssh|/magic/|/home/|BEGIN RSA|password=|[.](wav|flac|mp3)(?![A-Za-z])|/validation/|/train/',data)
            z.writestr(zipfile.ZipInfo(n),data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
        z.writestr(zipfile.ZipInfo('signatures.json'),(json.dumps(hashes,indent=1,sort_keys=True)+'\n').encode(),compress_type=zipfile.ZIP_DEFLATED)
    if SMALL.exists():assert SMALL.read_bytes()==raw.getvalue()
    else:
        with SMALL.open('xb') as f:f.write(raw.getvalue())
    print('[CPU SEAL]',sha(SMALL),SMALL.stat().st_size,len(hashes),len(available()))
def read():
    assert __debug__
    with zipfile.ZipFile(SMALL) as z:
        assert sorted(z.namelist())==sorted(list(TABLES)+['signatures.json'])
        sig=json.loads(z.read('signatures.json'));tables={}
        for n in TABLES:
            data=z.read(n)
            assert hashlib.sha256(data).hexdigest()==sig[n]
            tables[n[:-5]]=json.loads(data)
    for n,h in sig.items():
        if n.endswith(('.py','.sh')):assert sha(HERE/n)==h,n
    assert set(available())<=set(sig)
    assert sig['design8.json']=='ef849e365adede67aefca7dfc6da5b2cd9eb3044352e6e274198730f50f6a919'
    assert sig['donors.plan.json']=='98b3c89a4bdcc17199cfe33dc5e4145473723cfea61cc3c9fc48d9a790f5579a'
    assert sig['gridC.pt']=='e8261aaeb2cddfcbad7ae8b56ca874ecbe3ac2970cae942dfb93eabad73481bd'
    assert sig['grid8/gridB.pt']=='7524cf61df00c7accee6ef88a4ee50d9397a05fe191280a5bf2ea7c9c75a65dc'
    return tables,sig
if __name__=='__main__':
    if sys.argv[1:]==['pack']:pack_now()
    else:
        t,s=read();print('PASS',sha(SMALL),len(t),len(s))
