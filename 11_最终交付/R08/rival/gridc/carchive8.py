"""Portable aggregate results only. Read the explicit file list; never copy weights or activations."""
from pathlib import Path
import re,json,zipfile,hashlib,sys,io
HERE=Path(__file__).resolve().parent
B=HERE.parent/'grid8'
ZIP=HERE/'checks8.zip'
NAMES=('gridB','gridC')
PARTS=('proxy','cold','old','dev')
GPU=('hardGrid1','demoscope1','redemo1','redemo2')
FAILED={'donorInfo','donorSeal','dtwA','tailA'}
STEPS=('preA','shapeA','protocolA','baseA','stressB','wavChkA','cohortB','donorInfo2','donorSeal2',
       'checkRotation','scheduleC','shortcutB','dtwB','primaryC','shortcutC','stressC','cohortC',
       'resultC','waveB','waveC','donorB','donorC','scaleA','tailSeal','tailB','expandA','prefixA',
       'polaritySeal','polarityA','exposureA')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def keep():
    names=['cpre8.json','design8.json','donors.plan.json','sampling.json','dtw8.json','verdict8.json','scale8.json',
           'tail-rule.json','tail8.json','expand8.json','prefix8.json','polarity-rule.json','polarity8.json','exposure8.json']
    for n in NAMES:
        names.extend('checks.'+n+'.'+p+'.json' for p in PARTS)
        names.extend(tag+'.'+n+'.json' for tag in ('shortcut','cohort','stress','wave','donor'))
    return sorted(names)
def files():
    return sorted(keep()+[f'{n}.rc' for n in list(STEPS)+sorted(FAILED)]+[f'{n}.log' for n in STEPS]+
                  [f'logs/{k}.log' for k in GPU])
def pack():
    assert HERE==Path('/root/autodl-tmp/tt_asr_R01/R08/rival/gridc')
    root=HERE.parents[1]
    items={p.name:p for p in HERE.iterdir() if p.is_file() and p.suffix in {'.json','.pt','.npz','.resume','.py','.sh','.rc','.log'}}
    for p in GPU:items['logs/'+p+'.log']=root/'logs'/(p+'.log')
    for p in ('gridB.pt','gridnet8.py','gridscore8.py','gridjudge8.py','dialoggrid8.py','localproof8.py','strata8.npz',
              'scores.gridB.proxy.npz','scores.gridB.cold.npz','scores.gridB.dev.npz','scores.gridB.old.npz'):
        items['grid8/'+p]=B/p
    for p in ('detail8.py','results8.py','isolate8.py','cases8.py'):items['rival/'+p]=HERE.parent/p
    for p in ('dialogue8','crop8','cropset8','tapes8','proxy8','inspectmeta8','gauges8','native8','cache8','listener8'):
        items['core/'+p+'.py']=root/'core'/(p+'.py')
    items['models/hearB.pt']=root/'models/hearB.pt'
    assert all(p.is_file() and not p.is_symlink() for p in items.values())
    assert set(files())<=set(items)
    hashes={k:sha(v) for k,v in sorted(items.items())}
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for name in files():
            p=items[name]
            raw=p.read_bytes()
            if name.endswith('.json'):json.loads(raw)
            if name.startswith('logs/'):assert (b'[EXIT] 1' if name=='logs/redemo1.log' else b'[EXIT] 0') in raw,name
            if name.endswith('.rc'):assert int(raw)==(1 if name[:-3] in FAILED else 0)
            assert not re.search(rb'(?i)private_key|/root/.ssh|/magic/|/home/|BEGIN RSA|password=|[.](wav|flac|mp3)(?![A-Za-z])|/validation/|/train/',raw),name
            z.writestr(zipfile.ZipInfo(name),raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
        z.writestr(zipfile.ZipInfo('signatures.json'),(json.dumps(hashes,indent=1,sort_keys=True)+'\n').encode(),compress_type=zipfile.ZIP_DEFLATED)
    raw=buf.getvalue()
    if ZIP.exists():assert ZIP.read_bytes()==raw
    else:
        with ZIP.open('xb') as f:f.write(raw)
    print('[DONE]',sha(ZIP),len(raw),len(hashes),len(files()),len(keep()))
def verify():
    assert __debug__
    with zipfile.ZipFile(ZIP) as z:
        assert sorted(z.namelist())==sorted(files()+['signatures.json'])
        sig=json.loads(z.read('signatures.json'))
        rows={}
        for n in files():
            raw=z.read(n)
            assert hashlib.sha256(raw).hexdigest()==sig[n],n
            if n.endswith('.rc'):assert int(raw)==(1 if n[:-3] in FAILED else 0)
            if n.endswith('.json'):rows[n]=json.loads(raw)
            if n.startswith('logs/'):assert (b'[EXIT] 1' if n=='logs/redemo1.log' else b'[EXIT] 0') in raw,n
        for n,h in sig.items():
            if not n.endswith(('.py','.sh')):continue
            if n.startswith('core/'):continue
            if n.startswith('rival/'):p=HERE.parent/n.split('/')[1]
            elif n.startswith('grid8/'):p=B/n.split('/')[1]
            else:p=HERE/n
            assert sha(p)==h,n
        assert sig['design8.json']=='ef849e365adede67aefca7dfc6da5b2cd9eb3044352e6e274198730f50f6a919'
        assert sig['donors.plan.json']=='98b3c89a4bdcc17199cfe33dc5e4145473723cfea61cc3c9fc48d9a790f5579a'
        assert sig['gridC.pt']=='e8261aaeb2cddfcbad7ae8b56ca874ecbe3ac2970cae942dfb93eabad73481bd'
        assert sig['grid8/gridB.pt']=='7524cf61df00c7accee6ef88a4ee50d9397a05fe191280a5bf2ea7c9c75a65dc'
    return rows,sig
if __name__=='__main__':
    if sys.argv[1:]==['pack']:pack()
    else:
        z,s=verify()
        print('Verified',len(z),'summaries;',len(s),'recorded checksums')
