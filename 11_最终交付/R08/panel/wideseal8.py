"""Keep the wide test independent from all prior manifests. No private enrollment key or media exported."""
from widemetrics8 import *
from group8 import commit
import zipfile
def freeze():
    assert sha(ROOT8/'seal8.sha256')=='55c25bbf584e8268876d0b409f34c012946f88a68e90399342330a7e86e3da02'
    assert sha(ROOT8/'seal_extra8.sha256')=='143f1aa24f93cbb717938aebdafa5fa17c04d31472363ab179bceee8f217e11a'
    public={'wide8.json':'fff53d13bc5fb1dd59eeaec52883bdb0f5d8b401f4f5d5d3fa2a58f67467fab5',
        'wideaudit8.json':'72c4a85fe733ecc7f260522cb1eee99573551044c425e7a96854054e18da5ad6',
        'widecheck8.json':'b0a7120b8e639cd6d17d88fca40fceb9d7ed4f6beb4a15f4f484a91a7e2a7900',
        'widesignal8.json':'574a82ed49515090d84c1aebde2be9748df3719891084b6d3d671555eaa7f39a'}
    assert all(sha(ROOT8/k)==v for k,v in public.items())
    crop=ROOT8.parent/'core';items=[]
    for part in FOLDS:
        for row in rows(crop/(part+'.refs.jsonl')):
            p=Path(row['audio']).absolute().relative_to(Path.cwd())
            assert p.parent==Path('R08/wide') and re.fullmatch('[a-f0-9]{24}[.]wav',p.name)
            items.append(p)
    assert len(set(items))==len(items)==361
    commit('widecuts.sha256',''.join(sha(p)+'  '+str(p)+'\n' for p in sorted(items)).encode())
    for name in ('seal8.sha256','seal_extra8.sha256','wideaudio.sha256','widecuts.sha256'):
        seal8(ROOT8/name)
    deps='seal8.sha256 seal_extra8.sha256 wideaudio.sha256 widecuts.sha256 widelex8.bin wide.private.bin wideplan.private.json widelabels.private.json wideflags.private.json blockwide361.sha256 protocol_wide8.md'.split()
    src='widepool8.py wideplan8.py widesignal8.py widepublish8.py wideaudit8.py wideseg8.py widecheck8.py widemetrics8.py widescore8.py wideseal8.py blockwide8.py'.split()
    files=[ROOT8/x for x in deps+src+list(public)]+[crop/'widecrop8.py',ROOT8.parent/'models'/'hearA.pt']
    for p in FOLDS:
        files.extend(ROOT8/(p+'.'+t+'.jsonl') for t in ('source','inputs','evidence.private','gold.private'))
        files.extend(crop/(p+'.'+t+'.jsonl') for t in ('audit','refs'))
    assert len(set(files))==len(files)
    manifest=''.join(sha(p)+'  '+str(p)+'\n' for p in sorted(files)).encode()
    print('[LOCKED]',len(files),commit('seal_wide8.sha256',manifest))
    seal8(ROOT8/'seal_wide8.sha256')
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for k in sorted(list(public)+['seal_wide8.sha256']):
            data=(ROOT8/k).read_bytes()
            if k.endswith('.json'):
                assert not re.search(r'[\u4e00-\u9fff]|\.wav|/root/|"(id|audio|word|text|ref|actor|pcm|path)"\s*:\s*"',data.decode())
            archive.writestr(zipfile.ZipInfo(k,date_time=(2026,12,15,0,0,0)),data,compress_type=zipfile.ZIP_DEFLATED)
    print('[BUNDLE]',len(mem.getvalue()),commit('panel8-wide.zip',mem.getvalue()))
if __name__=='__main__':
    try:freeze()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
