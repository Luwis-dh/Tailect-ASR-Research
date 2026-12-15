"""Restricted R08 playback pack. Select only the five authorized, already-open, non-phone examples."""
from pathlib import Path
import hashlib, io, json, zipfile
import soundfile as sf

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/'R07'
IDS=('ucda6fd2ec91bd03f071c','ub310074300b65c012a42','ub8e236263fd1f3506160','u33bc5a41cddb00d2da56','uf0b91852e2fbdb927273')
FILES=('Pomelo1.wav','Pomelo2.wav','Pomelo3.wav','Pomelo4.wav','Oil1.wav')
def sha(x): return hashlib.sha256(x).hexdigest()
def pcm(data):
    x,s=sf.read(io.BytesIO(data),dtype='float32',always_2d=True)
    assert s==16000 and x.shape[1]==1
    return sha(str((s,x.shape)).encode()+x.tobytes()),len(x)/s
def verify_pack(p):
    manifest=json.loads((HERE/'cases8.json').read_text('utf8'))
    assert sha(p.read_bytes())==manifest['zip_sha256']
    with zipfile.ZipFile(p) as z:
        assert z.namelist()==list(FILES)
        for i,f,meta in zip(IDS,FILES,manifest['items'],strict=True):
            blob=z.read(f)
            assert meta['id']==i and meta['file']==f and sha(blob)==meta['sha256'] and pcm(blob)[0]==meta['pcm']
def pack():
    def data(p):return {r['id']:r for r in map(json.loads,p.read_text('utf8').splitlines())}
    panel=OLD/'panel'
    for f,h in json.loads((panel/'cold.json').read_text('utf8'))['files'].items():
        assert sha((panel/f).read_bytes())==h
    sources,gold=data(panel/'cold.inputs.jsonl'),data(panel/'cold.gold.jsonl')
    assert {i for i,g in gold.items() if '柚子' in g['positive'] or '油' in g['ref']}==set(IDS)
    out=[]
    tmp=io.BytesIO()
    with zipfile.ZipFile(tmp,'w') as z:
        for i,f in zip(IDS,FILES,strict=True):
            g=gold[i]
            assert g['source']=='magic' and g['known'] and g['origin'].startswith('train-')
            blob=Path(sources[i]['audio']).read_bytes()
            digest,secs=pcm(blob)
            assert digest==g['pcm'] and abs(secs-g['sec'])<.001
            item={'file':f,'id':i,'origin':g['origin'],'source':g['source'],'voice_group':g['group'],'seen_learn':g['seen_learn'],'sha256':sha(blob),'pcm':digest,'sec':secs}
            out.append(item)
            z.writestr(zipfile.ZipInfo(f),blob)
    zpath=HERE/'cases8.private.zip'
    index=dict(zip_sha256=sha(tmp.getvalue()),source='R07/panel/cold',license='authorized private review only',items=out,total_sec=round(sum(x['sec'] for x in out),3))
    for p,content in [(HERE/'cases8.json',(json.dumps(index,ensure_ascii=False,indent=2)+'\n').encode()),(zpath,tmp.getvalue())]:
        if p.exists(): assert p.read_bytes()==content
        else:
            with p.open('xb') as out:out.write(content)
    verify_pack(zpath)
    print('[DONE]',index['zip_sha256'],index['total_sec'])
def extract():
    import os
    folder=Path(os.environ['LOCALAPPDATA'])/'Tailect/R08/实测原声'
    p=folder/'cases8.private.zip'
    verify_pack(p)
    with zipfile.ZipFile(p) as z:
        for f in FILES:
            a=z.read(f)
            path=folder/f
            if path.exists(): assert path.read_bytes()==a
            else:
                with path.open('xb') as out:out.write(a)
            assert path.read_bytes()==a
    print('[DONE]',len(FILES))
if __name__=='__main__':
    import sys
    {'pack':pack,'extract':extract}[sys.argv[1]]()
