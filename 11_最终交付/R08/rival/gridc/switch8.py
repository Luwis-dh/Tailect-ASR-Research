"""Build the optional post-reveal page for the authorized Windows account.
No recordings, sample values or transcripts are stored in a public bundle.
"""
from pathlib import Path
import io,os,json,base64,hashlib,sys
import numpy as np
import soundfile as sf
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cases8 import IDS,FILES,pcm,sha
from listen8 import TIMES,D,PRIVATE
TARGET=D/'换示范实验.html'
SOURCE='7524cf61df00c7accee6ef88a4ee50d9397a05fe191280a5bf2ea7c9c75a65dc'
SOURCE_PLAN='98b3c89a4bdcc17199cfe33dc5e4145473723cfea61cc3c9fc48d9a790f5579a'
WORDS=['W10']+[k[:-4] for k in FILES]
def audio_rows():
    manifest=json.loads((HERE.parent/'cases8.json').read_text('utf8'))['items']
    wave={'W10':(PRIVATE/'R04/语保六条/W10.wav').read_bytes()}
    assert pcm(wave['W10'])[0]=='2cc24fdeeefad9b269f2175f646b5a318ba25222bfea192d1ac968cf28facb59'
    for uid,f,z in zip(IDS,FILES,manifest,strict=True):
        b=(D/f).read_bytes()
        assert uid==z['id'] and f==z['file'] and sha(b)==z['sha256'] and pcm(b)[0]==z['pcm']
        wave[f[:-4]]=b
    out=[]
    for k in WORDS:
        y,fs=sf.read(io.BytesIO(wave[k]),dtype='float32')
        assert fs==16000 and y.ndim==1
        levels=np.array([np.quantile(np.abs(v),.98) for v in np.array_split(y,290)])
        amp=(np.clip(levels/np.quantile(levels,.985),0.,1.)**.65*100).round().astype(int)
        if k=='W10':
            a=np.sqrt(np.mean(np.pad(y,(0,-len(y)%320)).reshape(-1,320)**2,1))
            ix=np.flatnonzero(a>max(a.max()*.07,.0005))
            span=[max(0,ix[0]*320-640)/fs,min(len(y),ix[-1]*320+960)/fs]
            assert np.allclose(span,[1.74,2.52])
        else:span=TIMES[k]
        out.append(dict(name=k,duration=len(y)/fs,span=span,bars=amp.tolist(),
                        wave=base64.b64encode(wave[k]).decode('ascii')))
    return out
def matrices():
    from carchive8 import verify
    summaries,_=verify()
    curves={}
    for version in ('gridB','gridC'):
        item=summaries['donor.'+version+'.json']
        assert item['registered']==SOURCE_PLAN
        if version=='gridB':assert item['model']==SOURCE
        row=item['pomelo']
        assert set(row)==set(WORDS+['auto'+str(i) for i in range(1,5)])
        for case in row.values():
            assert set(case['cases'])==set(WORDS[1:])
            for k,x in case['cases'].items():
                assert x['relation'] in ('unknown','self','transfer','overlap')
                assert 0<x['rank']<=74 and 0<=x['peak']<=12
        for j,k in enumerate(WORDS[1:]):
            assert np.allclose(row[k]['interval'],TIMES[k])
            assert row[k]['cases'][k]['relation']=='self'
            if j<4:assert row['auto'+str(j+1)]['cases'][k]['relation']=='self'
        curves[version]=row
    assert [curves['gridB']['W10']['cases'][k]['rank'] for k in WORDS[1:5]]==[13,42,44,18]
    for name,curveset in curves.items():
        witness=curveset['Pomelo2']['cases']
        assert all(witness[w]['rank']==1 and witness[w]['at_target'] and not witness[w]['above'] and witness[w]['relation']=='transfer' for w in ('Pomelo4','Oil1'))
        assert witness['Oil1']['logit']>witness['Pomelo4']['logit']
    wrong=curves['gridC']['auto4']['cases']['Pomelo2']
    assert wrong['rank']==1 and not wrong['at_target'] and abs(wrong['peak']-3.077)<.001
    return curves
def render(rows,curves):
    payload=json.dumps(dict(audio=rows,results=curves),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    src=(HERE/'switch8.template.html').read_text('utf8')
    assert src.count('__INTERNAL__')==1
    return src.replace('__INTERNAL__',payload.replace('<',r'\u003c')).encode()
def build():
    if not __debug__:raise SystemExit('Use without -O')
    raw=render(audio_rows(),matrices())
    if TARGET.exists():
        if TARGET.read_bytes()!=raw:raise ValueError('Existing private file differs. Retain it and choose a new name.')
    else:
        with TARGET.open('xb') as f:f.write(raw)
    print('[BUILT]',sha(raw),len(raw))
if __name__=='__main__':build()
