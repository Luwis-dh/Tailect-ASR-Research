"""Generate a separate, deterministic, pseudonymous, zero-hint residual panel.
No transcripts, grouping, feedback or scores in inputs. No raw audio copies.
"""
from sources8 import *
import traceback
import re
import json
import os
from pathlib import Path
assert sha(SELF/'recheck8.py')=='e1c948e7c8ae19f923683704988a0619d59f98c4f835aebe5d795b5087bd4bd5'
assert sha(SELF/'sources8.py')=='3aa474e59c5ba6c6baba64fb7f6ce01b118dcd2860865672eee4fd32fa6a49fa'
assert sha(SELF/'signal.json')=='1baf394fdd03d0c808b832f1af55270649de158e945cd1b76b6a9823f49f40f0'
assert sha(D/'score8.py')=='b8b16203f8a9e3d22a3e4d74c43f6bd1e0ce34af729b33c2f93117ad13ae0ba9'
assert sha(D/'rules8.py')=='8f6e9578bf2f983ff61233886d0f1bdb8475b9b637c023c4b1f7cb7ab941ecee'
assert sha(D/'core.refs.jsonl')=='1d30c53cbaf432916b3322b264a1e9b1d9d2ab2de837a11a6a59d36e5610404e'
import score8 as scorer
# Deliberately over-exclude possible call-like material in programme extracts.
PRIVACY=re.compile(r'^喂|通话|来电|接线员|报警|报案|个人信息|手机尾号|转账|银行卡|案件|事故|派出所|密码|身份证|手机号|住址|号码|微信|录音电话|[0-9]{4,}|[一二三四五六七八九十零洞幺两]{6,}')
def period(d):
    return 'under1' if d<1 else '1to2' if d<2 else '2to4' if d<4 else '4plus'
def lines(name,seq):
    p=SELF/name
    b=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for r in seq).encode('utf8')
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as f:f.write(b)
    return sha(p)
def key(row):
    return 'a'+h('R08spoken8|query|'+row[3])[:20]
def bank():
    d={json.loads(r)['word'] for r in (D/'core.refs.jsonl').open()}
    assert len(d)==53 and not scorer.SOLO&d and all(h(w) in mask8() for w in d)
    return d
def pack():
    os.umask(0o077)
    audit,groups,risks,m,p=analyze()
    main=groups['safe']
    assert len(main)==454 and len(groups['strict5'])==396 and len(groups['strict4'])==257 and len(groups['strict3'])==116
    private={i for i in main if PRIVACY.search(m[i][4])}
    selected=main-private
    assert not any(set(risks[i])&{'copy','sim80','share6','other_embedded'} for i in selected)
    assert not (selected&ids(C))
    prior=mask8();wb=bank()
    new=wb|scorer.SOLO
    inputs=[];gold=[]
    for i in sorted(selected,key=lambda i:key(m[i])):
        j,src,d,pcm,t,*_=m[i];id0=key(m[i])
        assert src in MEDIA and i==j and 0.5<=d<=30 and scorer.norm(t)==t
        assert not SAFETY.search(t) and not PRIVACY.search(t) and not banned(t,prior)
        assert src in Path(p[i]).parts and '110_audio' not in Path(p[i]).parts
        assert not scorer.literal8(t,wb)
        factory=sorted(scorer.literal8(t,scorer.SOLO))
        x=sound(p[i],pcm)
        assert abs(d-len(x)/16000)<.001
        side=sorted(k for k in ('strict5','strict4','strict3') if i in groups[k])
        inputs.append(dict(id=id0,audio=p[i]))
        gold.append(dict(id=id0,part='spoken',split='train',origin=i,f1_schedule=True,ref=t,pcm=pcm,sec=d,
                       source=src,group=h('R08spoken8|'+src+'|'+str(serial(p[i])//30))[:20],
                       known=False,novel_voice=False,seen_learn=None,
                       cohort=period(d),positive=[],factory=factory,relations={},other_panel_words=[],acoustic=None,
                       target=None,lure=None,checks=side))
    assert len(inputs)==len({z['id'] for z in inputs})==len({z['audio'] for z in inputs})==len(selected)
    assert len({z['ref'] for z in gold})==len({z['pcm'] for z in gold})==len(selected)
    frame,subsets=scorer.corpus('spoken',gold,wb)
    for k in ('strict5','strict4','strict3'):
        subsets[k]=[i for i,z in enumerate(gold) if k in z['checks']]
    subsets['8plus']=[i for i,z in enumerate(gold) if z['sec']>=8]
    def summarize(ix):
        rows=[gold[i] for i in ix]
        return dict(n=len(rows),sec=round(sum(z['sec'] for z in rows),5),chars=sum(len(z['ref']) for z in rows),
                    longest=round(max([z['sec'] for z in rows],default=0),5),blocks=len({z['group'] for z in rows}),
                    literal_factory=sum(len(z['factory']) for z in rows),literal_types=len(set(w for z in rows for w in z['factory'])),
                    support_factory=sum(len(frame[i]['allowed']&scorer.SOLO) for i in ix),
                    support_new=sum(len(frame[i]['allowed']&wb) for i in ix),no_support=sum(not frame[i]['allowed'] for i in ix),
                    digits=sum(bool(frame[i]['digits']) for i in ix),neg=sum(bool(frame[i]['neg']) for i in ix))
    checks={k:summarize(v) for k,v in sorted(subsets.items()) if k not in ('unknown_voice','nonmagic','new_absent')}
    results=dict(part='spoken',refbank='core',factory=64,teacher=53,n=len(inputs),private_filter=len(private),
                 checks=checks,input_sha=lines('spoken.inputs.jsonl',inputs),key_sha=lines('spoken.gold.private.jsonl',gold),
                 exposure_sha=commit('sources.json',audit))
    commit('spoken.json',results)
    print(json.dumps(results,sort_keys=True,ensure_ascii=True,allow_nan=False))
if __name__=='__main__':
    try:pack()
    except Exception as ex:
        print('ERROR',type(ex).__name__,[x.lineno for x in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)

