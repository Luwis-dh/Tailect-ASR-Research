"""Authorized host only. Fold a previously approved 196-segment panel into k>=5 aggregate statistics.
Neither examples nor terms from the phone panel may be printed, sent or copied into a recognizer.
Every donor and every literal phrase is sourced from non-call train audio only.
"""
import os,sys,json,re,hashlib,traceback,unicodedata,math,statistics
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from rapidfuzz.distance import Levenshtein as L
os.umask(0o077)
N=Path('R08/natural')
S=N/'private'
P=Path('R08/panel')
V=Path('runs/R02_audit')
T=Path('../tiantai_ready_1214/train.jsonl')
SOURCES={'magic','luyin','ttrjs','douyin','scene'}
PINS={V/'train.ids':'0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188',
 V/'train_private.json':'92356e0be1507cf2cdee99f74437f6b73b57f52af6046189bdc63d58ee4c2ca8',
 T:'f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b',
 Path('R08/sets/cleantrain.ids'):'d5cb5dbee1204031820384d6e2e6d7abd492f47ff713a86513d5bacc31b436ea',
 P/'eligible.private.ids':'832095b88626ba31f48f32329a453721bd5e56a9eba0857be07815b9369fe9c4',
 P/'phone.json':'b061d3aae3624c81f045123e7bd0a9b2ee8f25a96c59842e1c33bfa8c8f52d09',
 P/'phone.inputs.jsonl':'f296762f25ec10eca4497c7cf888d440ebecae7c4e3c69283ea4322ecd024fb9',
 P/'phone.gold.jsonl':'20bd296d1005bd62da2689a0dffce41aa56d6b4c481c86defc23248e48e51baf',
 P/'lex8.bin':'e53ee93a0583d16a99d33d0ae6fbc20a96c5b9201e2920e2e56eab6f6ad5843a',
 P/'broad8.bin':'e07a503d499113fad9b2a747f2728ff5dd8c87df028cbc2247f6fac4524ecba2',
 P/'qc8.py':'8fac387c5287a5747c0d5b734031375914de5bb40853792f6ce03be5f44b8747',
 P/'block197.sha256':'2b422361730c379078e82f290e0befc5d629826fb8cde47daa2c31af252d624b',
 P/'blockwide361.sha256':'dc92c653d2f9ff4b75ca08a421e1ddf21d42417a304c09b45cae1f677c991712'}
RISK=re.compile(r'电话|号码|身份证|证件|银行卡|户口|地址|住址|密码|微信|手机|真实姓名|报案|报警|警察|公安|派出所|账户|联系|账号|机密|姓名|受害人|案件|案情|(?:[零〇一二三四五六七八九幺0-9]){4,}')
TERM_RISK=re.compile(r'警|案|军|罪|枪|炮|刀|炸|毒|杀|血|亡|死|殡|嫖|赌|淫|裸|姓|镇|村|县|区|市|省|街|路|巷|弄|苑|号|码|幢|牌|队|所|站|局|校|院|楼|厂|酒店|宾馆|公司|商场|小区|大厦|中心|台州|天台|先生|女士|师傅|主任|老板|老师|同学|姓名|名字|书记|经理|零|〇|一|二|三|四|五|六|七|八|九|十|幺|百|千|万|亿')
ZH=re.compile(r'[\u4e00-\u9fff]+')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def h(t):return hashlib.sha256(t.encode('utf8')).hexdigest()
def norm(s):return ''.join(c.lower() for c in re.sub(r'\[[^\]]*\]|<[^>]*>','',s) if c.isalnum())
def fold(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def canonical(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def atomic(p,blob):
    assert p.resolve().is_relative_to(N.resolve()) and not p.is_symlink()
    if p.exists():assert p.read_bytes()==blob
    else:
        with open(p,'xb') as stream:
            stream.write(blob);stream.flush();os.fsync(stream.fileno())
    assert p.stat().st_mode&0o777==0o600
    return sha(p)
def writepriv(p,records):
    assert p.parent==S or S in p.parents
    return atomic(p,''.join(canonical(z)+'\n' for z in records).encode())
def public(p,obj):
    assert p.parent==N
    v=json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    assert not re.search(r'[\u4e00-\u9fff]|\.wav|/root/|"(audio|id|qid|rid|ref|word|text|pcm|group|origin|path|hyp)"\s*:',v)
    def clean(o):
        if isinstance(o,dict):
            for k,t in o.items():assert re.fullmatch(r'[\w.+-]+',k);clean(t)
        elif isinstance(o,list):
            for t in o:clean(t)
        elif isinstance(o,str):assert re.fullmatch('[0-9a-f]{64}',o)
        else:assert o is None or type(o) in (int,bool,float)
    clean(obj)
    print('[SUMMARY]',p.name,atomic(p,v.encode()),flush=True)
def fail(e):
    print('[STOP]',type(e).__name__,[t.lineno for t in traceback.extract_tb(e.__traceback__)],flush=True)
    raise SystemExit(1)
def host():
    assert sys.flags.optimize==0 and os.uname().nodename=='autodl-container-d9d74196c3-fc583f1c'
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    assert not N.is_symlink() and N.stat().st_mode&0o777==0o700
    for p,d in PINS.items():assert sha(p)==d
def panel():
    for p in (P/'phone.gold.jsonl',P/'phone.inputs.jsonl'):assert sha(p)==PINS[p]
    g=rows(P/'phone.gold.jsonl')
    assert len(g)==196 and len({r['pcm'] for r in g})==196
    assert [r['id'] for r in g]==[r['id'] for r in rows(P/'phone.inputs.jsonl')]
    return g
def slices(g):
    idx=list(range(len(g)))
    long=[i for i,z in enumerate(g) if z['split']=='long_train']
    strict=[i for i in long if not any(g[i][k] for k in ('near_learn','near_authorized','sparse'))]
    clear=[i for i in strict if not any(g[i][k] for k in ('actor_seen','seen_learn'))]
    assert (len(long),len(strict),len(clear))==(43,29,13)
    return dict(all=idx,schedule=[i for i in idx if i not in long],long=long,strict=strict,clear=clear,
                other_long=[i for i in long if i not in strict],
                unlinked=[i for i in idx if not (g[i]['actor_seen'] or g[i]['seen_learn'])],
                dense=[i for i in idx if i not in long or i in strict])
def grams(t,lo=2,hi=5):
    return {t[j:j+n] for j in range(len(t)) for n in range(lo,min(hi,len(t)-j)+1)}
def block():
    b=set((P/'block197.sha256').read_text().split())|set((P/'blockwide361.sha256').read_text().split())
    old=set(json.loads(Path('R06/solo.json').read_text()))
    for tag in ('cold','coldold'):old.update(z['word'] for z in rows(Path('R07/panel')/(tag+'.refs.jsonl')))
    assert len(old)==78 and len(b)==558
    b.update(h(w) for w in old);assert len(b)==636
    return b,old
def controlled(ids):
    used=set();counts=Counter();scripts=set()
    for p in [Path('R06/learn.jsonl'),P/'augment.jsonl']:
        for line in p.open():
            z=json.loads(line)
            if z['id'] not in ids:continue
            assert z['id'] not in used
            used.add(z['id']);scripts.add(z['ref'])
            counts.update(grams(z['ref'])|grams(fold(z['text']))|grams(norm(z['text'])))
    assert used==ids and len(used)==55801
    return counts,scripts
def privatelex():
    sys.path.insert(0,str(P.resolve()))
    from lex8 import lookup
    narrow=lookup();wide=lookup(True)
    return lambda w:2 if narrow(w) else int(bool(wide(w)))
def eligible():
    host()
    permit=set(map(int,(V/'train.ids').read_text().split()))
    excluded=set(map(int,(P/'eligible.private.ids').read_text().split()[1:]))
    active=set(map(int,Path('R08/sets/cleantrain.ids').read_text().split()))
    assert len(permit)==125609 and len(excluded)==35502 and active<=permit
    approved=permit-excluded-active
    assert len(approved)==52964
    counted,history=controlled(active)
    blocked,prior=block()
    meta={}
    # Candidates cannot be any R08 primary, held, or wide examples. Only original train.
    for z in json.loads((V/'train_private.json').read_bytes()):
        i,src,d,pcm,t=z[:5]
        if i not in approved or src not in SOURCES:continue
        if not .55<=d<=10 or not 2<=len(t)<=30 or not .75<=len(t)/d<=7.5 or not ZH.fullmatch(t):continue
        if RISK.search(t) or t in history or any(h(w) in blocked for w in grams(t,1,8)):continue
        meta[i]=(src,d,pcm,t)
    choices={}
    for i,line in enumerate(T.open('rb'),1):
        if i not in meta:continue
        src,d,pcm,t=meta[i]
        z=json.loads(line);s=z['text'].split('<asr_text>')[-1].strip()
        file=z['audio']
        assert '110_audio' not in file and not any(c in file for c in ('/test/','/validation/'))
        if RISK.search(s) or norm(s)!=t:continue
        choices[i]=dict(audio=file,ref=t,raw=s,sec=d,pcm=pcm,src=src)
    lookup=privatelex()
    options=defaultdict(list)
    for i,q in choices.items():
        t=q['ref']
        for w in grams(t):
            if t.count(w)!=1 or w not in q['raw'] or TERM_RISK.search(w):continue
            if any(w in a or a in w for a in prior):continue
            options[w].append(i)
    grades={w:lookup(w) for w in options}
    return choices,options,grades,counted
def linked(g,options):
    # All candidates precede this join. The phone side supplies membership only.
    table=defaultdict(set)
    for j,r in enumerate(g):
        for w in grams(r['ref'])&options.keys():table[w].add(j)
    return table
def summarize(g,table,words):
    result={}
    for key,idx in slices(g).items():
        k=set(idx);sets=[table[w]&k for w in table.keys()&words]
        used=set().union(*sets)
        if len(used)<5:continue
        result[key]=dict(rows=len(used),events=sum(map(len,sets)),labels=sum(bool(x) for x in sets),
                         groups=len({g[j]['group'] for j in used}))
    return result
