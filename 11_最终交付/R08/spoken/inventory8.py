"""R08, anonymous inventory of authorized, non-call training fragments. No ASR or audio.
The only output is one aggregate JSON object. Never emit paths, text or row keys.
No assessment gold, original test or phone file is opened. Only path keys of registered
R08 inputs and sources are matched, directly on host. Run: python -uB R08/spoken/inventory8.py
Wide A/B use blinded audio copies. To avoid touching any of their answer keys, conservatively
block ALL eligible magic scripts and hashes, not just the 1,085 entries actually in Wide.
"""
from collections import Counter,defaultdict
from pathlib import Path
import json,re,os,hashlib,traceback,sys
from rapidfuzz.distance import Levenshtein
from rapidfuzz import process

A=Path('runs/R02_audit')
D=Path('R08/panel')
C=Path('R08/sets/cleantrain.ids')
B=Path('../tiantai_ready_1214/train.jsonl')
NATIVE={'luyin','scene','ttrjs','douyin'}
MEDIA={'ttrjs','douyin'}
SOURCES=NATIVE|{'magic','yubao_sentence','yubao_vocabulary'}
SSHAPE=re.compile(r'[A-Za-z]+|[0-9]+|[\u4e00-\u9fa5]+|[^A-Za-z0-9\u4e00-\u9fa5]+')
SAFETY=re.compile(r'身份证|社保号|户口|银行卡|警察|公安|报警|报案|住址|号码|联系|地址|密码|受害人|案情|机密|账户|\d{5,}|微信|手机号码|电话|官员|派出所|[零〇一二三四五六七八九幺0-9]{6}')
UNK={'','unknown','None','UNK','未知'}
AUDIO=re.compile(br'"audio"\s*:\s*("(?:[^"\\]|\\.)*")')
EXPECTED={A/'train.ids':'0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188',
          A/'train_private.json':'92356e0be1507cf2cdee99f74437f6b73b57f52af6046189bdc63d58ee4c2ca8',
          B:'f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b',
          C:'d5cb5dbee1204031820384d6e2e6d7abd492f47ff713a86513d5bacc31b436ea',
          D/'eligible.private.ids':'832095b88626ba31f48f32329a453721bd5e56a9eba0857be07815b9369fe9c4',
          D/'block197.sha256':'2b422361730c379078e82f290e0befc5d629826fb8cde47daa2c31af252d624b',
          D/'blockwide361.sha256':'dc92c653d2f9ff4b75ca08a421e1ddf21d42417a304c09b45cae1f677c991712',
          D/'seal8.sha256':'55c25bbf584e8268876d0b409f34c012946f88a68e90399342330a7e86e3da02'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def h(t):return hashlib.sha256(t.encode()).hexdigest()
def ids(p):return set(map(int,p.read_text().split()))
def metadata(p,allow,keep,allowed_sources):
    # The audit manifest uses indent=1. Inspect only numeric id and source before any payload.
    # Bypass rows outside each allowlist and every phone row at the byte level.
    data={}
    with p.open('rb') as it:
        assert next(it)==b'[\n'
        for line in it:
            if line.strip()==b']':break
            assert line==b' [\n'
            idx=next(it);origin=next(it)
            i=int(idx.strip().rstrip(b','))
            s=json.loads(origin.strip().rstrip(b','))
            valid=i in allow and s in allowed_sources
            payload=[] if valid else None
            for part in it:
                if part.startswith(b' ]'):break
                if valid:payload.append(part)
            if not valid:continue
            row=json.loads(b'['+idx+origin+b''.join(payload)+b']')
            assert i==row[0] and s==row[1] and len(row)==10
            data[i]=row if keep is None or i in keep else (i,s,row[2],row[3],None,row[5])
    return data
def audio_key(b):
    m=AUDIO.search(b)
    assert m
    return json.loads(m.group(1))
def locked_paths():
    result=[]
    for name in ['core.inputs','cut.inputs','reserve.inputs','general.inputs','core.refs','cut.source','reserve.source']:
        with (D/(name+'.jsonl')).open('rb') as f:
            result.extend(audio_key(b) for b in f)
    assert len(result)==2033+197 and len(set(result))==len(result)
    return set(result)
def mask8():
    words=set((D/'block197.sha256').read_text().split())|set((D/'blockwide361.sha256').read_text().split())
    assert len(words)==558
    return words
def banned(t,mask):
    return any(h(t[a:a+n]) in mask for n in range(1,min(8,len(t))+1) for a in range(len(t)-n+1))
def old():
    s=set(json.load(open('R06/solo.json')))
    assert len(s)==64
    c={json.loads(r)['word'] for part in ('cold','coldold') for r in open('R07/panel/'+part+'.refs.jsonl')}
    assert len(c)==14 and not c&s
    return s,c
def setup():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    for p,f in EXPECTED.items():assert sha(p)==f
    allow=ids(A/'train.ids');strict=set(map(int,(D/'eligible.private.ids').read_text().splitlines()[1:]))
    train=ids(C)
    assert len(allow)==125609 and len(train)==55801 and len(strict)==35502 and strict|train<=allow
    m=metadata(A/'train_private.json',allow,strict|train,SOURCES)
    assert strict<=set(m) and set(r[1] for r in m.values())==SOURCES
    paths={i:audio_key(line) for i,line in enumerate(B.open('rb'),1) if i in m}
    assert len(paths)==len(set(paths.values()))==len(m)
    index={a:i for i,a in paths.items()}
    occupied={index[a] for a in locked_paths()}
    assert occupied<=strict and not occupied&train
    flagged=set()
    for x in (D/'wave8.private.jsonl').open('rb'):
        for y in re.finditer(br'"(?:a|b)"\s*:\s*(\d+)',x):flagged.add(int(y[1]))
    masked=occupied|{i for i in strict if m[i][1]=='magic'}
    return m,paths,strict,train&set(m),masked,flagged
def CJK(z):return bool(re.fullmatch(r'[\u4e00-\u9fff]+',z))
def hists(rows,m,paths,train,used):
    rows=set(rows)
    d={'n':len(rows),'seconds':round(sum(m[i][2] for i in sorted(rows)),2),'pcm':len({m[i][3] for i in rows}),
       'scripts':len({m[i][4] for i in rows}),'long4':sum(m[i][2]>=4 for i in rows),'long8':sum(m[i][2]>=8 for i in rows)}
    if not rows:return d
    def marker(i):return m[i][5]
    def parent(i):return Path(paths[i]).parent
    def stem(i):return Path(paths[i]).stem
    def prefix(i):return re.sub(r'[0-9]+$','',stem(i))
    def key(i):return (str(parent(i)),prefix(i))
    def shape(i):return tuple(0 if v.isdecimal() else 1 if v.isascii() and v.isalpha() else 2 if CJK(v) else 3 for v in SSHAPE.findall(stem(i)))
    def serial(i):
        a=re.findall('[0-9]+',stem(i))
        return int(a[-1]) if a else -1
    def block(i):return (str(parent(i)),serial(i)//30)
    for kind,func in (('speaker_metadata',marker),('parent_dir',parent),('parent_prefix',key),('proxy30',block),('shape',shape)):
        now={func(i) for i in rows}-UNK
        earlier={func(i) for i in train}-UNK
        bank={func(i) for i in used}-UNK
        d[kind]=[len(now),len(now-earlier),len(now-earlier-bank)]
    d['number_tail']=sum(bool(re.search(r'[0-9]+$',stem(i))) for i in rows)
    d['letter_tail']=sum(bool(re.search(r'[A-Za-z]$',stem(i))) for i in rows)
    d['bare_serial']=sum(bool(re.fullmatch(r'[0-9]+',stem(i))) for i in rows)
    d['known_metadata_rows']=sum(marker(i) not in UNK for i in rows)
    return d
def nearmaker(script):
    # Independent final near check against all allowed non-call R08 exposures.
    past=sorted(script)
    larger=defaultdict(list)
    for t in past:
        for a in range(len(t)-5):larger[t[a:a+6]].append(t)
    def near(t):
        if len(t)>=6 and (any(t in s for s in larger[t[:6]]) or any(t[a:b] in script for a in range(len(t)-5) for b in range(a+6,len(t)+1))):return True
        return bool(process.extractOne(t,past,scorer=Levenshtein.normalized_similarity,score_cutoff=.8))
    return near
def filter8(m,paths,strict,train,used,flagged):
    ban=mask8()
    hist=used|train
    lookup={m[i][4] for i in hist};signals={m[i][3] for i in hist}
    near=nearmaker(lookup)
    candidates=sorted(i for i in strict-hist-flagged if m[i][1] in NATIVE)
    stage=Counter();pool=set();variants=set();sims=set()
    why=defaultdict(Counter)
    for i in sorted(candidates,key=lambda i:h('R08spoken8|'+str(i))):
        _,s,d,u,t,*_=m[i]
        def mark(k):why[s][k]+=1
        if u in signals or t in lookup:mark('train_or_locked_copy');continue
        if SAFETY.search(t):mark('sensitive');continue
        if banned(t,ban):mark('reserved_forms');continue
        if near(t):mark('train_or_locked_similar');continue
        if t in variants or u in sims:mark('duplicate');continue
        if any(t in v and len(t)>=6 or v in t and len(v)>=6 or Levenshtein.normalized_similarity(t,v)>=.8 for v in variants):mark('self_similar');continue
        variants.add(t);sims.add(u);pool.add(i);mark('retained')
    assert len(candidates)==sum(sum(x.values()) for x in why.values()) and len(pool)==len(variants)==len(sims)
    return pool,why
def vocab(rows,m):
    solo,cold=old()
    kin='祖母 祖父 太太 妻子 媳妇 老婆 丈夫 老公 外公 外婆 舅父 娘舅 姥姥 姥爷 闺女 孩子 父亲 母亲 老爸 老妈 夫妻 阿婆 老太太 老伴 姑娘 嫂子 姐夫 伯伯 兄弟'.split()
    money='零钱 钱包 钱 钞 工资 工钱 薪水 现金 找零 零用钱 找钱 余额 硬币 银行卡'.split()
    food='麻糍 麻滋 麻糬 麻粢 糯米 麦饼 年糕 饺子 黄茶 馄饨 做饭 烧饭 烧晚饭 烧给你吃 饭吃啊 吃饭 柚子 油 水果 暑假 打工'.split()
    lure='零钱通 朋友圈 女朋友 男朋友 小朋友 上学期 上学习 有生气 生气勃勃 儿媳妇 老婆婆 手指甲 头发丝 奶娘 奶奶个 娶老婆 人民币 钱包 钞票 省钱 养家 水果 暑假'.split()
    out={}
    for k,words in [('factory',solo),('cold14',cold),('kinship',kin),('money',money),('food',food),('foil',lure)]:
        occ=[(i,w) for i in rows for w in words if w in m[i][4]]
        out[k]=dict(events=len(occ),n=len({i for i,w in occ}),types=len({w for i,w in occ}),long4=sum(m[i][2]>=4 for i,w in occ))
    return out
def main():
    m,p,st,tr,used,flg=setup()
    pool,why=filter8(m,p,st,tr,used,flg)
    out={'license':len(m),'strict':len(st),'masked':len(used),'trained_noncall':len(tr),'why':why,'by_source':{}}
    for s in sorted(NATIVE)+['media_both','all4']:
        src={'media_both':MEDIA,'all4':NATIVE}.get(s,{s})
        ii={i for i in m if m[i][1] in src};selected=pool&ii
        out['by_source'][s]=dict(n=len(ii),strict=len(st&ii),trained=len(tr&ii),locked=len(used&ii),
                                  prior_unassigned=len((st&ii)-used-tr-flg),final=hists(selected,m,p,tr&ii,used&ii),vocab=vocab(selected,m))
    return out
if __name__=='__main__':
    try:print(json.dumps(main(),ensure_ascii=True,sort_keys=True,allow_nan=False))
    except Exception as exc:
        print('ERROR',type(exc).__name__,[x.lineno for x in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)

