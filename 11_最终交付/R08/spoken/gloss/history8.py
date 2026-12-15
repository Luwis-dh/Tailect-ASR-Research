"""Resolve only explicitly approved historical non-call evidence. No views into R08 main or ASR outputs."""
from pathlib import Path
from collections import defaultdict,Counter
import os,sys,json,hashlib,re,traceback,unicodedata
P=Path('R08/spoken/gloss');M=Path('R08/meaning');C=Path('R07/panel')
A=Path('runs/R02_audit');D=Path('../tiantai_ready_1214')
origins={'luyin','magic','scene','douyin','ttrjs','yubao_sentence','yubao_vocabulary'}
pins={M/'bank.jsonl':'3dc13235e7767b9ae15ff2284aa8840ad08d6abb855ab845137556c7fa9ca673',
    M/'catalog.jsonl':'80d2e3b516ccf3161fb8d8e04d43f3d1fdc062ec23fc402806b03fb4ab8d7fb4',
    M/'meaning.inputs.jsonl':'4ee9e0da313ae9a051bf5b27f871e34429edefb248c8e39d4fcd3bb405fd47f7',
    M/'meaning.gold.jsonl':'473a57a2df2f593d6f007ffa38a27c95c50b732ee800bb1f77b9cfbb5387746d',
    M/'meaning.overlap.jsonl':'b04eac3ac99e1aaa8af2dba9c7a7617ca4410fe7f68d827ef52b213a71273263',
    C/'cold.refs.jsonl':'ca6c0f8abfb7858b866aba973c30106c4399c6ba9663012ce9c4c67977e7ee69',
    C/'cold.gold.jsonl':'09d2578e26fa9d6d0258149bee341bc56ad842e0ad8052311c58255a49985edb',
    C/'cold.inputs.jsonl':'8a5e63cb5aef66aa5bbefaceb7960e77c3421fc66cb217ab210b71bf79e1b0e1',
    C/'coldold.refs.jsonl':'1a6da96f5bd928cc5f4980a92048c2e6473c77c3cb5fb3a08012e96a10b8db14',
    C/'coldold.gold.jsonl':'9713ce9f0afe31eb7b9509750337eb35dcb2eedbed793343683df81520affbb5',
    C/'coldold.inputs.jsonl':'6cb18924467ac13d5f0c8e01b4a8ead54201e6d776119c721b11c763fa2d7b8f',
    A/'train.ids':'0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188',
    D/'train.jsonl':'f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b',
    D/'validation.jsonl':'0969e71bf800946bea6154ad16edd5dfc49d3907d5bc2d6864c12ece53771bb1',
    Path('R08/sets/cleantrain.ids'):'d5cb5dbee1204031820384d6e2e6d7abd492f47ff713a86513d5bacc31b436ea'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def h(t):return hashlib.sha256(t.encode()).hexdigest()
def norm(t):return ''.join(c for c in unicodedata.normalize('NFKC',t).lower() if c.isalnum())
def rows(p):
    with p.open() as f:return [json.loads(r) for r in f]
def fail(exc):
    print('ERROR',type(exc).__name__,[x.lineno for x in traceback.extract_tb(exc.__traceback__)])
    raise SystemExit(1)
def source(p):
    v=set(Path(p).parts)&origins
    assert '110_audio' not in Path(p).parts and len(v)==1
    return v.pop()
def getid(i):
    if isinstance(i,int):return 'validation-'+str(i-1000000) if i>1000000 else 'train-'+str(i)
    assert re.fullmatch(r'(train|validation)-[0-9]+',i)
    return i
def old():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert all(sha(p)==v for p,v in pins.items())
    allow={int(i) for i in (A/'train.ids').read_text().split()}
    targets=rows(M/'meaning.gold.jsonl');links=rows(M/'meaning.inputs.jsonl')
    m={r['record']:dict(r,audio=a['audio']) for r,a in zip(targets,links,strict=True) if r['id']==a['id']}
    assert len(m)==len(targets)==406
    bank={z['word']:dict(z,record=z['id']) for z in rows(M/'bank.jsonl')}
    assert len(bank)==82
    coldq={}
    for part in ('cold','coldold'):
        for z in rows(C/(part+'.refs.jsonl')):
            w=z['word']
            if w in bank:continue
            bank[w]=dict(word=w,audio=z['audio'])
        for j,(r,a) in enumerate(zip(rows(C/(part+'.gold.jsonl')),rows(C/(part+'.inputs.jsonl')),strict=True),1):
            assert r['id']==a['id'] and source(a['audio'])==r['source']
            idx=getid(r['origin'])
            coldq[idx]=dict(r,record=idx,tag=part+str(j),audio=a['audio'])
    assert len(coldq)==284
    idxset={r['record'] for r in bank.values() if 'record' in r}|set(m)|set(coldq)
    more={z['audio']:w for w,z in bank.items() if 'record' not in z}
    lookup={}
    for kind in ('train','validation'):
        for i,b in enumerate((D/(kind+'.jsonl')).open('rb'),1):
            if kind=='train' and i not in allow:continue
            idx=kind+'-'+str(i)
            if idx not in idxset:
                if b'yubao_' not in b or b'110_audio' in b:continue
                path=json.loads(re.search(rb'"audio"\s*:\s*("(?:[^"\\]|\\.)*")',b)[1])
                if path not in more:continue
                bank[more[path]]['record']=idx
            assert b'110_audio' not in b
            row=json.loads(b);t=norm(row['text'].split('<asr_text>')[-1])
            a=row['audio'];s=source(a)
            lookup[idx]=dict(audio=a,ref=t,source=s)
    for w,z in bank.items():
        q=lookup[z['record']]
        assert q['ref']==w and q['source'].startswith('yubao')
        z.update(q)
    for collection in (m,coldq):
        for idx,z in collection.items():
            q=lookup[idx]
            assert z['audio']==q['audio'] and z['source']==q['source'] and z.get('ref',q['ref'])==q['ref']
            z.update(q)
    return m,bank,coldq
def safe_terms():
    return {'妈妈':'母亲','爸爸':'父亲','爷爷':'祖父','妻子':'太太','婆婆':'丈夫的母亲',
            '公公':'丈夫的父亲','高兴':'开心','生气':'恼火','垃圾':'废弃物','小孩':'儿童',
            '老鼠':'耗子','女孩':'姑娘','太阳':'日头','拉肚子':'腹泻','肚子疼':'腹痛',
            '亲嘴':'接吻','零钱':'小额现金','乌鸦':'老鸹'}
def surface():
    terms=safe_terms();m,b,cold=old()
    # Summaries deliberately use only prior public hearing codes, counts, and fixed semantic classes.
    groups={'妻子':['老婆','太太','妻子','媳妇','妻','爱人'],'婆婆':['婆婆','奶奶','我妈','老娘'],
            '爷爷':['爷爷','祖父','爷爷奶奶','老爷爷'],'老鼠':['过街老鼠','捕鼠','鼠药','鼠'],
            '太阳':['太阳穴','太阳队','太阳能','日头','太阳'],'女孩':['女孩','小姑娘','姑娘'],
            '妈妈':['妈妈','妈','母亲'],'爸爸':['爸爸','爸','父亲'],'高兴':['不高兴','高兴','开心'],
            '垃圾':['生活垃圾','垃圾桶','垃圾','垃圾分类'],'小孩':['小孩','孩子','儿童'],
            '生气':['不生气','生气','发怒','气'], '公公':['老公公','公公','祖父','爷爷'],
            '零钱':['零钱','微信','账户','找零','余额','现金','口袋','备用','准备','翻找','带着']}
    def tag(w,t):
        return [j for j in groups.get(w,[w,terms[w]]) if j in t]
    pre={};allpre=Counter();post=Counter();by=Counter()
    for i,z in m.items():
        t=z['ref'];s=z['overlap']
        for o in z['checks']:
            w=o['word'];k=o['tag']
            if not w in terms:continue
            if o['tier']=='pre' and o['form']=='near' and o['kind']=='support':
                pre[k]=[w,tag(w,t),s['speaker_seen'],bool(s['pcm_seen'] or s['script_seen'] or s['similar'] or s['embedded']),bool(o['span'])]
                allpre[w]+=1
            if o['tier']=='post':post[w]+=1
    for i,z in cold.items():
        for w in z['positive']:
            if w in terms:by[w]+=1
    return dict(n=len(m),bank=len(b),cold=len(cold),overlap=len(set(m)&set(cold)),
                pre=pre,allpre=allpre,post=post,cold_possible=by)
if __name__=='__main__':
    try:print(json.dumps(surface(),sort_keys=True,ensure_ascii=False))
    except Exception as ex:fail(ex)

