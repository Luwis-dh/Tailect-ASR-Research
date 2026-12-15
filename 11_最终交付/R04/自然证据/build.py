"""R04 retrospective real speech panel. No predictions or test. Run from original research root."""
import json, os, re, unicodedata, hashlib
from collections import Counter,defaultdict
from pathlib import Path as P
ROOT=P(__file__).resolve().parent
DATA=P('/root/autodl-tmp/tiantai_ready_1214')
AUD=P('runs/R02_audit')
PART=P('runs/R03_partition')
def sha(b): return hashlib.sha256(b).hexdigest()
def fsha(p): return sha(p.read_bytes())
def norm(s): return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s.lower()))
def line(r): return json.dumps(r,ensure_ascii=False,sort_keys=True)
def load(path): return [json.loads(s) for s in path.read_text().splitlines()]
def save(path,rs): path.write_text(''.join(line(r)+'\n' for r in rs))
def ids(p):return set(map(int,p.read_text().split()))
# Explicit tokens, not an open regex. Senses needing context are added below.
W='''零钱|零用钱
妻子|老婆|媳妇|太太
丈夫|老公
娶妻子|讨老婆|娶老婆|娶媳妇
外祖母|外婆|姥姥
外祖父|外公|姥爷
爷爷|祖父
奶奶|祖母
舅舅|舅父
爸爸|父亲|老爸
妈妈|母亲|老妈
父母|爸妈
哥哥
姐姐
弟弟
妹妹
孙子
儿子
女儿
亲戚|亲属
小孩|小孩子|孩子
男孩|男孩子
女孩|女孩子
邻居|街坊
工钱|工资|薪水
打工
亏本|赔本
相亲
出嫁
生气|发火
吵架|吵嘴
打架
欺负
吹牛
开玩笑
吃午饭|吃中饭|吃午餐
吃早饭|吃早餐
吃晚饭|吃晚餐
做饭|烧饭
炒菜
年糕
粽子
饺子|水饺
馄饨
米饭
稀饭|白粥
面条
油条
鸡蛋
茶叶
玉米|苞米
红薯|番薯|地瓜
马铃薯|土豆
西红柿|番茄
辣椒
花生
猪肉
豆腐
豆浆
开水
热水
筷子
房子|房屋
衣服|衣裳
裤子
鞋子
口袋
围巾
头发
肚子
脖子
嘴巴
眼睛
耳朵
鼻子
打针
看病
打喷嚏
咳嗽
拉肚子|腹泻
怀孕
发烧|发热
打麻将
起床
上学
放学
下雨
台风
天气
乡下|农村
赶集
中秋
清明
端午
正月
除夕|大年三十
星期天|星期日|周日|礼拜天
昨天|昨日
明天|明日
大后天
大前天
前天
后天
早晨|早上
上午
中午
下午
半夜
晓得|知道
蛮好|挺好|很好
糍粑
糯米
天台
始丰
赤城
三合
坦头
挣钱|赚钱
防止|预防
收集|搜集
手机
睡觉
一幅
老师
老实'''
ALIASES={s.split('|')[0]:s.split('|') for s in W.splitlines()}
# Directional weak aliases are allowed only when scoring, not sampling.
SURFACE={k:[k] for k in ALIASES}
for k in '妻子 丈夫 外祖母 外祖父 爸爸 妈妈 父母 工钱 饺子 挣钱'.split():SURFACE[k]=ALIASES[k][:2]
SPECIAL={'苹果水果':['苹果'],'苹果品牌':['苹果','iphone'],'苹果歌名':['小苹果'],'小糯米人名':['小糯米']}
ALIASES.update(SPECIAL)
MATCH={x:k for k,ws in SURFACE.items() for x in ws}
RX=re.compile('|'.join(sorted(MATCH,key=lambda k:-len(k))))
def events(text,i):
    # Skip known name/ordinary word ambiguity and obvious cross-boundary matches.
    ev=[]
    for m in RX.finditer(text):
        a,b=m.span()
        k=MATCH[m.group()]
        if k=='糯米' and text[max(0,a-1):b]=='小糯米': continue
        if k=='后天' and text[max(a-1,0):a] in {'然','以','最','之'}:continue
        if k=='明天' and text[max(a-1,0):a]=='说' and text[b:b+1]=='台':continue
        ev.append((a,b,k))
    for k,ii in {'苹果水果':[590,2189],'苹果品牌':[341,412,440,3056,4101,4958],'苹果歌名':[2558],'小糯米人名':[5758]}.items():
        if i in ii:
            ev.extend((m.start(),m.end(),k) for m in re.finditer(SPECIAL[k][0],text))
    return sorted(ev)
# Challenge pair = explicit distractor. Phonetic closeness in Tiantai is unverified.
PAIRS=[('零钱','挣钱'),('防止','房子'),('收集','手机'),('睡觉','饺子'),('一幅','衣服'),('老师','老实')]
def speaker(path):
    folder=P(path).parent.name
    # Session and parent name aliases are compared separately. Never publish the parent name.
    m=re.fullmatch('MagicData_CLAM_(S[0-9]+)(?:-(.+))?',folder)
    return [] if not m else [sha(('sid/'+m[1]).encode())]+([sha(('tag/'+m[2]).encode())] if m[2] else [])
def main():
    os.umask(0o077)
    t='train';v='validation';l='long_train'
    assert fsha(PART/'dev1.ids')=='16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
    allow=ids(AUD/'train.ids');dev=ids(PART/'dev1.ids');used=ids(PART/'used.ids');dev2=ids(PART/'dev2.ids')
    train_text=set();train_pcm=set();train_sp=set();train_sources=set();yb=set();train_tokens=Counter();seen=Counter()
    table=[];files={}
    for split in (t,v,l):
        p=DATA/(split+'.jsonl');q=AUD/(split+'_private.json')
        files[split]=[fsha(p),fsha(q)]
        if split==v:assert fsha(p)=='0969e71bf800946bea6154ad16edd5dfc49d3907d5bc2d6864c12ece53771bb1'
        if split==t:assert fsha(p)=='f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b'
        for n,(row,meta) in enumerate(zip(map(json.loads,p.open()),json.loads(q.read_text()),strict=True),1):
            i,src,sec,pcm,text,sp,flags,*_=meta
            ref=row['text'].split('<asr_text>')[-1].strip()
            assert n==i and norm(ref)==text
            if src.startswith('yubao') and 2<=len(text)<=5:yb.add(text)
            sig=speaker(row['audio'])
            if split==t:
                if i in allow:
                    train_text.add(text);train_pcm.add(pcm);train_sp.update(sig);train_sources.add(src)
                    train_tokens.update(set(MATCH[m.group()] for m in RX.finditer(text)))
                    if src.startswith('yubao'): seen[text]+=1
                continue
            if '110' in src or src.startswith('yubao') or split==v and i in dev|used:continue
            assert pcm not in train_pcm
            ev=events(text,i if split==v else None)
            table.append(dict(id=f'{split}-{i}',audio=row['audio'],ref=ref,split=split,src=src,sec=sec,pcm=pcm,flags=flags,
                speaker='unknown' if not sig else 'train_alias' if any(a in train_sp for a in sig) else 'alias_new',
                speaker_keys=sig,script=sha(text.encode()),same_script=text in train_text,same_source=src in train_sources,
                phase='nominal_train' if split==l else 'dev2' if i in dev2 else 'lock',events=ev))
    long=[x for x in table if x['split']==l]
    assert len(long)==104
    candidates=sorted((x for x in table if x['split']==v and not x['same_script']),key=lambda x:sha(('r04-20261215'+x['id']).encode()))
    chosen=[];scripts=set();count=Counter()
    def take(x,reason):
        if x['script'] in scripts or len(chosen)>=200:return
        x['why']=reason;chosen.append(x);scripts.add(x['script']);count.update(set(k for a,b,k in x['events']))
    for x in candidates:
        if any(k in {'天台','赤城','始丰','坦头','三合','晓得','蛮好','糍粑','糯米','零钱','挣钱','防止','收集','饺子','一幅','老实','年糕','粽子',*SPECIAL} for a,b,k in x['events']):take(x,'challenge')
    for k in ['房子','手机','睡觉','衣服','老师']:
        for x in candidates:
            if count[k]<4 and any(w==k for a,b,w in x['events']):take(x,'paired_control')
    for s,num in [('scene',6),('luyin',6),('douyin',5),('ttrjs',5),('magic',18)]:
        for x in candidates:
            if num and x['src']==s and not x['events'] and len(norm(x['ref']))>=5 and not any(u in norm(x['ref']) for words in ALIASES.values() for u in words):
                old=len(chosen);take(x,'unrelated');num-=len(chosen)-old
    n=Counter(k for x in candidates for a,b,k in x['events'])
    for j in range(1,5):
        for k in sorted(n,key=lambda k:(n[k],k)):
            for x in candidates:
                if count[k]>=j or len(chosen)>=200:break
                if any(w==k for a,b,w in x['events']) and len(norm(x['ref']))>=5:take(x,'lexical')
    rows=chosen+long
    assert len({x['pcm'] for x in rows})==len(rows)
    for x in long:x['why']='full_long'
    gold=ROOT/'gold.jsonl';inputs=ROOT/'inputs.jsonl'
    save(gold,rows);save(inputs,({k:r[k] for k in ['id','audio']} for r in rows))
    info={k:dict(aliases=ws,yubao=k in yb,yubao_train=seen[k],train_rows=train_tokens[k] if k not in SPECIAL else None) for k,ws in ALIASES.items()}
    (ROOT/'targets.json').write_text(line(info))
    report=dict(sys_files=files,allow_sha=fsha(AUD/'train.ids'),code=fsha(P(__file__)),inputs=fsha(inputs),gold=fsha(gold),targets=fsha(ROOT/'targets.json'))
    for key,subset in [('long',long),('retrospective',chosen)]:
        words=Counter(k for x in subset for a,b,k in x['events'])
        report[key]=dict(n=len(subset),sec=round(sum(x['sec'] for x in subset),3),distinct=len(words),occurrences=sum(words.values()),words=words,
            rows_with_targets=sum(bool(x['events']) for x in subset),**{k:Counter(str(x[k]) for x in subset) for k in ['why','same_script','src','speaker','phase','same_source']})
    (ROOT/'cohort.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(line(report))
if __name__=='__main__':main()
