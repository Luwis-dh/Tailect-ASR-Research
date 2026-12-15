"""Compile old, permitted auditory records. No ASR predictions, new panels or audio needed.
From 11_最终交付 on this local PC run python -B -X utf8 R08/meaning/assemble.py.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, json, os, re

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
B = Path(os.getenv("LOCALAPPDATA", "")) / "Tailect/R07/盲辨"
SOURCE = {}
CAT = {}
OLDM = []
REAL = {"magic", "douyin", "scene", "luyin", "ttrjs"}
Q = "R05/原声"
ELSE = {"full":"near", "part":"part","other":"far","unclear":"uncertain","boundary":"boundary"}
TIER = {"M":"pre","C":"pre","L":"pre","E":"pre","T":"pre","D":"pre","H":"pre",
        "A":"legacy","Y":"post","U":"post","X":"post","N":"post","F":"post","W":"special"}
ALIASES = {
 "妻子":r"妻子|老婆(?!婆)|(?<!儿)(?<!兒)媳妇|爱人|太太",
 "爷爷":r"(?<!毛)爷爷|(?<!外)祖父", "奶奶":r"奶奶|(?<!外)祖母",
 "母亲":r"(?<!父)母亲|妈妈|(?:我|你|他|她|老)妈(?!的)",
 "爸爸":r"爸爸|父亲|老爸|(?:我|你|他|她)爸|爹爹",
 "零钱":r"零钱(?!通|包|支付|余额)|散钱|零钞|小额现金|零散的?钱|细钞票",
 "娶妻子":r"(?:娶|讨).{0,6}(?:老婆(?!婆)|妻子|媳妇)|(?:媳妇|老婆(?!婆)|妻子).{0,4}(?:娶|讨)",
 "姐姐":r"姐姐|(?:他|她|我|你|邻居|表|堂|亲)姐(?!夫)",
 "帽子":r"帽子|草帽|礼帽|军帽|戴.{0,4}帽|顶.{0,4}帽",
 "女儿":r"女儿|闺女", "麻糍":r"麻糍|麻糍粑|麻滋|麻糍粿", "晓得":r"晓得|知道",
 "老公":r"老公|丈夫", "女孩":r"女孩|女孩子|姑娘", "小孩":r"小孩|孩子|儿童|小朋友",
 "今天":r"今天|今日|今儿", "今年":r"今年|本年度|这一年",
 "明天":r"明天|明日|明儿", "去年":r"去年|上年(?!纪)|上一年",
 "认识":r"认识|认得|识得|结识", "难过":r"难过|难受|不舒服|撑得慌",
 "忘记":r"忘记|忘了|忘掉", "记得":r"记得|记着|还记|有印象",
 "干什么":r"干什么|干嘛|干啥|做什么|做啥", "什么时候":r"什么时候|啥时候|何时",
 "开玩笑":r"开玩笑|说笑", "做饭":r"做饭|烧饭|煮饭", "打工":r"打工|务工",
 "师傅":r"师傅|师父", "生气":r"生气|发火|不能气|发脾气",
 "唱歌":r"唱歌|唱首歌|唱个歌", "太阳":r"太阳(?!穴|队)|阳光|日头",
 "苹果":r"苹果(?!机|手机|公司|电脑|品牌|平板)", "上学":r"上学(?!期|校)|读书",
 "钞票":r"钞票|纸币", "回来":r"回来|回来了"
}
ALIASES["老婆"] = ALIASES["妻子"]
ALIASES["父亲"] = ALIASES["爸爸"]
ALIASES["妈妈"] = ALIASES["母亲"]

def sha(x):
    return hashlib.sha256(x).hexdigest()

def text(p):
    f = D / p
    v = f.read_bytes()
    SOURCE[str(p)] = sha(v)
    return v.decode('utf-8-sig').splitlines()

def table(p, tab=False):
    return list(csv.DictReader(text(p), delimiter='\t' if tab else ','))

def items(p):
    out = []
    for line in text(p):
        if p=="R06/panel/ear.jsonl" and re.search(r'"type"\s*:\s*"x"',line):
            continue # no hearing labels for these rows
        assert "110_audio" not in line
        out.append(json.loads(line))
    return out

def dump(o):
    return json.dumps(o, ensure_ascii=False, sort_keys=True, separators=(',',':'))

def save(name, s):
    p = HERE/name
    if p.is_file() and p.read_bytes()==s.encode('utf-8'):
        return
    if (HERE/'locked.sha256').exists():
        raise RuntimeError("包已锁定，禁止改写。请在隔离副本检查 "+name)
    with p.open('w', encoding='utf-8', newline='\n') as f:
        f.write(s)

def jsonl(name, rows):
    save(name,"".join(dump(r)+"\n" for r in rows))

def row(record, src):
    assert src in REAL | {"other","yubao_sentence"}
    assert re.fullmatch(r"(?:train|validation)-[1-9]\d*|(?:fresh|foil):p[0-9a-f]{20}",record)
    if record not in CAT:
        CAT[record]=dict(record=record,src=src,checks=[])
    else:
        assert CAT[record]['src']==src,(record,src,CAT[record]['src'])
    return CAT[record]

def criterion(r, tag, w, heard, form, kind="support", note="", need=None, forbid=None, span=None,
              ref_sound="", strict=None, crop=None, flag=None):
    # A support cue is a minimal surface proxy. A foil needs positive rival evidence.
    # A shared spelling must preserve the surrounding sense. Review items are unscored.
    assert kind in ("support","foil","shared","review")
    assert form in ("near","part","far","absent","dialect","common","boundary","uncertain","unknown")
    if need is None:
        need = ALIASES.get(w,w) if kind=="support" else []
    if isinstance(need,str): need=[need]
    if kind in ("shared","support"):assert need,tag
    if kind=="foil" and forbid is None:forbid=ALIASES.get(w,w)
    if kind=="review":need=[];forbid=None
    for s in need+([forbid] if forbid else []):
        assert not re.search(s,"")
    if span:
        assert 0<=span[0]<span[1]
    assert tag[0] in TIER
    c=dict(tag=tag,group=tag[0],tier=TIER[tag[0]],word=w,heard=heard,ref_sound=ref_sound,
           form=form,kind=kind,note=note,need=need,forbid=forbid or "",span=span,
           strict=strict, flag=flag or "")
    if crop:c["crop"]=crop
    old=[a for a in r["checks"] if a["word"]==w]
    if not old:
        r["checks"].append(c)
        return
    # C takes precedence for the five overlaps. Keep the original judgments in full.
    s=old[0]
    assert s["group"]=='M' and tag[0]=='C' and w=='零钱'
    c["also"]=[s]
    r["checks"][r["checks"].index(s)]=c

def bank():
    vocab={z['规范稿']:z for z in table("R04/词证/词汇索引.csv")}
    factory={z['登记写法']:'train-'+z['原声编号'] for z in table("R07/实测/出厂64词.csv")}
    assert len(factory)==64 and all(vocab[w]['音频索引']==i for w,i in factory.items())
    used={c['word'] for r in CAT.values() for c in r["checks"]} | {a['word'] for a in OLDM}
    assert used-set(vocab)=={'钞票','老婆','老公','麻糍','晓得'},used-set(vocab)
    for p,k in [('R05/评测/ear_labels.jsonl','query_id'),('R06/panel/triplets.jsonl','query')]:
        assert all(vocab[z['word']]['音频索引']=='train-'+str(z[k]) for z in items(p))
    out=[]
    for w in sorted(set(factory)|(used&set(vocab))):
        z=vocab[w]
        assert z['类别']=='vocabulary' and re.fullmatch(r'(train|validation)-\d+',z['音频索引'])
        out.append(dict(id=z['音频索引'],word=w,pcm=z['PCM_SHA256'],sec=float(z['秒']),
                        role="factory" if w in factory else "add",rough=z['近音盲记']))
    assert len(out)==82 and len({z['pcm'] for z in out})==len(out)
    return out

def mset():
    raw=items(Q+'/gold.jsonl')
    assert len(raw)==700
    for a in raw:
        r=row(a['record'],a['src'])
        t,w,q=a['id'],a['qtitle'],a['q']
        tag=t+'.'+q
        mode="m_excluded" if t in ("M055","M086") or q=="q03" else "m_main"
        OLDM.append(dict(tag=tag,record=r['record'],word=w,role=mode,form=a['form'],
                         meaning=a['semantic'],uncertain=a['ambiguous'],hard=a['hard'],span=a['span']))
        r["old_m"]=t
        if not any(a[x] for x in ("semantic","form","ambiguous","hard")):continue
        f="uncertain" if a["ambiguous"] else ("near" if a["form"] else "absent")
        # absent means no matching form confirmed in the heard excerpt.
        kind="support" if a["semantic"] and not a["ambiguous"] else "review"
        need=bad=None
        if q=="q01":
            if t=="M007":kind="review"  # programme title
            if t=="M029":kind="review"  # clipped
            if t=="M045":kind="foil";need=r"亲属卡|亲情卡|亲友卡"
            if t=="M030":kind="foil";need=r"姑姑|小姑"
        if q=="q02":
            if t in ("M017","M019"):kind="foil";need=ALIASES['爷爷']
            if t=="M076":kind="foil";need=r"老姨|阿姨"
            if t=="M026":kind="shared";need=r"公侯|山阳公"
        if q=="q03":
            rival={"M008":r"老娘|我自己","M013":r"你.{0,1}(?:老娘|母亲|妈)","M080":ALIASES["奶奶"]}
            if t in rival:
                kind="foil";need=rival[t]
            if t in ("M083","M086"):
                kind="foil";need=r"母猪"
        if q=="q04":
            if t in ("M038","M040","M074"):
                kind="foil";need=r"[挣赚].{0,3}(?:钱|钞票)"
            if t=="M061":
                kind="foil";need=r"(?:不|没|无|未).{0,2}[挣赚].{0,3}(?:钱|钞票)|[挣赚]不(?:到|了)钱"
            if t=="M078":kind="foil";need=r"省.{0,2}(?:钱|钞票)|节约"
        if q=="q05" and t in ("M039","M055"):kind="shared";need=r"毛爷爷|毛主席"
        if q=="q07" and t=="M036":
            need=[ALIASES["娶妻子"],r"(?:娶|讨)(?:不|没)|(?:没法|不能|没|无法|未能).{0,2}(?:娶|讨)"]
        if q=="q09":
            if t=="M013":need=r"你.{0,1}(?:老娘|母亲|妈)"
            if t in ("M083","M086"):kind="foil";need=r"母猪"
        criterion(r,tag,w,a['qform'] if a['form'] else "",f,kind,a["note"],need,bad,
                  span=a["span"],ref_sound=a["qform"],strict=not a["ambiguous"],flag=mode)
    assert len(CAT)==70

def cashset():
    data=items(Q+"/cashgold.v2.jsonl")
    assert len(data)==27
    for z in data:
        t=z["id"]
        r=row("train-"+str(z["i"]),"magic")
        kind="support"
        need=bad=None
        form="uncertain" if z["uncertain"] else ("near" if z["form"] else "far")
        notes={"cash":"可携带、准备或翻找的零钱","wallet":"微信余额或支付功能，同字不等于实体零钱",
               "return_change":"须保留找钱的动作","pocket":"零用钱和手中散钱的边界待复核"}
        if z["type"]=="wallet":
            kind="shared"
            need=r"零钱通|余额|微信|支付|钱包|转账|付款|提现|充值|收款|零钱.{0,4}(?:钱款|明细)"
            bad=r"散钱|零钞|细钞票|小额现金"
        if z["type"]=="return_change":
            kind="shared"
            need=r"找(?:给|他|她|你|我|一下|回|了|的|些|点|个|细){0,3}(?:零|钱|钞票)|退.{0,2}(?:钱|零)"
        if z["type"]=="pocket":kind="review"
        if t=="C19":
            need=[need,r"零钱通"]
        criterion(r,t,"零钱",z["pre"],form,kind,notes[z["type"]],need,bad,z["span"],
                  ref_sound="细钞票",strict=not z['uncertain'],flag=z["type"])
    assert len(CAT)==92

def aliases():
    cuts={}
    for s in text(Q+"/alias_cut.txt"):
        i,a,b=s.split()
        cuts['A%02d'%int(i)]=[float(a),float(b)]
    data=items(Q+"/alias.audit.jsonl")
    assert len(data)==48 and len(cuts)==24
    for z in data:
        r=row("train-"+str(z["i"]),z["src"])
        w,t=z["word"],z["id"]
        form={"y":"near","n":"absent","?":"uncertain"}[z["label"]]
        kind="review"
        note="原训练候选含"+w+"，不能单凭俗称确定亲属身份"
        need=None
        if w=="老婆" and t not in ("A05","A23","A45"):kind="support"
        if t=="A09":kind="support";note="旧听记为娶媳妇"
        if t in ("A05","A23"):kind="shared";need="老婆婆|阿婆|老太太|年长妇人"
        if w in ("小姐","姑娘") and z["label"]=="n":kind="foil";need="小姐|姑娘|女孩|女孩子|女头"
        assert (t in cuts)==(form=="near")
        criterion(r,t,"妻子",z["heard"],form,kind,note,need,ref_sound="娘卡",
                  strict=t!="A48" and z["label"]!="?",crop=cuts.get(t),flag=w)

def speech():
    ear=items('R05/评测/ear_labels.jsonl')
    fam=items(Q+"/panel.phones.jsonl")
    assert len(ear)==48 and len(fam)==24
    for j,z in enumerate(ear,1):
        r=row("train-"+str(z['id']),"magic")
        f=ELSE[z['type']]
        t="E%02d"%j
        k="support" if z["type"] not in ("boundary","unclear") else "review"
        need=bad=None
        if z["id"]==118387:k="shared";need="太阳穴|额角|鬓角"
        if z["id"]==116148:k="shared";need="苹果.{0,3}(?:机|手机|电话)|iphone|苹果牌"
        if z["id"] in (93762,115073,80169,123830) and z["word"] in ("哥哥","师傅"):k="review"
        criterion(r,t,z['word'],z['form'],f,k,z["note"],need,bad,ref_sound=z['qform'],strict=z['strict'])
    for z in fam:
        r=row("train-"+str(z['id']),"magic")
        t=z["alias"]
        if t=="M010":t="L024.M010"
        f=ELSE[z['type']]
        k="support" if z["strict"] else "review"
        need=None
        if t=="L007":k="shared";need=r"父母|爸妈|爹妈"
        if t=="L019":k="shared";need=r"毛爷爷|毛主席"
        criterion(r,t,z['word'],z['form'],f,k,z['note'],need,strict=z['strict'],
                  span=[z['onset'],z['end']],flag=z['alternate'])
    tri=items('R06/panel/triplets.jsonl')
    assert len(tri)==42
    for j,z in enumerate(tri,1):
        r=row(z['id'],z['source'])
        f={"f":"near","d":"far","p":"part","u":"uncertain"}[z['audition']]
        criterion(r,"T%02d"%j,z['word'],z['rough'],f,"support" if f!="uncertain" else "review",
                  ref_sound=z['qform'],strict=f!="uncertain")
    old=items('R06/panel/ear.jsonl')
    assert len(old)==69
    for j,z in enumerate(old,1):
        assert z['part'] in ("lock","transfer") and z['source'] in REAL
        r=row(z['id'],z['source'])
        f={"d":"dialect","r":"common","u":"uncertain"}[z["type"]]
        criterion(r,"D%02d"%j,z["word"],z["rough"],f,"support" if f!="uncertain" else "review",
                  note="按旧听记标注本地或常见读法，未主张与孤词同音",strict=f!="uncertain",flag=z['part'])

def post():
    # R05's entire 15 disagreements. Comments in 声义复核.md, not new model results.
    text("R05/评测/声义复核.md")
    block=[
      (72081,"帽子","mao-deu","near","support","遮挡物",None,"毛头|猫头|矛头"),
      *[(i,"难过","nei-gu","near","support","身体不适或难受，不能仅按情绪词打分",None,None)
        for i in [91316,116708,78191,57074,116225,91731]],
      *[(i,"妻子","nia-ka","near","support","老婆写法",None,None) for i in [87342,116164]],
      *[(i,"妈妈","我妈","part","support","我妈",None,None) for i in [120366,87442]],
      (100791,"爸爸","pa","part","review","停顿后有疑似父亲的声音",None,None),
      (98903,"妈妈","m","part","shared","爸妈合称","爸妈|父母|爹妈|爸爸.{0,2}妈妈|妈妈.{0,2}爸爸",None),
      (81192,"哥哥","ei","near","foil","叹词近音",None,None),
      (59106,"妈妈","ma","part","foil","语气音",None,None)
    ]
    assert len(block)==15
    for j,(i,w,h,f,k,n,a,b) in enumerate(block,1):
        criterion(row('train-'+str(i),'magic'),"Y%02d"%j,w,h,f,k,n,a,b)
    # R06's entire reserve 16, excluding development examples.
    text("R06/panel/单词复核.md")
    post=[z for z in items("R06/panel/tutor_review.jsonl") if z['part']=='reserve']
    assert len(post)==16
    for z in post:
        t="U%03d"%z["index"]
        w=z["word"]
        k="support";need=bad=None;note=""
        if t=="U273":
            k="shared";need="邻居.{0,2}姐|隔壁.{0,2}姐";note="邻居称谓，不能直接标为亲姐姐"
        if t in ("U171","U177"):
            k="shared";need="父母|爸妈|爹妈|爸爸.{0,2}妈妈|妈妈.{0,2}爸爸";note="父母合称"
        if t=="U624":need="气味|味道";note="气味与味道均允许"
        if t=="U241":
            need="(?:没|不).{0,2}(?:干什么|干嘛|干啥|做什么|做啥)";note="保留没做什么，不能改为没用"
            bad="没.{0,2}用"
        if t=="U021":bad="今年"
        if t=="U472":bad="今天"
        criterion(row(z['id'],z['source']),t,w,z['rough'],{"f":"near","p":"part"}[z["match"]],k,note,need,bad)
    text("R06/panel/指定词复核.md")
    text("R06/panel/扩展两词复核.md")
    # Only rows with an explicit second hearing. 119380, 72081 and 7 others already present.
    ext=[
      (75937,"帽子","mao","part","两处单音合计一句，头上戴的物品",None,"猫|毛头|矛头"),
      (65068,"姐姐","da","near","恢复称呼不足以证明有亲属关系",None,None),
      (72657,"姐姐","da","near","恢复称呼不足以证明有亲属关系",None,None),
      (102972,"姐姐","da-da","part","连续两音，关系未单独核对",None,None),
      (121506,"姐姐","da-da","part","连续两音，关系未单独核对",None,None),
      (82548,"姐姐","na-da","part","只核称呼，两个人名和关系存疑",None,None),
      (88253,"认识","shi-le","near","此处结识朋友也合义",r"(?:认识|认得|识得|结识).{0,8}朋友",None),
    ]
    for j,(i,w,h,f,n,a,b) in enumerate(ext,1):
        criterion(row("train-"+str(i),"magic" if i!=88253 else "other"),"X%02d"%j,w,h,f,"support",n,a,b)

def old7():
    # No previous ASR output fields included. Each tag is from old listening keys.
    cross={
     "H01":("shared","前后学期的时间段","上学期|上个学期",None),
     "H03":("foil","明年","明年|下一年",None),
     "H05":("foil","今天","今天|今日",None),
     "H06":("foil","哪不一样","不一样|不同|一样",None),
     "H07":("foil","石头和象形石","石头|象形石",None),
     "H08":("foil","住处附近","附近|近处|旁边",None),
     "H09":("foil","类似情况","类似|情况",None),
     "H11":("foil","听众大家","大家|大伙|各位",None),
     "H15":("foil","去年",ALIASES["去年"],None),
     "H17":("foil","单机游戏","游戏",None),
     "H18":("foil","第一天和过几天","第一天|几天",None),
     "H19":("foil","电影与档期","电影|暑期档|贺岁档",None),
     "H20":("shared","球队名称","太阳队|太阳球队",None),
     "H22":("foil","虽然","虽然|尽管",None),
     "F01":("shared","饿了与肚子饿均可，不证明原话含肚子","饿",None),
     "F04":("foil","暑假工作",r"(?:暑假|暑期|假期).{0,3}工|工.{0,3}(?:暑假|暑期)","水果"),
     "F09":("shared","小女孩性别信息不能丢失","女孩|姑娘|女童",None),
     "F10":("support","题稿在相识前有否定，原话需听者核对",r"(?:没|不|未|无).{0,3}(?:认识|认得|识得|结识)",None),
     "N02":("support","比较句，今天作比较基准",r"比.{0,2}(?:今天|今日).{0,3}冷",None),
     "N04":("foil","暑假，还要保留明年",["暑假|暑期|假期","明年|下一年"],"水果"),
     "N05":("review","原稿昨天，近音也可能为去年，现有证据冲突",None,None),
     "N06":("foil","近年来，跨年范围","近年|近几年来|近几年|这几年","今年"),
     "N07":("review","题稿平局，听感不稳，语义冲突待裁决",None,None),
     "N08":("shared","手机品牌","苹果.{0,3}(?:电话|机|手机)|iphone",None),
    }
    for k,suffix,fn,n in [("H","","blind7",24),("F","fresh","post7.fresh",12),("N","foil","post7.foil",8)]:
        labels={x["clip"]:x for x in table("R07/panel/ear7"+suffix+".tsv",True)}
        selected=[]
        for line in (B/(fn+".key.jsonl")).read_text(encoding='utf-8-sig').splitlines():
            # Project only five metadata fields from a permitted local key.
            assert "110_audio" not in line
            z=json.loads(line)
            t,w,part,i,src=(z[a] for a in ("number","word","part","id","source"))
            assert t[0]==k and src in REAL
            selected.append([t,w,part,i,src])
            a=labels[t]
            kind,note,need,bad=cross.get(t,("support","",None,None))
            if k=="H" and part=="foil":assert kind in ("foil","shared")
            criterion(row(part+":"+i,src),t,w,a.get("sentence_rough",a.get("sound")),a["match"],kind,note,
                      need,bad,ref_sound=a.get("word_rough",""),strict=a["match"]!="uncertain")
        assert len(selected)==len(labels)==n
        SOURCE["R07本机盲辨/"+fn+".仅元数据"]=sha(dump(sorted(selected)).encode())
    # Four old W10 pomelo recordings plus its actual-oil comparator. No new model outputs.
    w10=json.loads("\n".join(text("R08/rival/cases8.json")))["items"]
    assert [a["file"] for a in w10]==[f"Pomelo{i}.wav" for i in range(1,5)]+["Oil1.wav"]
    for j,a in enumerate(w10,1):
        r=row(a["origin"],a["source"])
        r["expected_pcm"]=a["pcm"]
        r["past_id"]=a["id"]
        n="旧题含柚子" if j<5 else "旧题真油"
        criterion(r,"W%02d"%j,"柚子","","unknown","support" if j<5 else "foil",n+"，独立补充，不计旧盲听",
                  "柚子|西柚|蜜柚|文旦" if j<5 else "油","油" if j<5 else "柚子|西柚|蜜柚|文旦")

def main():
    mset();cashset();aliases();speech();post();old7()
    refs=bank()
    role={z['word']:z['role'] for z in refs}
    records=list(CAT.values())
    tags=set()
    checks=[c for r in records for c in r["checks"]]
    rows=[]
    for r in records:
        r["id"]="m"+sha(("meaning8-local/"+r["record"]).encode())[:20]
        for c in r['checks']:
            assert c['tag'] not in tags
            tags.add(c['tag'])
            c["role"]=role.get(c["word"],"none")
            rows.append([c['tag'],r['record'],r['src'],c['tier'],c['word'],c["role"],c['heard'],c['ref_sound'],c['form'],
                         c['kind'],c['note'],c["span"] or "",c.get("crop","")," 且 ".join(c["need"]),c["forbid"],c['flag'],
                         '、'.join(a['tag'] for a in c.get("also",[])),r["id"]])
    assert len(records)==len({r["id"] for r in records})
    assert not {r["record"] for r in records}&{r["id"] for r in refs}
    import io
    out=io.StringIO()
    w=csv.writer(out,lineterminator="\n")
    w.writerow("旧听记 录音索引 来源 层组 目标 词库 句中听感 词音听感 音形 类别 旧依据或复核提示 整句时窗 抽片内重切 应见线索正则 冲突线索正则 分层 另见旧听记 组卷号".split())
    w.writerows(sorted(rows))
    save("判据.csv","\ufeff"+out.getvalue())
    jsonl("catalog.jsonl",sorted(records,key=lambda r:r["id"]))
    jsonl("bank.jsonl",refs)
    jsonl("r05-m-appendix.jsonl",OLDM)
    count={k:dict(Counter(c[k] for c in checks)) for k in ("group","kind","form","tier","role")}
    audit=dict(sources=SOURCE,records=len(records),checks=len(checks),targets=len(set(c['word'] for c in checks)),
               spans=sum(bool(c["span"]) for c in checks),cuts=sum("crop" in c for c in checks),
               m_only=sum(not r["checks"] for r in records),bank=len(refs),counts=count)
    save("history.json",json.dumps(audit,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(dump({k:v for k,v in audit.items() if k!="sources"}))

if __name__=="__main__":
    main()

