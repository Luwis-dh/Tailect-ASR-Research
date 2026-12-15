"""Prespecified historical diagnostic only. Input words are semantic aliases, never arbitrary names."""
import re
# Original label, user-facing meaning, conservative alternatives for local/whole-sentence review.
TEACH={
'妻子':'老婆','妈妈':'母亲','爸爸':'父亲','爷爷':'祖父','女孩':'姑娘','太阳':'日头',
'高兴':'开心','生气':'恼火','垃圾':'废弃物','零钱':'小面额现金','拉肚子':'腹泻','肚子疼':'腹痛'}
RIVALS=[('妈妈','爸爸'),('高兴','生气'),('拉肚子','肚子疼'),('妻子','女孩'),('爷爷','太阳'),('零钱','垃圾')]
PAIR={a:b for x,y in RIVALS for a,b in ((x,y),(y,x))}
assert set(PAIR)==set(TEACH) and all(PAIR[PAIR[w]]==w!=PAIR[w] for w in PAIR)
assert len(TEACH)==len(set(TEACH.values()))==12
assert not set(''.join(TEACH)) & set(''.join(TEACH.values()))
assert all(re.fullmatch('[一-鿿]{2,8}',x) for x in TEACH.values())
assert all(a not in b for a in TEACH.values() for b in TEACH.values() if a!=b)
BASE={
'妻子':['妻子','老婆','太太'],'妈妈':['妈妈','母亲'],'爸爸':['爸爸','父亲','老爸'],
'爷爷':['爷爷','祖父'],'女孩':['女孩','女孩子','姑娘'],'太阳':['太阳','日头'],
'高兴':['高兴','开心'],'生气':['生气','恼火','发火'],'垃圾':['垃圾','废弃物'],
'零钱':['零钱','散钱','小面额现金','零钞','细钞票'],'拉肚子':['拉肚子','腹泻'],
'肚子疼':['肚子疼','肚子痛','腹痛']}
# scope -> old hearing code. No test data or current machine decisions enter the list.
SCOPE={
'core':'L002 L020 L024.M010 M018.q01 M071.q01 L011 L016 H16 E41 L006 E11 E12',
'already':'M015.q01 M020.q01 M068.q01 M081.q01',
'marry':'M033.q01 M036.q01 M077.q01',
'form':'E07 T11 T34 E20 M048.q05',
'gloss':'C14',
'unknown':'M062.q01 E48'}
PRE={tag:k for k,g in SCOPE.items() for tag in g.split()}
assert len(PRE)==27
CASH_WALLET='C02 C03 C04 C05 C08 C10 C11 C15 C16 C18 C19 C23 C24 C25 C26'.split()
CHANGE='C12 C17 C21 C27'.split()
# The specified alternative clue must survive. Simply suppressing a label is insufficient.
NEGATIVES={}
def add(tags,key,need,avoid,role):
    for k in tags.split():
        assert k not in NEGATIVES
        NEGATIVES[k]=(key,need,avoid,role)
add(' '.join(CASH_WALLET),'零钱',r'零钱通|余额|微信|支付|钱包|转账|付款|提现|充值|收款|零钱.{0,4}(?:钱款|明细)',
    r'小面额现金|小额现金|散钱|零钞|细钞票','account')
add('M038.q04 M040.q04 M074.q04','零钱',r'[挣赚].{0,3}(?:钱|钞票)',r'小面额现金|零钱|散钱|零钞|细钞票','earn')
add('M061.q04','零钱',r'(?:不|没|无|未).{0,2}[挣赚].{0,3}(?:钱|钞票)|[挣赚]不(?:到|了)钱',
    r'小面额现金|零钱|散钱|零钞|细钞票','earn')
add('M078.q04','零钱',r'省.{0,2}(?:钱|钞票)|节约',r'小面额现金|零钱|散钱|零钞|细钞票','save')
add('E08','太阳',r'太阳穴|额角|鬓角',r'日头','body')
add('H20','太阳',r'太阳队|太阳球队',r'日头','sport')
add('M030.q01','妻子',r'姑姑|小姑',r'老婆(?!婆)|妻子|太太','relative')
add('M045.q01','妻子',r'亲属卡|亲情卡|亲友卡',r'老婆(?!婆)|妻子|太太','card')
add('M008.q03','妈妈',r'老娘|我自己',r'母亲|妈妈|婆婆','self')
add('M080.q03','妈妈',r'奶奶|(?<!外)祖母',r'母亲|妈妈|婆婆','elder')
add('M076.q02','爷爷',r'老姨|阿姨',r'祖父|爷爷|公公','elder')
add('L019','爷爷',r'毛爷爷|毛主席',r'祖父','title')
assert len(NEGATIVES)==28
def aliases(w,t,kind):
    if kind=='marry':return ['媳妇','老婆','妻子']
    if kind=='form' and w=='爷爷':return ['爷爷奶奶','祖父祖母']
    return BASE[w]
def anchor(w,kind,ref):
    query='媳妇' if kind=='marry' else '老婆' if kind=='already' else '女孩子' if w=='女孩' and kind=='form' else '爷爷奶奶' if w=='爷爷' and kind=='form' else w
    assert ref.count(query)==1
    a=ref.index(query);b=a+len(query)
    return a,b,query,aliases(w,ref,kind)
def permitted(w,t):
    # Broad support mask only. It never creates a true positive.
    rx={
    '妻子':'妻子|老婆(?!婆)|媳妇|太太|爱人|夫人|配偶',
    '妈妈':'妈妈|母亲|娘|我妈|他妈|你妈|她妈|爸妈|父母|双亲',
    '爸爸':'爸爸|父亲|阿爸|我爸|他爸|你爸|她爸|爹|爸妈|父母|双亲',
    '爷爷':'爷爷|祖父|阿公|公公','女孩':'女孩|女儿|丫头|姑娘|闺女|女娃',
    '太阳':'太阳|日光|阳光|日头','高兴':'高兴|开心|愉快|喜悦|快乐',
    '生气':'生气|发火|愤怒|恼火|动怒|发脾气','垃圾':'垃圾|废弃物|废品|废物',
    '零钱':'零钱|现金|零钞|小钱|散钱|细钞票|找零|零钱通',
    '拉肚子':'拉肚子|腹泻|拉稀|闹肚子','肚子疼':'肚子疼|肚子痛|腹痛|肚疼|肚痛|腹部疼痛'}
    return bool(re.search(rx[w],t))
def avoid_compound(w,t):
    return bool(re.search({
    '妻子':r'妻子儿女|夫妻子|弃妻子','妈妈':r'妈妈咪|妈妈桑|后妈妈|妈妈的妈妈',
    '爸爸':r'爸爸妈妈|爸爸的爸爸|爸爸去哪儿','爷爷':r'老爷爷|毛爷爷|太爷爷|爷爷奶奶|爷爷辈',
    '女孩':r'女孩子|小女孩|姑娘','太阳':r'太阳穴|太阳队|太阳能|太阳镜|太阳花|太阳伞|太阳系|太阳帽|小太阳|太阳光',
    '高兴':r'兴高兴|高高兴兴|高兴奋','生气':r'生气勃勃|有生气|没生气|毫无生气|养生气|学生气|书生气|一生气',
    '垃圾':r'垃圾[桶袋箱场站堆车筒人佬]|垃圾食品|垃圾话|垃圾邮件|垃圾短信|垃圾分类|垃圾股|垃圾软件',
    '零钱':r'零钱通|微信|余额|找零|支付|零用钱|零钱包|钱包',
    '拉肚子':r'肚子[疼痛]|腹痛|腹泻','肚子疼':r'拉肚子|腹泻|腹痛'}[w],t))
def spelled(w,t):
    rx={'妈妈':r'(?<!父)母亲','爷爷':r'(?<!外)祖父','妻子':r'老婆(?!婆)',
        '女孩':r'姑娘(?!子)','高兴':r'开心(?!果)','爸爸':r'(?<!祖)父亲'}
    return bool(re.search(rx.get(w,re.escape(TEACH[w])),t))

