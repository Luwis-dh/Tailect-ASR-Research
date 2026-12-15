"""Generate the local R04 inventory, one row per item. No audio uploads or prediction calls."""
import csv,re,json,gzip,hashlib,unicodedata,collections
from pathlib import Path as P
D=P(__file__).resolve().parent
project=D.parents[2]
blind=project/'06_实验记录/R03/blind_words'
questions=project.parent/'data/wuyi/语言保护工程'
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(t):return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',t.lower()))
assert digest(D/'inventory.json.gz')=='4552f0275444f36854facf599e0db9e71e674b2c198d04b9633803296325bf44'
assert digest(D/'acoustic.json')=='65175abe0cd1a734fc11b4179ce0c25f85349c4d05466435ff7705fd946b9046'
a=json.load(gzip.open(D/'inventory.json.gz'))['rows']
b=read(D/'acoustic.json')['features']
d={x['uid']:x for x in a}
assert len(d)==len(a)==4722 and not any('ref' in x for x in a if x['inner']=='scene')
dups=read(D/'duplicate.json')
assert len(dups)==11 and all(x['rho']>=.99999999 for x in dups)
def tag(x):return str(x['split'])+'-'+str(x['i'])
matched={}
for z in dups:
    u,v=z['u'],z['v']
    matched[u]=tag(d[v])
    matched[v]=tag(d[u])
panel=read(blind/'panel.json')['display']
alias={r['pcm']:r['alias']for r in read(blind/'draw.json')['cards']}
checks=read(blind/'R03_words_observation.json')
for file,sha in checks['files'].items():assert digest(blind/file)==sha
assert checks['draw']==digest(blind/'draw.json')
notes={o:read(blind/(o+'.json')) for o in 'ABC'}
q=collections.defaultdict(list)
manifest={}
for typ,prefix in [('vocabulary','3'),('word','1'),('sentence','4')]:
    p,=questions.glob(prefix+'*/*.csv')
    manifest[p.name]=digest(p)
    with p.open(encoding='gb18030',errors='replace',newline='') as f:
        rows=list(csv.reader(f))[1:]
    for r in rows:
        k=norm(re.sub('(?:^|。|？)[ab]\\.','',r[2]))
        if k:
            q[typ,k].append((r[1],r[3] if typ=='vocabulary' else ''))
keys=collections.defaultdict(list)
for x in a:
    if x['inner']!='scene':keys[x['key']].append(x)
def emit(file,rows):
    with (D/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v) for k,v in r.items()})
rows=[]
for x in sorted(a,key=lambda x:(x['inner'],x.get('name',''))):
    uid=x['uid']
    ty=x['inner']
    if ty=='scene':continue
    k=x['key']
    wi=alias.get(x['pcm'],'')
    ca=q[ty,k]
    spans=b.get(uid,{}).get('regions',[])
    risk=[]
    if len(ca)>1:risk.append('调查题面有多个候选义项')
    if len(spans)>1:risk.append('多声团，核查连读、重复、提示或异说')
    if uid in matched:risk.append('增益副本')
    if not ca:risk.append('跨点题面未匹配')
    if ty=='word':risk.append('字音不等于词义')
    if x['split']=='test':risk.append('旧测仅库存')
    if wi:risk.append('已看开发')
    r=dict(类别=ty,音频索引=tag(x),来源编号=uid,原题面=x['ref'],规范稿=k,
        天台方言本字='待核',调查题号候选=' / '.join(i for i,h in ca),
        题面语境候选=' / '.join(i+' '+h for i,h in ca if h),
        近音盲记=' ｜ '.join(o+' '+t[wi] for o,t in notes.items() if wi in t),旧开发编号=wi,
        **{version:panel.get(wi,{}).get(version,'')for version in ['v51','F1','F2','r02','base','vcontrol','E3','EC0','E5']},
        同稿其他录音=' / '.join(tag(u) for u in keys[k] if u!=x),
        增益副本对应=matched.get(uid,''),风险=' ｜ '.join(risk),
        待核场景='独立同义新录、换人、新句、对话、近音反例',
        F1本阶段调度次数=x['f1'],V51训练暴露='未知',F1训练同稿数=x.get('exact',''),
        F1训练长稿包含数=sum(x['in_long'].values()) if 'in_long'in x else '',
        F1训练长稿分源=json.dumps(x['in_long'],ensure_ascii=False) if 'in_long'in x else '',
        长稿magic说话人ID数=x.get('magic_spk',''),秒=x['sec'],
        声团毫秒区间=' / '.join(f'{l}–{h}' for l,h in spans),
        标记='|'.join(x['flags']),文件名=x['name'],PCM_SHA256=x['pcm'])
    rows.append(r)
assert len(rows)==2170 and sum(bool(x['旧开发编号']) for x in rows)==42
emit('语保逐条证据.csv',rows)
emit('词汇索引.csv',[r for r in rows if r['类别']=='vocabulary' and r['文件名'].startswith('yubao_sentence_')])
emit('增益副本.csv',[dict(录音甲=tag(d[t['u']]),录音乙=tag(d[t['v']]),样本数=t['n'],异样本数=t['different'],相关系数=t['rho']) for t in dups])
for p in [D/'inventory.json.gz',D/'acoustic.json',D/'duplicate.json',*sorted(D.glob('*.py')),*sorted(D.glob('*.csv')),blind/'draw.json',blind/'panel.json',blind/'R03_words_observation.json']:
    manifest[p.name]=digest(p)
(D/'checks.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
print(len(rows),collections.Counter(r['类别'] for r in rows),sum(bool(r['v51']) for r in rows))
