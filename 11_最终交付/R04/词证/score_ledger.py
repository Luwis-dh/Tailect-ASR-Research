"""Join the frozen R04 readout onto the complete ledger. No other prediction path accepted."""
from pathlib import Path as P
from collections import Counter,defaultdict
import re,hashlib,csv,gzip,json
D=P(__file__).resolve().parent
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def normalize(t):return ''.join(c for c in re.sub(r'\[.*?\]','',t) if c.isalnum())
def edit(a,b):
    z=list(range(len(b)+1))
    for i,x in enumerate(a):
        n=[i+1]
        for j,y in enumerate(b):n.append(min(n[-1]+1,z[j+1]+1,z[j]+int(x!=y)))
        z=n
    return z[-1]
def safe(v):
    return "'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v
def emit(name,records):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        for r in records:w.writerow({k:safe(v) for k,v in r.items()})
assert digest(D/'reference_frames.json')=='c9d83e845ca0b5855455aaa91ac66c7d9c1df3b63e6bc4d0c40130c6f4523986'
assert digest(D/'ancestry.json')=='d432e908b13e834aefb06eb095745c0a42919b77ea43d8c3a484a1a32a388a2f'
lineage=read(D/'ancestry.json')
frames=read(D/'reference_frames.json')
m=read(D/'checks.json')
path=D/'语保逐条证据.csv'
assert digest(path)==m[path.name]
with path.open('r',encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
raw=json.load(gzip.open(D/'scores.json.gz'))
assert raw['script']==digest(D/'extract_scores.py')
res=raw['rows']
assert Counter(x['group'] for x in res.values())=={'inventory':1875,'replay':42,'hold':71}
assert 'validation-637' not in res
assert len(rows)==2170 and {r['音频索引'] for r in rows}>=res.keys()
groups={'inventory':'训练原录','replay':'开发回放','hold':'其余验证'}
types={'word':'字','vocabulary':'词','sentence':'句'}
display={'old_hyp':'guard51','f1_hyp':'F1','ctc':'CTC','hyp':'R04'}
aud=[]
stats=defaultdict(list)
def note_text(z):
    q=f"{z['target']}（{z['source']} {z['start']:.2f}–{z['end']:.2f}s）"
    if z.get('word')!=z['target']:q+=' '+z['word']
    return q+' '+z['meaning']
for idx,r in enumerate(rows,2):
    key=r['音频索引']
    if key.startswith('test'):continue
    t=r['规范稿']
    assert normalize(r['原题面'])==t
    ty=types[r['类别']]
    z=res.get(key)
    if z:
        g=groups[z['group']]
        assert (g=='开发回放')==bool(r['旧开发编号'])
        status=z['status']
    else:
        g='未跑'
        if key=='validation-637':status='跨集增益副本隔离'
        elif r['文件名'].startswith('yubao_vocabulary_'):status='增益副本另列'
        elif ty=='句':status='训练句不在回放组'
        elif r['F1本阶段调度次数']=='0':status='不在许可训练清单'
        else:raise AssertionError(key)
    enrolled=(g=='训练原录' and ty=='词') or (g=='开发回放' and ty=='词' and len(t)>=2)
    assert enrolled==(key in frames)
    valid=7<=frames.get(key,0)<=110
    eligible=valid and len(t)>1
    j2,c1,f1=lineage.get(key,(0,0,0))
    assert f1==int(r['F1本阶段调度次数'])
    view=dict(题面=r['原题面'],规范稿=t,类型=ty,分组=g,状态=status,登记来源=('训练' if g=='训练原录' else '开发') if enrolled else '',
              音频索引=key,旧开发编号=r['旧开发编号'],证据表行=idx,近音盲记=r['近音盲记'],语境候选=r['题面语境候选'],
              模板帧数=frames.get(key,''),频谱可触发=int(eligible),J2调度=j2,C1调度=c1,F1调度=f1,三阶段累计=j2+c1+f1,训练同稿=r['F1训练同稿数'],长稿包含=r['F1训练长稿包含数'])
    hit={}
    edits={}
    for src,name in display.items():
        v=normalize(z[src]) if z else ''
        view[name]=z[src] if z else ''
        view[name+'同稿']=hit[name]=int(v==t) if z else ''
        view[name+'字差']=edits[name]=edit(t,v) if z else ''
    notes=z['notes'] if z else []
    changed=bool(z and normalize(z['hyp'])!=normalize(z['old_hyp']))
    corrected=changed and hit['R04']==1
    damaged=changed and hit['guard51']==1
    rel='恢复同稿' if corrected else '丢失同稿' if damaged else '改后仍异稿' if changed else '无字面变化' if z else ''
    tags={normalize(n['target'])for n in notes}
    spec={normalize(n['target'])for n in notes if '频谱检索' in n['source']}
    view.update(相对旧稿=rel,有提示=int(bool(notes)) if z else '',提示含本题=int(t in tags) if z else '',
                额外提示='、'.join(sorted(tags-{t})),频谱含本题=int(t in spec) if z else '',
                提示明细=' ｜ '.join(note_text(n)for n in notes),风险=r['风险'],音频指纹=r['PCM_SHA256'],
                预测指纹=z['sha256'] if z else '')
    if spec:assert eligible or spec!={t}
    aud.append(view)
    if not z:continue
    assert all(0<=n['start']<=n['end']<=float(r['秒'])+.002 for n in notes)
    data=dict(key=t,total=len(t),hits=hit,edit=edits,complete=int(z['complete']),change=int(changed),up=int(corrected),down=int(damaged),anynotes=int(bool(tags)),notes=int(t in tags),extra=int(bool(tags-{t})),spec=int(t in spec),diff=hit['R04']-hit['guard51'])
    slices=['全组',ty]
    if ty=='词':slices.append('多字词' if len(t)>1 else '单字词')
    if ty!='句':slices.append('字和词')
    if eligible:slices.append('频谱具备触发条件')
    if g=='训练原录' and ty=='词':
        slices.append('词·无J2或C1接触' if j2+c1==0 else '词·有J2或C1接触')
    if ty=='词' and len(t)>1 and enrolled and not eligible:slices.append('已登记多字词模板过长或过短')
    if g=='其余验证' and ty=='词':slices.append('词·训练有同稿' if int(r['F1训练同稿数']) else '词·训练无同稿')
    for sl in slices:stats[g,sl].append(data)
assert len(aud)==2055 and sum(bool(x['登记来源']) for x in aud)==1014
def groupstats(g,sl,a):
    count=Counter(x['key'] for x in a)
    b=dict(分组=g,类别=sl,文件数=len(a),题面数=len(count),总字数=sum(x['total']for x in a),完成=sum(x['complete']for x in a))
    for name in display.values():
        b[name+'同稿']=sum(x['hits'][name]for x in a)
        b[name+'题面等权百分比']=round(100*sum(x['hits'][name]/count[x['key']] for x in a)/len(count),2)
        b[name+'字差']=sum(x['edit'][name] for x in a)
    b.update(改动=sum(x['change'] for x in a),恢复同稿=sum(x['up']for x in a),丢失同稿=sum(x['down']for x in a),有提示=sum(x['anynotes']for x in a),提示含本题=sum(x['notes']for x in a),提示含其他=sum(x['extra']for x in a),频谱含本题=sum(x['spec']for x in a))
    # Wilson interval for a row-level event rate. Descriptive only for dependent recordings.
    for col,events in [('同稿',b['R04同稿']),('改动',b['改动']),('丢失',b['丢失同稿'])]:
        n=len(a)
        z=1.95996398454
        center=(events+z*z/2)/(n+z*z)
        delta=z*(events*(n-events)/n+z*z/4)**.5/(n+z*z)
        b['R04'+col+'率95区间百分比']=f'{max(0.,center-delta)*100:.2f}–{min(1.,center+delta)*100:.2f}'
    return b
by=[groupstats(g,s,stats[g,s]) for g in groups.values() for s in ('全组','字和词','字','词','单字词','多字词','词·训练有同稿','词·训练无同稿','词·无J2或C1接触','词·有J2或C1接触','频谱具备触发条件','已登记多字词模板过长或过短','句') if (g,s) in stats]
emit('冻结版逐条增补.csv',aud)
emit('冻结版分组.csv',by)
for x in by:
    if x['类别']=='全组':print(x)
print(Counter(x['状态'] for x in aud))
(D/'frozen_ledger.json').write_text(json.dumps(dict(script=raw['script'],frozen=raw['frozen'],hashes={p:digest(D/p)for p in ['ancestry.py','ancestry.json','check_templates.py','reference_frames.json','语保逐条证据.csv','scores.json.gz','score_ledger.py','冻结版逐条增补.csv','冻结版分组.csv']}),indent=2,ensure_ascii=False),encoding='utf8')
