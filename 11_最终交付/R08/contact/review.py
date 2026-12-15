"""Offline audit of redacted contact outputs, historical cross-check and CSV export.
Python standard library. Reads neither recordings nor recognition outputs.
"""
from pathlib import Path
import hashlib,csv,io,json,sys,statistics,ast
D=Path(__file__).resolve().parent
M=D.parent/'meaning'
def read(file):return json.loads((D/file).read_text('utf8'))
def digest(file):return hashlib.sha256((D/file).read_bytes()).hexdigest()
def unpack():
    for file in D.glob('*.py'):ast.parse(file.read_bytes())
    r=read('result.json');m=read('movement.json');w=read('places.json');q=read('subset.json');ex=read('exchange.json')
    assert all(digest(k)==v for k,v in r['hashes'].items())
    for o,n in [(m,'movement.py'),(q,'subset.py'),(w,'places.py'),(ex,'exchange.py')]:assert digest(n)==o['script']
    assert ex['parent']=='96af8e567e66375324455c9441f079f3dc890fad81db2bed75282e7c24f1b61e'
    assert m['parent']=='dbe40301b6d609c5aed68e2aece956ef94c6b5fc8f3cce587f719ae194a2163b'
    assert len(r['examples'])==len({v['tag'] for v in r['examples']})==41
    a=r['sums']['positive'];f=r['sums']['foil'];b=m['groups']['positive']['exact']
    for group,check in [('positive',a),('foil',f)]:
        entries=[t for t in r['examples'] if t['label']==group]
        assert len(entries)==check['n']==q['tables'][group]['n']
        for k in ['natural','joint','wide_joint','given_window']:
            assert sum(t['ranks'][k]==1 for t in entries)==check[k]['count'][0]
            assert sum(t['ranks'][k]<=5 for t in entries)==check[k]['count'][1]
        for k in ['natural','joint','wide_joint']:
            # The published clock is rounded only for display. Reconstruct the grid index and time.
            z=sum(t['ranks'][k]==1 and t['span'][0]<=round(t['time']*13)/13<=t['span'][1] for t in entries)
            assert check[k]['count'][3]==z==q['tables'][group][k]
        for name in ['natural','silence','alone','elsewhere']:
            count=check[name]['count']
            assert count[0]==sum(t['ranks'].get(name)==1 for t in entries)
            assert count[1]==sum(t['ranks'].get(name,999)<=5 for t in entries)
    assert a['n']==36 and f['n']==5 and m['groups']['positive']['n']==34
    assert a['elsewhere']['n']==34 and a['raw']['more']==32
    assert b['natural'][3]==a['natural']['count'][3]==25
    assert b['off_mute'][3]==a['elsewhere']['count'][3]==25 and b['mute'][3]==0
    assert m['groups']['natural_joint']['exact']['swap'][2]==25
    for name,s in m['groups'].items():
        if not s:continue
        for tol in ['exact','wider']:
            for cols in s[tol].values():
                assert all(isinstance(n,int) and 0<=n<=s['n'] for n in cols)
                assert cols[3]<=min(cols[0],cols[1]) and cols[4]<=min(cols[0],cols[2])
                assert cols[6]<=min(cols[0],cols[5])
    for row in w['labels'].values():
        if row:
            for k in ['one','two']:assert sum(row[k][op] for op in ['wins','lost','ties'])==row['n']
    assert len(ex['banks'])==len({tuple(g['donors']) for g in ex['banks']})==12
    byterm=[set(v) for v in zip(*(row['donors'] for row in ex['banks']))]
    assert [len(v) for v in byterm]==[3,2,2]
    key=lambda s:hashlib.sha256(('R08-contact-single-support-v1/'+s).encode('utf8')).hexdigest()
    assert [min(opts,key=key) for opts in byterm]==ex['banks'][0]['donors']
    assert all(row['scores']['strict']['n']==4 for row in ex['banks'])
    first=ex['banks'][0]
    assert len(set(first['donors'])|{z['label'] for z in first['strict_terms']})==7
    for name in ['cut','pad','wrong','wrong2','original']:
        cols=list(zip(*(z[name] for z in first['strict_terms'])))
        assert [sum(v) for v in cols[:4]]+[statistics.median(cols[-1])]==first['scores']['strict'][name]
    framing=read('reframe.json')
    assert framing['parent']==digest('exchange.json') and digest('reframe.py')==framing['script']
    assert framing['order']==ex['order'] and len(framing['banks'])==12
    for b,trial in zip(ex['banks'],framing['banks'],strict=True):
        for k in ('known','strict','unknown'):
            assert b['scores'][k]['n']==trial[k]['n']
            assert b['scores'][k]['original']==trial[k]['scores']['original']
            assert b['scores'][k]['cut']==trial[k]['scores']['new_three_tight']
    assert max(v['scores']['strict']['cut'][3] for v in ex['banks'])==0
    assert max(v['scores']['known']['cut'][3] for v in ex['banks'])==5
    assert min(v['scores']['known']['cut'][3] for v in ex['banks'])==0
    z=framing['banks'][0]['known']['scores']
    assert [z[k][3] for k in ('original','old_all_tight','old_all_half','new_three_tight','new_all_tight','new_all_half','new_three_placed','new_three_whole')]==[22,23,24,5,5,4,6,6]
    assert q['tables']['lost']['natural']==5 and q['tables']['positive']['kept']==28
    assert w['labels']['positive']['two']['wins']==22 and w['labels']['both_clear']['two']['wins']==15
    cases=[z for z in r['pairs'] if z['expected']!='爷爷']
    assert len(cases)==4 and sum(z['expected']==z['context_order'][0][0] for z in cases)==1
    forms={'自己':'本人','奶奶':'祖母','母亲':'妈妈','婆婆':'婆婆'}
    assert sum(forms[z['expected']]==z['alternate'][0] for z in cases)==2
    return r
def export(r):
    with open(M/'词项接触与证据.csv',encoding='utf-8-sig') as f:
        terms={x['词项']:bool(x['同PCM训练编号']) for x in csv.DictReader(f)}
    play={s.split('\t')[0] for s in (M/'listening.tsv').read_text('utf8').splitlines() if s.strip()}
    labels=['复核标签','类别','登记词','训练见同一示范','复听页可选','旧窗起秒','旧窗止秒','声峰秒','原音名次','静音目标','静音别处','仅目标','加上下文','宽遮挡','给位置只看文字','改称老婆']
    buffer=io.StringIO();w=csv.writer(buffer,lineterminator='\n')
    w.writerow(labels)
    overlap=0;overlap_joint=0
    for x in r['examples']:
        z=x['ranks'];a,b=x['span'];positive=x['label']=='positive'
        seen=terms[x['word']]
        overlap+=seen and positive
        overlap_joint+=seen and positive and z['natural']==1 and a<=round(x['time']*13)/13<=b
        w.writerow([x['tag'],'正向' if positive else '冲突',x['word'],'是' if seen else '未匹配',
                  '有' if x['tag'] in play else '',a,b,x['time']]+[
                      z.get(name,'') for name in ('natural','silence','elsewhere','alone','joint','wide_joint','given_window','wife_alias')])
    assert (overlap,overlap_joint)==(33,24)
    data=buffer.getvalue().encode('utf-8-sig')
    assert not any(row[:1] in ['=','-','+','@'] for line in csv.reader(io.StringIO(buffer.getvalue())) for row in line)
    dest=D/'旧时段复核.csv'
    if '--build' in sys.argv and not dest.exists():dest.write_bytes(data)
    assert dest.read_bytes()==data
    return overlap,overlap_joint
if __name__=='__main__':
    v=unpack();s=export(v)
    if (D/'SHA256SUMS').exists():
        for line in (D/'SHA256SUMS').read_text('utf8').splitlines():
            h,f=line.split('  ',1)
            assert Path(f).name==f and digest(f)==h,f
    print('通过，41 项可回查，12 套固定词库。有重复示范的正项及落窗首位数',s)
