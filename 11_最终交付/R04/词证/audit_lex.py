"""Read-only audit of local vocabulary. Run from tt_asr_R01. No predictions or model imports."""
import json,hashlib,re,unicodedata,gzip
from collections import Counter,defaultdict
from pathlib import Path as P
D=P('../tiantai_ready_1214')
A=P('runs/R02_audit')
F=P('runs/R03_F1')
O=P(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):
    return json.loads(path.read_bytes())
def norm(t):
    return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',t.lower()))
def rows(name):
    with (D/(name+'.jsonl')).open(encoding='utf8') as f:
        for i,line in enumerate(f,1):
            if '/yubao_' in line or '/scene/' in line:
                x=json.loads(line)
                if {'yubao_sentence','yubao_vocabulary','scene'}.intersection(P(x['audio']).parts):
                    yield i,x
print('[START] inventory')
m={x['audio']:x for i,x in rows('active_manifest')}
ex={x['audio']:x for i,x in rows('excluded')}
assert m.keys().isdisjoint(ex) and len(m)+len(ex)==4722
print('[META]',len(m),len(ex))
cfg=load(F/'config.json')
assert sha(F/'schedule.json')==cfg['data']['schedule']
assert load(F/'latest.json')['path'].endswith('00004000')
sched=load(F/'schedule.json')
allow=set(map(int,(A/'train.ids').read_text().split()))
seen=Counter(i for r in sched for i in r[1])
assert len(sched)==4000*32 and set(seen)==allow and len(allow)==125609
out=[]
for s in ('train','validation','test','long_train','long_validation'):
    md=load(A/(s+'_private.json'))
    if s=='train':
        train={r[0]:r for r in md if r[0] in allow}
    for i,x in rows(s):
        a=x['audio']
        y=m[a]
        t=x['text'].split('<asr_text>')[-1].strip()
        k=norm(t)
        r=md[i-1]
        assert (r[0],r[4],y['list_name'],y['text'])==(i,k,s,x['text'])
        assert abs(y['duration']-r[2])<.001
        out.append(dict(split=s,i=i,uid=y['id'],name=P(a).name,outer=r[1],inner=P(a).parent.name,
            key=k,ref=t,sec=r[2],pcm=r[3],spk_known='unknown' not in str(r[5]).lower() and bool(r[5]),
            flags=r[6],stem_same=k==norm(y.get('original_stem') or ''),f1=seen[i] if s=='train' else 0))
assert len(out)==len(m) and len(set(x['pcm'] for x in out))==len(out)
print('[GROUPS]',Counter((r['split'],r['inner']) for r in out))
v=[x for x in out if x['inner']=='vocabulary']
print('[VOCAB]',len(v),'unique',len(set(x['key'] for x in v)),'multikeys',Counter(Counter(x['key'] for x in v).values()))
print('[KNOWN]',sum(x['spk_known'] for x in out))
print('[PROFILE]',Counter((x['inner'],x['stem_same'],x['f1']>0) for x in out))
q={x['key'] for x in out if x['inner'] in ('word','vocabulary') and x['split']!='test' and x['key']}
lengths=set(map(len,q))
exact=Counter()
longer=defaultdict(Counter)
speakers=defaultdict(set)
for i,r in train.items():
    t=r[4]
    if t in q:
        exact[t]+=1
    if len(t)<=5:continue
    for w in {t[j:j+n] for n in lengths if n<len(t) for j in range(len(t)-n+1)} & q:
        longer[w][r[1]]+=1
        if r[5] and 'unknown' not in str(r[5]).lower() and r[1]=='magic':
            speakers[w].add(r[5])
for x in out:
    if x['split']=='test' or x['inner'] not in ('word','vocabulary'):continue
    w=x['key']
    x.update(exact=exact[w],in_long=longer[w],magic_spk=len(speakers[w]))
for x in out:
    if x['inner']=='scene':
        for key in ('ref','key','name'):
            del x[key]
paths=[D/(f+'.jsonl') for f in ['manifest','active_manifest','excluded','train','validation','test','long_train','long_validation']]+[A/'train.ids',F/'config.json',F/'schedule.json',F/'latest.json']
meta=dict(hashes={str(p):sha(p) for p in paths},excluded=Counter((P(a).parent.name+'|'+x['reason']) for a,x in ex.items()),script=sha(P(__file__)))
b=json.dumps(dict(meta=meta,rows=out),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
dst=O/'inventory.json.gz'
dst.write_bytes(gzip.compress(b,mtime=0))
print('[DONE]',dst,dst.stat().st_size,sha(dst))
