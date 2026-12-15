"""Extract only non-test Yubao outputs from the frozen evaluation. Standard library only."""
import gzip,json,hashlib,sys
from pathlib import Path as P
from collections import Counter
O=P(__file__).resolve().parent
D=O.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=json.load(gzip.open(O/'inventory.json.gz'))['rows']
assert sha(O/'inventory.json.gz')=='4552f0275444f36854facf599e0db9e71e674b2c198d04b9633803296325bf44'
frozen=D/'frozen.sha256'
pinned={p:h for h,p in (s.strip().split() for s in frozen.read_text().splitlines())}
for p in ['R04/listen.py','R04/sound.py','R04/bench.py','R04/feat.py','runs/R03_partition/dev1.ids','runs/R02_audit/train.ids','R04/sounds.pt']:
    assert sha(P(p))==pinned[p],p
dev=set(map(int,P('runs/R03_partition/dev1.ids').read_text().split()))
tr=set(map(int,P('runs/R02_audit/train.ids').read_text().split()))
rows={}
expected=Counter()
missing=Counter()
for x in a:
    i=x['i']
    if x['inner']=='scene' or x['split']=='test':continue
    if x['split']=='train':
        if i not in tr or x['inner']=='sentence' or x['outer']!='yubao_sentence':continue
        group='inventory'
    elif x['split']=='validation':
        if i==637:continue
        group='replay' if i in dev else 'hold'
    else:raise AssertionError(x['split'])
    name=x['split']+'-'+str(i)
    f=D/(group+'.results')/(name+'.json')
    expected[group]+=1
    if not f.exists():
        missing[group]+=1
        continue
    b=json.loads(f.read_bytes())
    assert b['id']==name and len(b['segments'])==1
    z=b['segments'][0]
    assert abs(z['start'])<1e-4 and abs(z['end']-x['sec'])<1e-4
    assert b['text']==z['hyp'] and z['complete']==b['complete']
    assert name not in rows
    rows[name]=dict(group=group,sha256=sha(f),**{k:z[k]for k in ['old_hyp','f1_hyp','ctc','hyp','notes','status','complete']})
print('expected',expected,'missing',missing)
assert expected=={'replay':42,'hold':71,'inventory':1875}
import re
norm=lambda t:''.join(c for c in re.sub(r'\[.*?\]','',t) if c.isalnum())
for group in ('hold','replay'):
    if missing[group]:continue
    for typ in ('word','vocabulary','sentence'):
        tt=[(x['key'],rows['validation-'+str(x['i'])]) for x in a if x['split']=='validation' and x['inner']==typ and ('validation-'+str(x['i'])) in rows and rows['validation-'+str(x['i'])]['group']==group]
        print(group,typ,len(tt),[sum(norm(z[k])==t for t,z in tt)for k in ('old_hyp','f1_hyp','ctc','hyp')],sum(norm(z['old_hyp'])!=norm(z['hyp'])for t,z in tt),sum(t in {n['target']for n in z['notes']}for t,z in tt))
sys.exit(0)

