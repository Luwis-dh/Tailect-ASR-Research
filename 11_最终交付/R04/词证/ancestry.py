"""Replay official R02 order under the same CPU sampler. Count F1 ancestor training contacts."""
import os,sys,json,gzip,hashlib
from pathlib import Path as P
from collections import Counter
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(P.cwd()))
O=P(__file__).resolve().parent
A=P('runs/R02_audit')
J=P('runs/R02_J2')
C=P('runs/R02_C1')
F=P('runs/R03_F1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
j,c,f=[read(p/'config.json') for p in (J,C,F)]
assert sha(P('adapt.py'))==j['script_sha256']=='582eb99ce38ac53941bc7b3ed71a0274381f94f18f32bb3408498dc83af59e9a'
assert sha(A/'train_private.json')=='92356e0be1507cf2cdee99f74437f6b73b57f52af6046189bdc63d58ee4c2ca8'
assert c['data']['parent']==read(J/'best_proxy.json') and c['data']['parent']['step']==3600
assert f['data']['pointer']==read(C/'best_proxy.json') and f['data']['pointer']['step']==480
assert sha(C/'lineage.json')==c['data']['order']
assert sha(F/'schedule.json')==f['data']['schedule']
import adapt
rows=sorted(map(int,(A/'train.ids').read_text().split()))
assert hashlib.sha256(adapt.encode(rows).encode()).hexdigest()==j['data']['hashes']['train_selected']
a=j['args']
adapt.FIXED_SIZE=a['batch']*a['accum']
assert adapt.FIXED_SIZE==32
adapt.DUR={r[0]:r[2] for r in read(A/'train_private.json')}
jc=Counter(t[0] for t in adapt.sample_at([(i,)for i in rows],0,3600*32,a['seed'],{}))
lineage=read(C/'lineage.json')
assert len(lineage)==480*32
cc=Counter(i for t in lineage for i in t[:2])
fc=Counter(i for r in read(F/'schedule.json') for i in r[1])
assert (set(jc)|set(cc))<=set(fc)==set(rows)
x=json.load(gzip.open(O/'inventory.json.gz'))['rows']
out={}
for r in x:
    if r['split']!='train' or r['inner']=='scene':continue
    i=r['i']
    assert r['f1']==fc[i]
    out['train-'+str(i)]=[jc[i],cc[i],fc[i]]
print(Counter(map(tuple,out.values())))
dst=O/'ancestry.json'
dst.write_text(json.dumps(out,sort_keys=True))
print(sha(dst))
