"""Check membership of short reference templates, CPU only."""
from pathlib import Path as P
from collections import Counter
import gzip,json,hashlib,torch
O=P(__file__).resolve().parent
D=O.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(D/'sounds.pt')=='be0e3a86e3e259030158419833dcdb896ad37c6474e78c7ba66b361227f836c0'
assert sha(D/'reference.pt')=='eefd4a05c51389e3d8648f3920a76d4724761209bfd6bc6279cdcf4a88f9fd14'
a=json.load(gzip.open(O/'inventory.json.gz'))['rows']
dev=set(map(int,P('runs/R03_partition/dev1.ids').read_text().split()))
train=[x for x in a if x['outer']=='yubao_sentence' and x['inner']=='vocabulary' and x['split']=='train' and x['f1']==1]
valid=[x for x in a if x['inner']=='vocabulary' and x['split']=='validation' and x['i'] in dev and len(x['key'])>=2]
src=torch.load(D/'sounds.pt',map_location='cpu',weights_only=True)
ref=torch.load(D/'reference.pt',map_location='cpu',weights_only=True)[3]
assert len(train)==998 and len(valid)==16
assert [w for w,y in src]==[x['key']for x in train+valid]
assert set(ref[:998])==set(x['key']for x in train)
assert set(ref[998:])==set(x['key']for x in valid)
out={}
count=Counter()
for x,(w,y) in zip(train+valid,src):
    ident=x['split']+'-'+str(x['i'])
    out[ident]=len(y)
    count[x['split'],len(w)>1,7<=len(y)<=110]+=1
print(count)
dst=O/'reference_frames.json'
dst.write_text(json.dumps(out,sort_keys=True))
print(sha(dst))
