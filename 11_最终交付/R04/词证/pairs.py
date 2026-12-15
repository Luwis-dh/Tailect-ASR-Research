"""Extract only F1 train-schedule members. Run from tt_asr_R01."""
import gzip,json,hashlib
from pathlib import Path as P
O=P(__file__).resolve().parent
a=json.load(gzip.open(O/'inventory.json.gz'))['rows']
def make(typ):
    return {x['key']:x['i'] for x in a if x['inner']==typ and x['split']=='train' and x['f1'] and len(x['key'])==1}
v,w=map(make,['vocabulary','word'])
pairs=[[v[k],w[k],k] for k in sorted(v.keys() & w.keys())]
dst=O/'pairs.json'
dst.write_text(json.dumps(pairs,ensure_ascii=False),encoding='utf8')
print(len(pairs),hashlib.sha256(dst.read_bytes()).hexdigest())
