"""Recheck near-exact duplicates using double precision and uncompensated sample errors."""
import json,gzip
import soundfile as sf
import numpy as np
from pathlib import Path as P
O=P(__file__).resolve().parent
a=json.load(gzip.open(O/'inventory.json.gz'))['rows']
d={x['uid']:x for x in a}
files={}
for s in ['train','validation']:
    f=P('../tiantai_ready_1214')/(s+'.jsonl')
    files[s]={i:json.loads(line)['audio'] for i,line in enumerate(f.open(),1) if '/yubao_' in line}
def audio(t):
    x=d[t]
    return sf.read(files[x['split']][x['i']],dtype='int16')[0].astype(float)
out=[]
for u,v,c in json.load((O/'acoustic.json').open())['pairs']:
    if c<.95:continue
    x,y=audio(u),audio(v)
    rec=dict(u=u,v=v,n=len(x),different=int(sum(x!=y)),maxdiff=int(abs(x-y).max()),rmsdiff=float(np.mean((x-y)**2)**.5),rho=float(np.corrcoef(x,y)[0,1]))
    print(rec)
    out.append(rec)
(O/'duplicate.json').write_text(json.dumps(out,indent=2))
