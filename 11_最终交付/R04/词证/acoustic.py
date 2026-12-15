"""Audio stress audit for allowed non-test vocabulary. No model inference."""
import gzip,json,hashlib,itertools
from pathlib import Path as P
import numpy as np
from scipy.signal import correlate
import soundfile as sf
from collections import Counter,defaultdict
O=P(__file__).resolve().parent
a=json.load(gzip.open(O/'inventory.json.gz'))['rows']
d=P('../tiantai_ready_1214')
groups=defaultdict(list)
clips={}
meta={}
def regions(signal):
    power=(signal[:len(signal)//160*160].reshape(-1,160)**2).mean(1)
    # 30 dB below peak, or 8 dB above bottom 10th percentile
    threshold=max(power.max()*.001,np.quantile(power,.1)*6.31)
    active=np.where(power>threshold)[0]
    if not len(active):return []
    return [[int(z[0])*10,int(z[-1]+1)*10] for z in np.split(active,np.where(np.diff(active)>=30)[0]+1) if len(z)>=6]
for s in ('train','validation'):
    files={i:json.loads(line)['audio'] for i,line in enumerate((d/(s+'.jsonl')).open(),1) if '/yubao_' in line}
    for x in a:
        if x['split']!=s or x['inner']=='scene':continue
        f=files[x['i']]
        y,sr=sf.read(f,dtype='float32',always_2d=True)
        assert hashlib.sha256(str((sr,y.shape)).encode()+y.tobytes()).hexdigest()==x['pcm']
        assert sr==16000 and y.shape[1]==1
        y=y[:,0]
        y=y-y.mean()
        uid=x['uid']
        groups[x['key']].append(uid)
        meta[uid]=dict(regions=regions(y),n=len(y),level_db=round(float(10*np.log10(np.mean(y*y)+1e-20)),2))
        clips[uid]=y/np.linalg.norm(y)
print('[AUDIO]',len(meta),Counter(len(z['regions']) for z in meta.values()))
def sim(u,v):
    c=correlate(clips[u],clips[v],method='fft')
    return round(float(np.max(np.abs(c))),6)
pairs=[]
for g in groups.values():
    for u,v in itertools.combinations(g,2):
        pairs.append([u,v,sim(u,v)])
control=[sim(u,pairs[(j+1)%len(pairs)][1]) for j,(u,v,_) in enumerate(pairs)]
print('[SIM]',len(pairs),np.percentile([r[2] for r in pairs],[0,25,50,75,95,100]),'control',np.percentile(control,[0,25,50,75,95,100]))
rows={r['uid']:r for r in a}
for i in ('word','vocabulary','sentence'):
    print(i,Counter(len(z['regions']) for u,z in meta.items() if rows[u]['inner']==i))
p175=set(tuple(r[:2]) for r in json.loads((O/'pairs.json').read_bytes()))
tr=[z for u,v,z in pairs if (rows[u]['i'],rows[v]['i']) in p175 or (rows[v]['i'],rows[u]['i']) in p175]
assert len(tr)==175
print('[175]',np.percentile(tr,[0,25,50,75,95,100]),sum(z>=.8 for z in tr))
dst=O/'acoustic.json'
dst.write_text(json.dumps(dict(features=meta,pairs=pairs,control=control),sort_keys=True,separators=(',',':')),encoding='utf8')
print('[DONE]',dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())
