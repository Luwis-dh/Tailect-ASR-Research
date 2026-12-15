"""Read only full panel and nearest text matches. Score direct waveform reuse, not identity."""
from build import *
import soundfile as sf
from scipy.signal import correlate
import numpy as np
def wav(path):
    y,sr=sf.read(path,dtype='float32',always_2d=True)
    assert sr==16000 and y.shape[1]==1
    pcm=sha(str((sr,y.shape)).encode()+y.tobytes())
    return y[:,0]-y.mean(),pcm
def peakcorr(y,z):
    a,b=sorted([y,z],key=len)
    corr=correlate(b,a,mode='full',method='fft')
    idx=np.argmax(abs(corr))
    dot=abs(float(corr[idx]))
    denom=float(np.linalg.norm(a)*np.linalg.norm(b))
    return round(dot/max(denom,1e-10),5)
def main():
    os.umask(0o077)
    g=load(ROOT/'gold.jsonl');nn=load(ROOT/'near.jsonl')
    t=[json.loads(s)['audio'] for s in (DATA/'train.jsonl').open()]
    d=json.loads((AUD/'train_private.json').read_text())
    data=[]
    for x,n in zip(g,nn,strict=True):
        assert x['id']==n['id']
        y,h=wav(x['audio'])
        assert h==x['pcm']
        power=np.mean(y[:len(y)//320*320].reshape(-1,320)**2,axis=1)
        mask=power>=max(float(power.max())*.001,1e-8)
        # Count frames only. Not a VAD or evidence of word timing.
        ix=np.flatnonzero(mask)
        gaps=np.diff(np.r_[-1,ix,len(mask)])-1
        potential=sorted(set([n['nearest']]+n['excerpt_ids']))
        checks=[]
        for i in potential:
            z,p=wav(t[i-1]); assert p==d[i-1][3]
            checks.append([i,peakcorr(y,z)])
        data.append(dict(id=x['id'],n=len(y),sec_active=round(float(mask.sum())*.02,3),longest_low=round(float(gaps.max())*.02,3),
            nearest_text_sim=n['similarity'],checks=checks,db=round(float(10*np.log10(power.mean()+1e-12)),2)))
    save(ROOT/'wavecheck.jsonl',data)
    report=dict(code=fsha(P(__file__)),near=fsha(ROOT/'near.jsonl'),gold=fsha(ROOT/'gold.jsonl'),details=fsha(ROOT/'wavecheck.jsonl'))
    for s in ('validation','long_train'):
        part=[x for x in data if x['id'].startswith(s)]
        scores=[v for x in part for _,v in x['checks']]
        report[s]=dict(n=len(part),pairs=len(scores),corr_quantiles=np.quantile(scores,[0,.5,.95,1]).tolist(),
            above80=[x['id'] for x in part if max(v for _,v in x['checks'])>=.8],
            low10=[x['id'] for x in part if x['longest_low']>=10],
            sparse=[dict(id=x['id'],sec=x['n']/16000,active=x['sec_active'],low=x['longest_low']) for x in part if x['sec_active']<x['n']/16000*.2])
    (ROOT/'wave_summary.json').write_text(line(report)); print(line(report))
if __name__=='__main__':main()
