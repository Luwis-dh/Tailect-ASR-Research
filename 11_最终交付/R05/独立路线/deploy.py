"""Blind portable registration from precomputed query features.
Uses only audio path, no labels. Run from project root, 'python R05/alt/deploy.py dev freqdev'. """
from portable import *
from alignment import CACHE
import soundfile as sf,json
def keys(part):
    if part=='freqdev':return 'dev'
    if part=='freq':return 'lock'
    return part
def prepare(part,kind='avg'):
    start=time.time()
    prefix=keys(part)
    env=load_env()
    v=read(prefix,'altbridge')
    q=read(prefix,'queries')
    file=HERE.parent/'mine/queries.jsonl' if prefix=='mine' else PANEL/f'{prefix}.queries.jsonl'
    waves=[]
    for line in open(file):
        x,s=sf.read(json.loads(line)['audio'],dtype='float32');assert s==16000
        waves.append(x)
    bank=[fit(*crop_query(waves,q),env,'direct'),fit(*bridged(v,kind=='avg_center'),env,kind)]
    name=f'{prefix}.bank_{kind}.npz'
    save(HERE/name,bank)
    print('[REGISTER]',prefix,kind,len(waves),round(time.time()-start,3),name)
    return load(HERE/name)
def score(part,kind='avg',save_scores=True):
    src=HERE/f'{keys(part)}.bank_{kind}.npz'
    bank=load(src) if src.exists() else prepare(part,kind)
    xs=read(part,'inputs')
    results=[]
    start=time.time()
    for i in range(0,len(xs),80):results.append(infer(bank,xs[i:i+80],details=True))
    avg=[]
    for j,k in enumerate(['direct','bridge']):
        s=np.vstack([v[j][0] for v in results])
        w=np.vstack([v[j][1] for v in results])
        if save_scores:
            np.save(HERE/f'{part}.port_{kind}_{k}.npy',s)
            np.save(HERE/f'{part}.port_{kind}_{k}.loc.npy',w)
        if part=='dev':
            p='alt' if j==0 else 'bridge_'+kind
            old=np.load(HERE/f'dev.{p}.npy')
            oldloc=np.load(HERE/f'dev.{p}.loc.npy')
            print('[PARITY]',p,float(np.abs(old-s).max()),int((np.abs(old-s)>1e-5).sum()),int((oldloc!=w).any(-1).sum()),int(((oldloc!=w).any(-1)&(old>0)).sum()))
        avg.append(s)
    if save_scores:np.save(HERE/f'{part}.port_{kind}.npy',(avg[0]+avg[1])*.5)
    print('[TIMING]',part,kind,len(xs),round(time.time()-start,3))
    return (avg[0]+avg[1])*.5
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2,user_api='blas'):
        for part in sys.argv[1:]:score(part)
    print('[DONE]')
