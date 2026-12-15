"""Bounded R08 voice ablation. Only allowlisted training and previously opened diagnostics."""
import os, sys, math, time, json, hashlib, resource, base64
from pathlib import Path
from collections import Counter, defaultdict
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.umask(0o077)
import numpy as np
import torch
from torch.nn import functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
D=Path(__file__).resolve().parent
R=D.parent
C=Path('/dev/shm/r08')
START=time.monotonic()
SEED=820813
SOURCES={
'accent/design.md':'ab414a402cbe026ab2b3ca1c0e55d3b8bc61314fb8d66f516112a9c7bf787fed',
'panel/augment.jsonl':'0bd34b38b7a22a9724d43f3279a258cfa0ba6730aec6b96ec2032b04e174577a',
'models/hearB.pt':'9c73aee85c6b44f42085162a7f02aa62cdf788f470ff1955ba060b6146b381dc',
'models/acoustics8.pt':'ec03459e7a88e3661e03bf1e20883eca9fa534214f6480d99c9a437a27f50ab2',
'rival/grid8/gridB.pt':'7524cf61df00c7accee6ef88a4ee50d9397a05fe191280a5bf2ea7c9c75a65dc',
'rival/grid8/gridnet8.py':'377d5440713a7b733929f88298c6152419ea2fc774867eabb37585dbcb3281a4',
'models/unitjoined.pt':'6827318578004fd95a21c61faff721dc078904ba5e1a8995e2851f21089c0285',
'sets/mine.jsonl':'fdf490815e1960586bd7bd7614dcf524b5861da7ac118623d8cbc5211d9b7f65',
'sets/practice.jsonl':'c14849bc9ee0dbf5ca69d538d3819a2848da28f77286e24923cb2f738f2a4a0f',
'../R07/panel/cold.refs.jsonl':'ca6c0f8abfb7858b866aba973c30106c4399c6ba9663012ce9c4c67977e7ee69',
'../R07/panel/cold.gold.jsonl':'09d2578e26fa9d6d0258149bee341bc56ad842e0ad8052311c58255a49985edb',
'banks/cold.json':'5d5ba143b85a0fe9f93daf0d5d1bef3ab29da15ff784cfdc1f0caea1ad15ff6f',
'banks/proxy.json':'75703e8598e103f4b8b29c992a7ab6d4f891374e87d6a05be304109debea92fb',
'models/factory8.json':'7bbe1dd1c8ca045c4f860a170e63330e1c073c2aabbc83caf9f54162f62319d5',
'banks/unit.factory.json':'487c7f446fb0c16356f2193a47be0f9ed6cfe19b415dd81b2b21324c7fe66efc',
'banks/unit.cold.json':'5cf7bc1bec857b0ab0003ea3867ed7e6203f682b4cdc4ccf61ee244e388c8ea3',
'banks/unit.proxy.json':'1c2872d43ce7ec6de5821876173fc1a2f2343a8a0158151f81fdd916e72059a9',
}
LAYERS={'E08':(0,128),'E12':(128,256),'E16':(256,384),'E22':(384,512),'OUT':(512,640),'CTC':(640,1024)}

def log(*a):
    rss=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    print(*a,round(time.monotonic()-START,1),'seconds',rss,'MiB',flush=True)
    assert rss < 5000

def sha(path):
    with open(path,'rb') as h:
        return hashlib.file_digest(h,'sha256').hexdigest()

def checked(s):
    assert s in SOURCES and sha(R/s)==SOURCES[s],s
    return R/s

def rows(s):
    return [json.loads(line) for line in checked(s).open(encoding='utf8')]

def document(s):
    return json.loads(checked(s).read_text(encoding='utf8'))

def tensor(f):
    return torch.load(f,weights_only=True,map_location='cpu',mmap=True)

def digest(*x):
    return hashlib.sha256('|'.join(map(str,x)).encode()).digest()

def ordering(*x):
    return digest(SEED,*x)

def commit(f,z):
    data=(json.dumps(z,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=1)+'\n').encode()
    if (D/f).exists():
        assert (D/f).read_bytes()==data,f
    else:
        with (D/f).open('xb') as out:
            out.write(data)
    log('[OUTPUT]',f,sha(D/f))

def train():
    checked('accent/design.md')
    d=rows('panel/augment.jsonl')
    assert len(d)==len({r['sha'] for r in d})==40670
    assert all(r['kind']=='general' and r['src']=='magic' and r['group'] for r in d)
    groups=sorted({r['group'] for r in d},key=lambda g:digest('accent8',g))
    assert len(groups)==93
    lookup={g:j for j,g in enumerate(groups)}
    return d,np.array([lookup[r['group']] for r in d])

def ctc(part,d):
    assert part in ('augment','cold','practice')
    z=tensor(C/('h8.hearB.'+part+'.pt'))
    assert z['ids']==[r['id'] for r in d] and z['digest']==SOURCES['models/hearB.pt']
    assert z['h'].shape==(sum(z['lens']),384)
    return z['h'],np.cumsum([0]+list(z['lens']))

def native(part,d,offset):
    assert part in ('augment','cold','practice')
    assert offset%512==0 and 0<=offset<len(d)
    z=tensor(C/('native.'+part+'.'+str(offset)+'.pt'))
    assert z['source']=='Qwen3-ASR-1.7B' and z['ids']==[r['id'] for r in d[offset:offset+512]]
    assert z['x'].shape==(sum(z['lengths']),6144) and z['x'].dtype==torch.int8
    return z['x'],z['lengths']

def projector():
    z=tensor(checked('models/acoustics8.pt'))
    assert z['parts']==[1024]*4+[2048] and z['dim']==128 and z['version']=='U8-1'
    @torch.inference_mode()
    def f(x):
        out=[]
        for chunk,op in zip(x.split(z['parts'],-1),z['params']):
            y=(chunk.float().mul_(1./16)-op['center'])@op['w']
            out.append(F.normalize(y,dim=-1)*math.sqrt(128))
        return (torch.cat(out,-1)*24).round().clamp_(-127,127)/24.
    return f

def align(em,y):
    # Same earliest-state Viterbi anchors as core/cache8.py. No import of corpus modules.
    T,L=em.shape
    valid=np.zeros(L,bool)
    valid[3::2]=y[1:]!=y[:-1]
    cost=np.full((3,L+2),-1e8,np.float32)
    score=np.full(L,-1e8,np.float32)
    score[0]=0
    bp=np.empty((T,L),np.uint8)
    for i in range(T):
        cost[0,:L]=score
        cost[1,1:L+1]=score
        cost[2,2:]=score
        cost[2,:L][~valid]=-1e8
        bp[i]=cost[:,:L].argmax(0)
        score=cost[:,:L].max(0)+em[i]
    pos=L-1-int(score[-2]>score[-1])
    a=[-1]*len(y)
    for t in range(T-1,-1,-1):
        if pos%2==1:
            a[pos//2]=t
        pos-=int(bp[t,pos])
    return a if min(a)>=0 else None

@torch.inference_mode()
def run():
    log('[START] content anchors')
    d,g=train()
    h,o=ctc('augment',d)
    t=tensor(checked('models/hearB.pt'))
    w,b=t['head']['weight'],t['head']['bias']
    vocab={c:i for i,c in enumerate(t['chars'])}
    pos=np.full((len(d),max(len(r['ref']) for r in d)),-1,'<i2')
    for i,r in enumerate(d):
        if i%8192==0:
            log('[PROGRESS]',i)
        y=np.array([vocab.get(c,0) for c in r['ref']],np.int64)
        if not len(y) or min(y)<1 or len(y)>o[i+1]-o[i]:
            continue
        l=np.zeros(2*len(y)+1,np.int64)
        l[1::2]=y
        e=F.linear(h[o[i]:o[i+1]].float(),w[l],b[l]).numpy()
        a=align(e,y)
        if a:
            pos[i,:len(y)]=a
    p=D/'private_anchors.npy'
    if p.exists():
        assert np.array_equal(np.load(p),pos)
    else:
        with p.open('xb') as f:
            np.save(f,pos,allow_pickle=False)
    log('[DONE]',len(d),int((pos[:,0]>=0).sum()),sha(p))
if __name__=='__main__':
    run()
