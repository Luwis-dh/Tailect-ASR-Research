"""Dev only. No gold used to construct scores. Word equivalence is evaluated by panel scorer."""
from dev import *
def box(a,b):
    u=np.maximum(0,np.minimum(a[...,1],b[...,1])-np.maximum(a[...,0],b[...,0]))
    return u/np.maximum(1,np.maximum(a[...,1],b[...,1])-np.minimum(a[...,0],b[...,0]))
def readbank(tag):
    x=np.load(HERE/f'dev.port_avg_{tag}.npy')
    w=np.load(HERE/f'dev.port_avg_{tag}.loc.npy')
    return x,w
def competition(s,w):
    m=box(w[:,:,None],w[:,None,:])
    l=np.arange(s.shape[1])
    m[:,l,l]=0.
    return np.max(np.maximum(0,s[:,None,:])*m,axis=2)
def panel(y,s):
    mx=s[~y.any(1)].max(1)
    out=[]
    for j in (7,35):
        v=np.sort(mx)[::-1][j];hit=(s>v)
        out.extend([int((hit&y).sum()),int((hit&~y).sum())])
    z=score(y,s)
    return [z['MAP'],z['mAP'],z['P100'],*out]
def main():
    a,u=readbank('direct');b,v=readbank('bridge')
    z=(a+b)*.5;w=np.where((a>b)[:,:,None],u,v)
    y=truth()
    o=box(u,v)
    rival=competition(z,w)
    print('[ANCHOR]',panel(y,z))
    for reg in (0.,.03,.07,.12):
        for rival_weight in (0.,.3,.6):
            s=z-np.abs(1-o)*reg-rival*rival_weight
            print('[VERIFY]',reg,rival_weight,panel(y,s))
    output={}
    rows=[json.loads(l) for l in open(PANEL/'dev.gold.jsonl')]
    qs=[json.loads(l)['word'] for l in open(PANEL/'dev.queries.jsonl')]
    i,j=np.where(y)
    rates=np.array([len(r['ref'])/r['sec'] for r in rows])[i]
    middle=np.array([r['ref'].find(q)>=1 and r['ref'].rfind(q)+len(q)<len(r['ref']) for r,q in zip((rows[k] for k in i),(qs[h] for h in j))])
    arr=(w[:,:,1]-w[:,:,0])[i,j]
    for name,mask in [('all',np.ones(len(i),bool)),('fast',rates>=4),('medium',(rates>=3)&(rates<4)),('slow',rates<3),('inner',middle),('edge',~middle)]:
        x=i[mask];k=j[mask]
        def line(r):return [int((r[x].argmax(1)==k).sum()),int((r[x,k]>.13965111970901492).sum())]
        output[name]=dict(n=len(x),hits=line(z),d1=line(a)[0],b1=line(b)[0],median_frames=float(np.median(arr[mask])))
    print('[SPEED]',output)
    (HERE/'diagnostic.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':main()
