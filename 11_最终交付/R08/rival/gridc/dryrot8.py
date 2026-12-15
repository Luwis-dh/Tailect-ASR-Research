"""No-model identity checks for the speaker-weighted donor scoring and schedule."""
from redonor8 import *
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    d,windows,_=setup()
    assert digest(planpath())==SEALED and d==json.loads(planpath().read_text())
    q,w=roster()
    # Synthetic numbers, deliberately identical across all registrations of a word.
    table={k:j for j,k in enumerate(w)}
    labels=np.array([[k in z['positive'] for k in w] for z in q])
    fake=dict(P=labels,N=~labels,H=np.zeros_like(labels))
    rng=np.random.default_rng(99)
    a=rng.normal(size=(250,74));b=rng.normal(size=(1024,74))
    t=rng.integers(0,32,size=a.shape)
    ix=[64+c[0] for c in windows];u=a[:,ix];v=b[:,ix];at=t[:,ix]
    cross=np.stack([eligible(q,c[1]) for c in windows])
    assert all(not cross[k,c[1]] for k,c in enumerate(windows))
    result=single(a,t,b,u,at,v,windows,q,fake,w,cross)
    for term,record in result.items():
        z=record['positive'];assert z['n']==d['source'][term]['cross_available']
        if z['n']:assert z['reference']==z['substitution']
    jointset=joint(a,t,b,u,at,v,windows,q,fake,w,cross)
    assert not any(z['mean'] for z in jointset['change'].values())
    detail=pomelo(a,t,b,u,at,v,windows,q,w,cross)
    assert len(detail)==10
    note('[PASS-SYNTHETIC]',jointset['schedule'],jointset['reference']['rows'],jointset['reference']['events'])
if __name__=='__main__':main()
