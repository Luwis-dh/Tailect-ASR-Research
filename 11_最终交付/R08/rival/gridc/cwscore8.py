"""Apply raw-audio pre-encoding counterfactuals without changing a single query frame.
Only the proxy and historical cold panels are eligible.
"""
from ceval8 import *
from cwaves8 import MODES
from gridjudge8 import boot
from torch.nn import functional as F

def movement(a,b,y,t,rt):
    i1=(-a).argsort(1).argsort(1)==0
    i0=(-b).argsort(1).argsort(1)==0
    return dict(added_first=int((i1&~i0&y).sum()),lost_first=int((i0&~i1&y).sum()),
         top_swaps=int((i1!=i0).any(1).sum()),positive_center_jump=int((np.abs(t-rt)[y]>2).sum()),
         abs_logit_p50_p95=np.quantile(np.abs(a-b)[y],[.5,.95]).round(5).tolist())
def sim(a,b):
    z=F.cosine_similarity(a.float().flatten(1),b.float().flatten(1)).numpy()
    return np.quantile(z,[.1,.5,.9]).round(5).tolist()
@torch.inference_mode()
def main(name):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    start=time.monotonic()
    net=restore(name)
    state=load(HERE/'demonstrations.pt')
    assert state['spec']['encoder']==digest(D/'hearB.pt')
    assert state['spec']['script']==digest(HERE/'cwaves8.py')
    bg=checkbg()
    out=dict(design=DESIGN,speech=state['spec'],features=digest(HERE/'demonstrations.pt'),
             scoring=digest(HERE/'ceval8.py'),code=digest(Path(__file__)),model=digest(MODELHOME[name]/(name+'.pt')),sets={})
    for part in ('cold','proxy'):
        w,rt,xs,v,y=material('hearB',part)
        order=hashlib.sha256(('\n'.join(w)+'\n').encode()).hexdigest()
        assert order==state['spec']['source'][part]['order']
        cached=torch.stack([resample(x,16) for x in rt]).float()
        saved,t,b,sig=cache(name,part,net,None,xs,bg,w,v,y)
        record=dict(baseline=sig,tests={},automatic_changes={})
        base=state['features'][part]['original']['exact'].float()
        key=net.key(base)[0]
        plan={k:state['features'][part][k]['exact'].float() for k in MODES}
        plan['cached']=cached
        for mode in MODES:
            x=state['features'][part][mode]['auto'].float()
            altered=int((x!=plan[mode]).flatten(1).any(1).sum())
            record['automatic_changes'][mode]=altered
            if altered:plan[mode+'auto']=x
        assert record['automatic_changes']['original']==0
        scores={};pos=None
        for mode,r in plan.items():
            k=net.key(r)
            if mode=='cached':a,m,u=saved,t,b
            else:
                a,m=score(net,k,xs)
                u,_=score(net,k,bg)
            if mode=='original':pos=m
            scores[mode]=a
            z=stats(a,u,m,v,y,w,np.array(list(map(len,xs))),np.array(list(map(len,bg))),np.array(list(map(len,rt))),part)
            z.update(transition=movement(a,scores['original'],y,m,pos),
                     frame_cos_p10_p50_p90=sim(r,base),key_cos_p10_p50_p90=sim(k[0],key))
            record['tests'][mode]=z
            note('[WAVE]',name,part,mode,z['all']['ap'],z['all']['hit1'],
                 z['time']['all']['hit'],z['time']['all']['fp'],z['transition'],round(time.monotonic()-start,1))
        if part=='proxy':
            record['bootstrap_person']=boot(scores,y,np.repeat(np.array([r['group'] for r in v]),len(w)))
            record['bootstrap_word']=boot(scores,y,np.tile(np.arange(len(w)),len(v)))
        out['sets'][part]=record
        note('[FINISHED]',part,round(time.monotonic()-start,1),'s')
    write('wave.'+name+'.json',out)
if __name__=='__main__':main(sys.argv[1])
