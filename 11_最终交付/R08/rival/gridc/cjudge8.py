"""Evaluate the predeclared criterion and paired uncertainty. No further model fitting."""
from ceval8 import *
from gridjudge8 import boot
def reports(n,p):
    data=json.loads((HERE/f'checks.{n}.{p}.json').read_text())
    assert data['design']==DESIGN and data['part']==p
    assert data['model']==digest(MODELHOME[n]/(n+'.pt'))
    assert data['scores']==digest(MODELHOME[n]/f'scores.{n}.{p}.npz')
    assert data['script']==digest(HERE/'ceval8.py')
    return data['methods']['raw']
def main():
    torch.set_num_threads(2)
    validate()
    rows={}
    for n in MODELHOME:
        trial=reports(n,'cold')['legacy']['double']
        metric=reports(n,'proxy')
        rows[n]=dict(first=trial['first'],miss_first=trial['miss_first'],AP=metric['all']['ap'],
            alarm_empty=metric['time']['all']['fp_empty'],alarm=metric['time']['all']['fp'])
    b,c=rows.values()
    assert b==dict(first=4,miss_first=0,AP=.5481,alarm_empty=4,alarm=11)
    verdict=dict(double=c['first']>=b['first']+2,miss=c['miss_first']>=b['miss_first']+1,
        proxy=c['AP']>=b['AP']-.02,guard=c['alarm_empty']<=b['alarm_empty']+2)
    out=dict(script=digest(Path(__file__)),plan=DESIGN,values=rows,criteria=verdict,passed=all(verdict.values()),pairs={})
    note('[RULE]',rows,verdict,all(verdict.values()))
    for p in PANELS:
        box={}
        for n in MODELHOME:
            z=np.load(MODELHOME[n]/f'scores.{n}.{p}.npz')
            if not box:ids=z['ids'];w=z['words'];y=z['y']
            else:
                for k,v in [('ids',ids),('words',w),('y',y)]:assert np.array_equal(v,z[k])
            box[n]=z['raw']
        base,updated=[(-a).argsort(1).argsort(1) for a in box.values()]
        block=dict(events=int(y.sum()),added_first=int((y&(base>0)&(updated==0)).sum()),
            lost_first=int((y&(base==0)&(updated>0)).sum()),both_first=int((y&(base==0)&(updated==0)).sum()))
        if p=='proxy':
            teachers,queries,lab,active=targets()
            assert np.array_equal(y,active)
            block['by_query']=boot(box,y,np.repeat(np.array([r['group'] for r in queries]),len(w)))
            block['by_word']=boot(box,y,np.tile(np.arange(len(w)),len(y)))
            block['by_support']=boot(box,y,np.tile(np.array([r['group'] for r in teachers]),len(y)))
        note('[CHANGE]',p,block['added_first'],block['lost_first'],block.get('by_query',{}).get('comparison',{}).get('gridC'))
        out['pairs'][p]=block
    write('verdict8.json',out)
if __name__=='__main__':main()
