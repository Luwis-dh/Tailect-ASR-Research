"""Count eligible previously opened R07 examples. Prints aggregate counts only."""
from ceval8 import *
from native8 import old_gold
from crop8 import charpath,bounds8
from tapes8 import getctc
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    refs=getpart('coldref')
    q=old_gold('cold')
    print('REF keys',sorted(refs[0].keys()))
    print('source counts',Counter(r['source'] for r in q))
    print('available',Counter((bool(r['group']),r['known']) for r in q))
    print('cohort',Counter(r['cohort'] for r in q))
    print('id confirm',[r['id'] for r in q]==[r['id'] for r in getpart('cold')])
    d=detail8.parsed('cold',sorted(detail8.prev.SOLO)+[r['word'] for r in refs])
    _,clf,chars=getctc('hearB','cpu')
    idx={x:i for i,x in enumerate(chars)}
    xs=geth('hearB','cold')
    for j,w in enumerate(d['words']):
        ix=np.flatnonzero(d['P'][:,j]);ls=[q[i] for i in ix]
        def check(i):
            z=q[i]
            if w not in z['ref']:return 'alias'
            if not z['group']:return 'unknown'
            if not z['known']:return 'unknown'
            pos=charpath(xs[i],clf,z['ref'],idx)
            if not pos:return 'no alignment'
            return 'ok'
        print('TERM',j,w,'n',len(ls),'v51miss',int((~d['H'][ix,j]).sum()),'groups',len({z['group'] for z in ls}),
              'texts',len({z['ref'] for z in ls}),'source',Counter(z['source'] for z in ls),
              'elig',Counter(check(i) for i in ix),'pos',sum(z['ref'].count(w) for z in ls))
if __name__=='__main__':main()
