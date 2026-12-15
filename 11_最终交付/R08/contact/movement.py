"""Pure-score comparison across raw, silenced, swapped and duplicated speech.
Forced top ranks do not predict operational false-alarm probabilities.
"""
from scope import *
from assay import test_kind
import numpy as np
SOURCE=HERE/'private1'
SHIFT=HERE/'private3'
def between(span,t,tol):
    return span[0]-tol<=t<=span[1]+tol
def pair(ts,a,b,tol):
    return int(any(between(a,t,tol) and between(b,u,tol) for t,u in [ts,ts[::-1]]))
def measure(v,k,src,dst,tol):
    x=v[:,k];base=int(x.argmax());clock=np.arange(len(x))/13.
    accept=np.abs(clock-clock[base])>=.32
    order=np.where(accept,x,-np.inf)
    assert np.isfinite(order).any()
    other=int(order.argmax())
    rank=int((v.max(0)>=x[base]).sum())
    first=int(rank==1);k0=clock[base];k1=clock[other]
    a=int(between(src,k0,tol));b=int(between(dst,k0,tol))
    both=pair([k0,k1],src,dst,tol)
    return np.asarray([first,a,b,first*a,first*b,both,first*both],dtype=np.int32)
def sample(i,q,words):
    c,path,g,record=q
    h=SOURCE/('%03d.npz'%i)
    with np.load(h) as u:
        if float(u['off'])<0:return
        with np.load(SHIFT/h.name) as v:
            assert int(v['index'])==int(u['index'])==i
            assert str(v['identity'])==sha(SHIFT/'identity.json') and str(v['parent'])==sha(h)
            old=c['span'];a=float(u['off']);b=a+old[1]-old[0];new=[a,b]
            assert a>=old[1]+.079 or b<=old[0]-.079
            k=words.index(c['word']);track=u['grid']
            states=dict(natural=track[0],mute=track[1],off_mute=track[2],alone=track[3],
                        swap=v['grid'][0],repeat=v['grid'][1],erased=v['grid'][2])
            val={f:{s:measure(z,k,old,new,r) for s,z in states.items()} for f,r in [('exact',0.),('wider',.15)]}
            change=dict(tag=c['tag'],word=c['word'],kind=test_kind(c),matched=int(abs(float(u['db']))<=3))
            change.update(val)
            return change
def collect(group):
    if not group:return None
    return dict(n=len(group),**{a:{k:np.sum([r[a][k] for r in group],axis=0).tolist() for k in group[0][a]} for a in ['exact','wider']})
def main():
    ref,tests=fixed()
    assert sha(SHIFT/'identity.json')=='dbe40301b6d609c5aed68e2aece956ef94c6b5fc8f3cce587f719ae194a2163b'
    words=[r['word'] for r in ref]
    allcases=[d for i,t in enumerate(tests) if (d:=sample(i,t,words)) is not None]
    pos=[t for t in allcases if t['kind']=='positive']
    neg=[t for t in allcases if t['kind']=='foil']
    assert len(pos)==34 and len(neg)==5
    groups=dict(positive=pos,foil=neg,matched=[t for t in pos if t['matched']],other=[t for t in allcases if t['kind']=='other'],
                repeat_word=[t for t in pos if t['word']=='妻子'],uncommon=[t for t in pos if t['word']!='妻子'],
                natural_joint=[t for t in pos if t['exact']['natural'][3]],
                natural_foil=[t for t in neg if t['exact']['natural'][3]])
    groups.update({k:[r for r in allcases if r['tag']==k] for k in ['M013.q03','M080.q03','M008.q03','C14','M019.q02','M017.q02','L002','M068.q01']})
    data={k:collect(v) for k,v in groups.items()}
    assert [data['positive']['exact'][k][3] for k in ['natural','mute','off_mute']]==[25,0,25]
    r=dict(schema='contact8-move.1',script=sha(Path(__file__)),parent=sha(SHIFT/'identity.json'),
           labels=['first','peak_on_source','peak_on_other','first_source','first_other','two_peaks_cover_both','first_with_two'],
           groups=data)
    write_once(HERE/'movement.json',r)
    print('[MOVED]',len(allcases),sha(HERE/'movement.json'))
if __name__=='__main__':main()
