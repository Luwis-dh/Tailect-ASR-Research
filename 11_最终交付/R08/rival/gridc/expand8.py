"""Factor true archive-bank growth 64→74, exact average over all 2^10 nested subbanks."""
from ceval8 import *
from itertools import combinations
from math import comb
from collections import defaultdict
def literal_words():
    bank=sorted(detail8.prev.SOLO)+[e['word'] for e in getpart('coldref')]
    d=detail8.parsed('cold',bank);texts=[r['ref'] for r in d['entries']]
    assert len(bank)==74 and len(texts)==250
    y=np.array([[s in t for s in bank] for t in texts],bool)
    assert np.array_equal(d['P'],y[:,64:]) and np.array_equal(d['N'],~d['P'])
    assert y.sum()==84 and y[:,64:].sum()==50 and y[:,64:].any(1).sum()==50
    assert not (y[:,:64].any(1)&~y[:,64:].any(1)).any()
    def spans(t,s):return [(i,i+len(s)) for i in range(len(t)) if t.startswith(s,i)]
    older=y[:,:64];contained=np.zeros_like(older);intersects=np.zeros_like(older)
    for i,z in enumerate(texts):
        ns=[p for w in bank[64:] for p in spans(z,w)]
        for j in np.flatnonzero(older[i]):
            rows=spans(z,bank[j])
            contained[i,j]=all(any(l<=a and b<=h for l,h in ns) for a,b in rows)
            intersects[i,j]=any(max(l,a)<min(h,b) for a,b in rows for l,h in ns)
    flags=dict(within=older&contained,partial=older&intersects&~contained,outside=older&~intersects)
    assert np.array_equal(sum(flags.values()),older.astype(int))
    return bank,d,y,flags

def count(a,y,t,which):
    v=a[:,which];m=y[:,which]
    top=(v==v.max(1)[:,None]);test=v>t
    assert np.all(top.sum(1)==1)
    empty=~y.any(1)
    def group(mask):
        u=m&mask
        f=(~m)&test&mask
        return [int(u.sum()),int((u&top).sum()),int((u&test).sum()),int(f.sum()),
                int((f.any(1)&empty).sum()),int((u&test&top).sum())]
    return np.asarray(group(which<64)+group(which>=64)+[int((test.any(1)&empty).sum())],dtype=np.int64)
def unpack(row):
    def view(z):return dict(zip(('events','first','hit','fp','empty','first_hit'),[round(float(v),6) for v in z],strict=True))
    return dict(original=view(row[:6]),additional=view(row[6:12]),all_empty=round(float(row[12]),6))
def topinfo(a,b,y,mm,enabled):
    t=cutoff(b[:,enabled]);v=a[:,enabled]
    best=v.max(1)[:,None]
    test=a[:,:64]>t
    return {k:dict(n=int(m.sum()),rows=int(m.any(1).sum()),first=int((m&(a[:,:64]==best)).sum()),hit=int((m&test).sum()))
       for k,m in mm.items()}
def run(name,bank,d,y,flags):
    path=MODELHOME[name]/f'scores.{name}.cold.npz'
    with np.load(path) as z:
        ix=[z['words'].tolist().index(w) for w in bank]
        assert z['ids'].tolist()==[r['id'] for r in d['entries']]
        assert np.array_equal(y,z['y'][:,ix])
        a,b=z['raw'][:,ix],z['bg'][:,ix]
    old=np.arange(64);new=np.arange(64,74);allwords=np.arange(74)
    t0=cutoff(b[:,old]);t1=cutoff(b);tn=cutoff(b[:,new])
    assert t1>=t0 and t1>=tn
    oldmask=~y.any(1)
    no_new=(a[:,new].max(1)<=t1)&oldmask
    assert no_new.sum()==oldmask.sum()
    output=dict(scores=digest(path),base_cut=round(t0,6),full_cut=round(t1,6),new_cut=round(tn,6),
           new_only=unpack(count(a,y,tn,new)),new_full_cut=unpack(count(a,y,t1,new)),
           old_labels=topinfo(a,b,y,flags,old),joint_labels=topinfo(a,b,y,flags,allwords),steps={})
    def first(ids):return a[:,ids].max(1)
    other=(a[:,:64]==first(old)[:,None])&y[:,:64]
    won=(a[:,64:]==first(new)[:,None])&y[:,64:]
    output['old_wins_lost']=int((other&(a[:,:64]<first(allwords)[:,None])).sum())
    output['new_wins_lost']=int((won&(a[:,64:]<first(allwords)[:,None])).sum())
    for k in range(11):
        fixed=[];reset=[];cuts=[];exposures=np.zeros(10,int)
        for sub in combinations(new,k):
            add=np.array(sub,dtype=int)
            ix=np.concatenate((old,add));threshold=cutoff(b[:,ix])
            exposures[add-64]+=1
            fixed.append(count(a,y,t0,ix));reset.append(count(a,y,threshold,ix));cuts.append(threshold)
        assert len(fixed)==comb(10,k) and len(set(exposures))==1
        output['steps'][str(k)]=dict(choices=len(fixed),cuts=np.quantile(cuts,[0,.5,1]).round(6).tolist(),
            fixed=unpack(np.mean(fixed,0)),rebuild=unpack(np.mean(reset,0)))
    note('[END]',name,output['base_cut'],output['full_cut'],output['new_cut'],output['old_wins_lost'],output['new_wins_lost'])
    return output
def main():
    bank,d,y,flags=literal_words()
    out=dict(code=digest(Path(__file__)),method='averaging all subsets, old 64 held fixed; no new data',
             original=dict(terms=int(y[:,:64].any(0).sum()),positive_rows=int(y[:,:64].any(1).sum()),
                 events=int(y[:,:64].sum()),nested=int(flags['within'].sum()),partial=int(flags['partial'].sum()),
                 outside=int(flags['outside'].sum())),new_rows=50,empty=200,systems={})
    note('[LABELS]',out['original'])
    for name in ('gridB','gridC'):out['systems'][name]=run(name,bank,d,y,flags)
    write('expand8.json',out)
if __name__=='__main__':main()
