"""Does word search collapse to greedy character matching? Diagnostic only.
Pseudo-transcripts are never written. Ties are averaged instead of sorted by dictionary order.
"""
from ceval8 import *
from tapes8 import getctc
from sklearn.metrics import average_precision_score
from localproof8 import at_position
def greedy(rows,head,chars):
    outputs=[]
    for i in range(0,len(rows),96):
        group=rows[i:i+96]
        y=head(torch.cat(group).float()).argmax(1)
        for part in y.split(list(map(len,group))):
            ids=torch.unique_consecutive(part)
            outputs.append(''.join(chars[i] for i in ids.tolist() if i))
    return outputs
def common(q,t):
    # Edit distance from t to the nearest contiguous substring of q, divided by len(t).
    if not t:return 0.
    if t in q:return 1.
    if set(q).isdisjoint(t):return 0.
    prev=[0]*(len(q)+1)
    for n,a in enumerate(t):
        line=[n+1]
        for i,b in enumerate(q):
            line.append(min(prev[i]+(a!=b),line[-1]+1,prev[i+1]+1))
        prev=line
    return 1.-min(prev)/len(t)
def tie_stats(s,y):
    rows,cols=np.where(y)
    v=s[rows,cols,None]
    best=(s[rows]>v).sum(1)
    same=(s[rows]==v).sum(1)
    def hit(k):return round(float(np.sum(np.clip((k-best)/same,0,1))),5)
    return dict(events=int(y.sum()),first_expected=hit(1),five_expected=hit(5),
            sole_first=int(((best==0)&(same==1)).sum()),tied_first=int(((best==0)&(same>1)).sum()),
            ap=round(float(average_precision_score(y.ravel(),s.ravel())),6))
def check_panel(name,p,head,chars):
    w,rt,xs,v,y=material('hearB',p)
    templates=greedy(rt,head,chars)
    transcript=greedy(xs,head,chars)
    path=MODELHOME[name]/f'scores.{name}.{p}.npz'
    with np.load(path) as z:
        assert z['words'].tolist()==w and np.array_equal(z['y'],y)
        assert z['ids'].tolist()==[r['id'] for r in v]
        a,t,b=z['raw'],z['t'],z['bg']
    center=at_position(y,t,positions(w,xs,v,y)[0])[0]
    acoustic=np.array([[common(u,s) for s in templates] for u in transcript])
    spelled=np.array([[common(u,s) for s in w] for u in transcript])
    first=(-a).argsort(1).argsort(1)==0
    same=np.array([a==b for a,b in zip(templates,w)])[None,:]
    empty=np.array([not a for a in templates])[None,:]
    seen=np.array([all(c in chars for c in s) for s in w])[None,:]
    miss=spelled<1.
    masks=dict(all=np.ones_like(y),short=np.array([len(s)==2 for s in w])[None,:],
       template_exact=same,template_wrong=~same,template_blank=empty,query_exact=~miss,
       query_miss=miss,both_wrong=~same&miss,near_sounds_exact=acoustic==1.,
       neither_character=acoustic==0.,both_wrong_disjoint=~same&miss&(acoustic==0.),unseen_character=~seen)
    selected=a>cutoff(b)
    def summary(mask):
        result={}
        for k,m in masks.items():
            test=mask&m
            result[k]=dict(n=int(test.sum()),first=int((first&test).sum()),
             first_weak=int((first&test&center).sum()),accepted=int((selected&test).sum()),
             accepted_weak=int((selected&test&center).sum()))
        return result
    detail=dict(source=digest(path),terms=len(w),support_greedy_exact=int(same.sum()),empty=int(empty.sum()),
        unseen_char_templates=int((~seen).sum()),lexical_on_acoustic=tie_stats(acoustic,y),
        lexical_on_spelling=tie_stats(spelled,y),grid=tie_stats(a,y),groups=summary(y))
    if p=='cold':
        vocab=sorted(detail8.prev.SOLO)+[r['word'] for r in getpart('coldref')]
        d=detail8.parsed('cold',vocab)
        cold=np.zeros_like(y);m=np.zeros_like(y)
        for j,word in enumerate(d['words']):
            if len(word)==2:
                cold[:,w.index(word)]=d['P'][:,j]
                m[:,w.index(word)]=d['P'][:,j]&~d['H'][:,j]
        assert cold.sum()==15 and m.sum()==3
        detail['novel_two']=summary(cold);detail['novel_miss']=summary(m)
    return detail
@torch.inference_mode()
def main(name):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    _,head,chars=getctc('hearB','cpu')
    out=dict(source=digest(Path(__file__)),hear=digest(D/'hearB.pt'),name=name,checks={})
    for part in ('proxy','cold'):
        r=check_panel(name,part,head,chars)
        out['checks'][part]=r
        note('[TEXT-ONLY]',part,r['lexical_on_acoustic'],r['lexical_on_spelling'],r['grid'])
        note('[NO-OVERLAP]',part,r['support_greedy_exact'],r['groups']['both_wrong'],r['groups']['both_wrong_disjoint'])
    write('shortcut.'+name+'.json',out)
if __name__=='__main__':main(sys.argv[1])
