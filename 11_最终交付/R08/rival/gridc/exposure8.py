"""Historical-only audit. Does prior speaker-group membership alone predict apparent polarity?"""
from polarity8 import *
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as L
from revoice8 import eligible
from tapes8 import getctc
def describe(mask,v,known,seen,matched,pcm,textsim):
    ii=np.flatnonzero(mask)
    return dict(n=len(ii),known=int(known[ii].sum()),people=len({v[i]['group'] for i in ii if known[i]}),
        previously_reported=int(seen[ii].sum()),matched=int(matched[ii].sum()),pcm=int(pcm[ii].sum()),
        not_matched=int((known[ii]&~matched[ii]).sum()),
        matched_people=len({v[i]['group'] for i in ii if matched[i]}),
        text80=int((textsim[ii]>=.80).sum()),text90=int((textsim[ii]>=.90).sum()),text_exact=int((textsim[ii]==1.).sum()))
def training():
    groups,details,sha=groupbook()
    _,train,_=getfit('hearB')
    refs=[r['ref'] for r in train if r['kind']!='phone']
    assert len(refs)==53901
    v=old_gold('cold')
    assert not any(x.get('source')=='phone' for x in v)
    known=np.array([bool(x['known']) for x in v]);seen=np.array([bool(x['seen_learn']) for x in v])
    matched=np.array([x['known'] and x['group'] in groups for x in v])
    pcm=np.array([x['pcm'] in sha for x in v])
    values=[]
    for i in range(0,len(v),32):
        z=process.cdist([q['ref'] for q in v[i:i+32]],refs,scorer=L.normalized_similarity,
                      score_cutoff=.79999,workers=2)
        values.extend(z.max(1).tolist())
    similar=np.array(values)
    bank,d,y,flags=literal_words()
    assert [z['id'] for z in v]==[z['id'] for z in d['entries']]
    anynew=y[:,64:].any(1)
    numeric=lambda k:np.asarray(list(map(len,bank[64:])))==k
    masks=dict(all=np.ones(len(v),bool),positive=anynew,empty=~y.any(1),miss=(d['P']&~d['H']).any(1),
               double=y[:,64:][:,numeric(2)].any(1),doublemiss=(d['P']&~d['H'])[:,numeric(2)].any(1))
    masks.update({t:y[:,j] for j,t in enumerate(bank) if j>=64})
    eligible_mask=np.zeros(len(v),bool);both=np.zeros(len(v),bool);donormiss=np.zeros(len(v),bool)
    for word in bank[64:]:
        same=masks[word]
        for i in np.flatnonzero(same):
            permitted=eligible(v,i)&same
            eligible_mask|=permitted
            if not matched[i]:
                both|=permitted&~matched
                donormiss|=permitted
    masks.update(cross=eligible_mask,both_not_matched=both,donor_not_matched=donormiss)
    assert eligible_mask.sum()==42
    result=dict(groups=details,reference_rows=len(refs),labels={})
    for tag,mask in masks.items():
        result['labels'][tag]=describe(mask,v,known,seen,matched,pcm,similar)
    return result
def rates(labels,pred,keep):
    u=labels&keep;v=~labels&keep
    return dict(negative=int(u.sum()),affirmative=int(v.sum()),negative_win=int((pred&u).sum()),affirmative_win=int((~pred&v).sum()),
       balanced=round(float((pred[u].mean()+(~pred[v]).mean())/2),6) if u.any() and v.any() else None)
@torch.inference_mode()
def challenge():
    # Post hoc no-audio challenge to an apparent binary result; unusable for recognition.
    data,d=cohort();labels=np.array([row['negative'] for row,h in data])
    seen=np.array([row['known'] for row,h in data])
    guard=np.array([row['guard'] for row,h in data],bool)
    clips=[h for row,h in data]
    masks=dict(all=np.ones(len(data),bool),guarded=guard,matched=seen)
    out={'bad_rule':{k:rates(labels,seen,m) for k,m in masks.items()}}
    # Greedy spelling control. If neither spelling occurs, leave unanswered.
    _,clf,chars=getctc('hearB','cpu')
    def guess(x):
        seq=clf(x.float()).argmax(-1).unique_consecutive().tolist()
        text=''.join(chars[int(i)] for i in seq if i)
        return -1 if POS not in text else int(NEG in text)
    g=np.array(list(map(guess,clips)))
    out['spelling']={k:dict(rates(labels,g==1,m&(g>=0)),unanswered=int((m&(g<0)).sum())) for k,m in masks.items()}
    previous=json.loads((HERE/'polarity8.json').read_text())
    assert previous['cohort']==json.loads(json.dumps(d))
    w,r,*_=material('hearB','cold')
    ia,ineg=w.index(POS),w.index(NEG)
    refs=torch.stack([resample(r[j],16) for j in [ia,ineg]]).float()
    for name in ('gridB','gridC'):
        model=restore(name)
        a,_=score(model,model.key(refs),clips)
        with np.load(MODELHOME[name]/f'scores.{name}.cold.npz') as z:
            assert z['words'].tolist()==w
            b=z['bg'][:,[ia,ineg]]
        p=previous['systems'][name]
        variants=dict(raw=a,adjusted=a-.60*np.quantile(b,.985,axis=0))
        items={k:{key:rates(labels,s[:,1]>s[:,0],m) for key,m in masks.items()} for k,s in variants.items()}
        assert items['raw']['all']['balanced']==p['all']['balanced']
        assert items['raw']['guarded']['balanced']==p['guard']['balanced']
        out[name]=items
    return out
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    out=dict(source=digest(Path(__file__)),polarity=digest(HERE/'polarity8.json'),
        historical=training(),contrast=challenge())
    for k in ('positive','double','doublemiss','empty','cross','both_not_matched'):note('[GROUP]',k,out['historical']['labels'][k])
    note('[NO-AUDIO]',out['contrast']['bad_rule'])
    write('exposure8.json',out)
if __name__=='__main__':main()
