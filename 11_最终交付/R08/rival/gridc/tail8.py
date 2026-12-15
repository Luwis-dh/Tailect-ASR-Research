"""Negative-only tail normalization. Diagnostic on historical proxy/cold. No query labels used in scoring."""
from scale8 import *
PLAN='tail-rule.json'
VERSIONS=('raw','duration','word','joint')
def rule():
    return dict(script=digest(Path(__file__)),base=digest(HERE/'scale8.py'),groups=digest(HERE/'scale8.json'),
        role='post-hoc diagnostic after open historical results; never a blinded validation',
        model='gridB',secondary='gridC',candidate='joint',reference='raw',controls=['duration','word'],
        fit='2048 matched-speaker background clips from learn and augment; no use of query scores for calibration',
        calibration='unaltered 1024 historical training backgrounds, strict global maximum over the enrolled bank',
        transform='per dictionary term q=.975, slope = mean positive excess, shrink 50% to median, minimum .05, subtract log(duration). Clip lengths below 13 and above 130 frames.',
        desired='at least three additional proxy targets over threshold, no extra empty rows on proxy or cold; plus >=1 extra eligible cold target crossing the same rule. Never a production decision.',
        secondary_metrics='first, area, gated first, new-vs-old words, misses, false-alarm counts on unused training backgrounds and competition as the lexicon grows.')
def build(x,lens):
    assert len(x)==2048 and len(x)==len(lens)
    q=np.quantile(x,.975,axis=0)
    excess=np.maximum(x-q,0.)
    beta=excess.sum(0)/(excess>0).sum(0).clip(min=1)
    scale=np.median(beta)
    smoothed=((beta+scale)*.5).clip(min=.05)
    length=np.log(np.clip(lens,13,130)).mean()
    def normalize(s,t,key):
        if key=='raw':return s
        u=(s-q)/smoothed if key in ('word','joint') else (s-np.median(q))/scale
        if key in ('duration','joint'):u=u-(np.log(np.clip(t,13,130))-length)[:,None]
        assert np.isfinite(u).all()
        return u
    assert scale>.05 and smoothed.min()>=.05
    return normalize,dict(threshold=basic(q),scale=basic(beta),slope=round(float(scale),6),
                          reference_frames=round(float(np.exp(length)),5))
def subset_eval(pred,top,y,n):
    good=pred&y;bad=pred&n
    negs=bad.sum(0)
    return dict(pos=int(y.sum()),negative=int(n.sum()),first=int((top&y).sum()),hit=int(good.sum()),
                first_hit=int((good&top).sum()),fp=int(bad.sum()),fp_rows=int(bad.any(1).sum()),
                fp_words=int((negs>0).sum()),top5_fp=int(np.sort(negs)[-5:].sum()))
def views(a,b,y,w,part):
    test=a>cutoff(b)
    top=a.max(1,keepdims=True)==a
    m=y.any(1)
    base=dict(all=subset_eval(test,top,y,~y),empty=int((~m&test.any(1)).sum()),empty_den=int((~m).sum()),
              fp_on_positive=int(((test&~y).any(1)&m).sum()),ap=round(float(average_precision_score(y.ravel(),a.ravel())),6))
    if part=='cold':
        stock=sorted(detail8.prev.SOLO)
        z=stock+[e['word'] for e in getpart('coldref')]
        old=detail8.parsed('cold',z)
        assert len(stock)==64 and len(z)==74 and set(stock)==set(MASK)
        order=np.array([w.index(t) for t in z]);chosen=order[64:]
        x=y[:,chosen]
        known=old['P'];negative=old['N']
        assert known.sum()==50 and (~m).sum()==200 and x.shape==known.shape
        assert not (known&~x).any()
        for tag,ix in [('original64',order[:64]),('added10',chosen)]:
            base[tag]=subset_eval(test[:,ix],top[:,ix],y[:,ix],~y[:,ix])
            base[tag]['empty']=int((~m&test[:,ix].any(1)).sum())
        eligible=subset_eval(test[:,chosen],top[:,chosen],known,negative)
        eligible['v51miss']=int((known&~old['H']).sum())
        eligible['miss_hit']=int((test[:,chosen]&known&~old['H']).sum())
        eligible['new_false']=int((test[:,chosen]&negative&~old['H']).sum())
        eligible['excluded_literal']=int((x&~known).sum())
        base['eligible']=eligible
        double=np.array([len(t)==2 for t in old['words']])[None,:]
        base['double']=subset_eval(test[:,chosen],top[:,chosen],known&double,negative&double)
        base['double']['miss_hit']=int((test[:,chosen]&known&~old['H']&double).sum())
        base['alias_not_literal']=int((~x&~known&~negative).sum())
        assert base['original64']['pos']+base['added10']['pos']==84
        assert base['original64']['fp']+base['added10']['fp']==base['all']['fp']
    return base
def compare(z):
    a=z['proxy']['joint'];b=z['proxy']['raw'];u=z['cold']['joint'];v=z['cold']['raw']
    d={'proxy_more':a['all']['hit']>=b['all']['hit']+3,
       'proxy_empty':a['empty']<=b['empty'],'cold_empty':u['empty']<=v['empty'],
       'cold_more':u['eligible']['hit']>=v['eligible']['hit']+1}
    return dict(gates=d,passed=all(d.values()))
@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if '--seal' in sys.argv:write(PLAN,rule());return
    assert json.loads((HERE/PLAN).read_text())==rule()
    ref=json.loads((HERE/'scale8.json').read_text())
    tic=time.monotonic()
    g,cells,info,ids=partitions()
    _,xs=fitdata('hearB')
    sizes={k:np.asarray([len(xs[i]) for i in nums]) for k,nums in cells.items()}
    for key,s in sizes.items():info[key]['frames']=basic(s)
    assert info==ref['groups']
    remaining=[xs[i] for i in ids[1024:]]
    cuts=np.cumsum([len(z) for z in cells.values()])[1:-1]-1024
    out=dict(seal=digest(HERE/PLAN),sets={},verdict={})
    for name in ('gridB','gridC'):
        net=restore(name);sets={}
        for part in ('proxy','cold'):
            w,r,q,v,y=material('hearB',part)
            path=MODELHOME[name]/f'scores.{name}.{part}.npz'
            assert digest(path)==ref['sets'][part][name]['prediction']
            with np.load(path) as z:
                assert z['words'].tolist()==w and z['ids'].tolist()==[f['id'] for f in v] and np.array_equal(y,z['y'])
                a,b=z['raw'],z['bg']
            key=net.key(torch.stack([resample(t,16) for t in r]).float())
            rerun,_=score(net,key,remaining)
            train=dict(zip(cells,[b]+list(np.split(rerun,cuts)),strict=True))
            pair=('same_learn','same_augment')
            join=lambda obj:np.concatenate([obj[k] for k in pair])
            normalize,h=build(join(train),join(sizes))
            rows=dict(fit=h)
            nq=np.array(list(map(len,q)))
            for trial in VERSIONS:
                calibrated=normalize(a,nq,trial)
                training={k:normalize(s,sizes[k],trial) for k,s in train.items()}
                bg=training['original'];mark=cutoff(bg)
                report=views(calibrated,bg,y,w,part)
                report['background']={k:int((s.max(1)>mark).sum()) for k,s in training.items()}
                report['threshold']=round(mark,6)
                assert report['background']['original']<=10
                if trial=='raw':
                    base=ref['sets'][part][name]['recalibration']['original']
                    assert report['threshold']==base['threshold'] and report['empty']==base['empty']
                    assert all(report['background'][k]==r['count'] for k,r in base['background'].items())
                    assert all(report['all'][k]==base[k] for k in ('fp','hit'))
                if trial=='joint':
                    report['growth']=sweep(calibrated,y,bg)
                    assert report['growth']['permutations']==ref['sets'][part][name]['growth']['permutations']
                note('[TAIL]',name,part,trial,report['all']['hit'],report['all']['fp'],report['empty'],report['ap'],report.get('eligible',{}).get('hit'),round(time.monotonic()-tic,1))
                rows[trial]=report
            sets[part]=rows
        out['sets'][name]=sets;out['verdict'][name]=compare(sets)
        note('[DECISION]',name,out['verdict'][name])
    write('tail8.json',out)
if __name__=='__main__':main()
