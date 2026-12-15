"""Characterize broad waveform contact alerts without decoding or exporting any recording.
Only undertake the exact pair adjudication for classes which received a .97 alert in fuzzy8.
"""
from fuzzy8 import *
from scipy.signal import butter,sosfiltfilt
filters={k:butter(6,k,'highpass',fs=16000,output='sos') for k in (80,250,500)}
def spectral_details(a,b):
    h=np.hanning(len(a))
    freq=[int(np.argmax(np.abs(np.fft.rfft((u-u.mean())*h,n=16000)))) for u in (a,b)]
    val={}
    for k,f in filters.items():
        x,y=(sosfiltfilt(f,u.astype('d'))[320:-320] for u in (a,b))
        val[str(k)]=abs(corr(x,y))
    return freq,val
def corr(x,y):
    return float(norm_wave(x)@norm_wave(y)) if len(x)>=320 else None
def characterize(x,y,k,l):
    a=x[k-1920:k+1920];b=y[l-1920:l+1920]
    z=corr(a,b);delta=corr(np.diff(a),np.diff(b))
    m=max(-k,-l);n=min(len(x)-k,len(y)-l)
    count=0;run=0;longest=0
    for offset in range(-((-m)//640)*640,n-639,640):
        u=x[k+offset:k+offset+640];v=y[l+offset:l+offset+640]
        good=min(np.std(u),np.std(v))>.001 and abs(corr(u,v))>=.90
        run=(run+1) if good else 0;longest=max(longest,run);count+=int(good)
    def spectral(u):
        p=np.abs(np.fft.rfft(np.hanning(len(u))*(u-u.mean())))**2
        p/=p.sum()+1.e-30
        return max(p),sum(p[120:]),np.sort((u-u.mean())**2)[-8:].sum()/max(1.e-12,sum((u-u.mean())**2))
    vals=np.asarray([spectral(a),spectral(b)])
    extended=[]
    for size in (3840,8000,16000):
        p=max(-size,m);q=min(size,n)
        extended.append(abs(corr(x[k+p:k+q],y[l+p:l+q])))
    return dict(absolute=abs(z),negative=z<0,delta_absolute=abs(delta),
                aligned=longest*.04,total_block_seconds=count*.04,tail_480=extended[0],tail_1s=extended[1],
                tail_2s=extended[2],joint_band_above_500hz=vals[:,1].min(),tonal=vals[:,0].min(),
                joint_eight_peak_energy=vals[:,2].min(),joint_span_sec=(n-m)/16000.)
def summarize():
    src=json.loads((ROOT8/'fuzzy8.json').read_text())
    todo=[];near=src['events']
    training=rows(Path('R06/learn.jsonl'))+rows(ROOT8/'augment.jsonl')
    allowed=set(map(int,open('R08/sets/cleantrain.ids')))
    train={r['id']:(r['audio'],r['sha']) for r in training if r['id'] in allowed}
    assert len(train)==len(allowed)==55801
    for part in ('core','general','cut','reserve','phone','wideA','wideB'):
        for z in rows(ROOT8/(part+'.inputs.jsonl')):todo.append((part,z['audio']))
        if part in ('general','phone'):continue
        for z in rows(ROOT8/(part+('.refs.jsonl' if part=='core' else '.source.jsonl'))):todo.append((part+'_source',z['audio']))
    for r in training:
        if r['id'] not in (93063,98279,82597) and r['ref'] in SOLO:todo.append(('factory',r['audio']))
    for key in ('cold','coldold'):
        for z in rows(Path('R07/panel')/(key+'.refs.jsonl')):todo.append((key,z['audio']))
    assert len(todo)==src['targets']
    targets=[];identifiers=[];signatures=[];xs={}
    for ix,(tag,f) in enumerate(todo):
        if tag not in near:continue
        x,sr=sf.read(f,dtype='float32')
        assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
        xs[ix]=x
        for k,v in anchors(x):
            targets.append(ix);identifiers.append(k);signatures.append(v)
    keys=np.array(signatures,np.uint64);head,link=build64(keys)
    print('[CHECK]',len(xs),len(keys),flush=True)
    found=Counter();cases=defaultdict(list);start=time.time();spectrum=[];train_ids=set()
    for count,(i,(path,p)) in enumerate(train.items(),1):
        y=sound(path,p)
        aa=list(anchors(y))
        pairs=set(hamming8(keys,head,link,np.array([v for k,v in aa],np.uint64)))
        for j,a,d,r in pairs:
            ix=targets[a];k=identifiers[a];l=aa[j][0];x=xs[ix]
            z=abs(corr(x[k-1920:k+1920],y[l-1920:l+1920]))
            if z<.97:continue
            found[todo[ix][0]]+=1;cases[ix,i,l-k].append(characterize(x,y,k,l))
            spectrum.append(spectral_details(x[k-1920:k+1920],y[l-1920:l+1920]))
            train_ids.add(i)
        if not count%20000:print('[CHECK]',count,round(time.time()-start,1),flush=True)
    assert found==near and len(cases)==src['contact_pairs']
    details=defaultdict(list);bykey=defaultdict(set)
    for (ix,i,off),records in cases.items():
        tag=todo[ix][0];bykey[tag].add(ix)
        details[tag].extend(records)
    out={}
    for tag,v in details.items():
        metrics={}
        for k in v[0]:
            a=[float(a[k]) for a in v]
            metrics[k]=[round(min(a),6),round(max(a),6)]
        out[tag]=dict(events=len(v),targets=len(bykey[tag]),ranges=metrics)
    agg=dict(by_category=out,contact_pairs=len(cases),actual_rows=len(train),signal=sha(ROOT8/'fuzzy8.json'))
    print('[RESULT]',agg,flush=True)
    print('[DONE]',json8('resolve8.json',agg),flush=True)
    freq=dict(contacts=len(spectrum),targets=sum(len(v) for v in bykey.values()),training_records=len(train_ids),
        dominant_hz=Counter(f for seq,r in spectrum for f in seq),
        highpass_ranges={k:[round(min(r[k] for _,r in spectrum),6),round(max(r[k] for _,r in spectrum),6)] for k in spectrum[0][1]})
    print('[SPECTRUM]',freq,flush=True)
    print('[DONE]',json8('resolve8.freq.json',freq),flush=True)
if __name__=='__main__':
    try:summarize()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
