"""Additional waveform contact checks against the actual 55,801 authorized training rows.
No identity inference, transcriptions, predictions, or per-record exports."""
from group8 import *
from wave8 import anchors,norm_wave
from qc8 import sound
import numba,soundfile as sf,time,traceback
@numba.njit
def build64(keys):
    head=np.full((4,65536),-1,np.int32);link=np.full((4,len(keys)),-1,np.int32)
    for i in range(len(keys)):
        for b in range(4):
            k=(keys[i]>>np.uint64(b*16))&np.uint64(65535)
            link[b,i]=head[b,k];head[b,k]=i
    return head,link
@numba.njit
def hamming8(keys,head,link,seq):
    out=[]
    for j in range(len(seq)):
        for invert in range(2):
            s=seq[j] if invert==0 else ~seq[j]
            for b in range(4):
                k=(s>>np.uint64(b*16))&np.uint64(65535)
                i=head[b,k]
                while i!=-1:
                    v=s^keys[i];d=0
                    while v and d<=8:
                        v&=v-np.uint64(1);d+=1
                    if d<=8:out.append((j,i,d,invert))
                    i=link[b,i]
    return out
def test_candidate():
    rng=np.random.default_rng(810823)
    a=rng.integers(0,2**64-1,size=2048,dtype=np.uint64)
    head,link=build64(a)
    for n in range(4):
        s=a.copy()
        for k in range(n):s^=np.uint64(1)<<np.uint64(k*16+5)
        for sign in range(2):
            x=s if not sign else ~s
            got={(j,i,d,r) for j,i,d,r in hamming8(a,head,link,x)}
            assert all((j,j,n,sign) in got for j in range(len(s)))
    x=rng.normal(0,.12,size=48000).astype('f')
    aa=list(anchors(x));keys=np.array([s for _,s in aa],np.uint64)
    h0,l0=build64(keys)
    quality={}
    for tag,y in [('weak',x*.035),('cut',x[317:-355]),('invert',-x),('noise',x+rng.normal(0,.003,len(x)).astype('f')),
                  ('other',rng.normal(0,.12,len(x)).astype('f'))]:
        b=list(anchors(y))
        matches=set(hamming8(keys,h0,l0,np.array([v for _,v in b],np.uint64)))
        count=0
        for j,i,d,r in matches:
            k=aa[i][0];l=b[j][0]
            score=np.abs(norm_wave(x[k-1920:k+1920])@norm_wave(y[l-1920:l+1920]))
            count+=score>=.97
        quality[tag]=int(count)
        if tag in ('cut','invert','noise'):assert count>0
        elif tag=='other':assert count==0
    return quality
def run():
    test=test_candidate()
    if '--smoke' in sys.argv:
        print('[CHECK]',test);return
    training=rows(Path('R06/learn.jsonl'))+rows(ROOT8/'augment.jsonl')
    allowed=set(map(int,open('R08/sets/cleantrain.ids')))
    train={r['id']:(r['audio'],r['sha']) for r in training if r['id'] in allowed}
    assert len(train)==len(allowed)==55801
    todo=[]
    for part in ('core','general','cut','reserve','phone','wideA','wideB'):
        for z in rows(ROOT8/(part+'.inputs.jsonl')):todo.append((part,z['audio']))
        if part in ('general','phone'):continue
        for z in rows(ROOT8/(part+('.refs.jsonl' if part=='core' else '.source.jsonl'))):todo.append((part+'_source',z['audio']))
    for r in training:
        if r['id'] not in (93063,98279,82597) and r['ref'] in SOLO:todo.append(('factory',r['audio']))
    for key in ('cold','coldold'):
        for z in rows(Path('R07/panel')/(key+'.refs.jsonl')):todo.append((key,z['audio']))
    assert len(todo)==2426+1085+78
    def read(index):
        y,sr=sf.read(todo[index][1],dtype='float32')
        assert sr==16000 and y.ndim==1 and np.isfinite(y).all()
        return y
    targets=[];identifiers=[];signatures=[];full=defaultdict(set);uncovered=Counter()
    for idx,(category,p) in enumerate(todo):
        x=read(idx)
        full[hashlib.sha256(x.tobytes()).digest()].add(idx)
        n=0
        for j,s in anchors(x):
            targets.append(idx);identifiers.append(j);signatures.append(s);n+=1
        if not n:uncovered[category]+=1
    keys=np.array(signatures,np.uint64);head,link=build64(keys)
    print('[CHECK] targets',len(todo),'anchors',len(keys),'short/weak',uncovered,'synthetic',test,flush=True)
    hits=defaultdict(list);exact=Counter();used=0;compares=0;count=0;near=Counter();maximum=0.
    start=time.time()
    for i,(path,p) in train.items():
        count+=1;y=sound(path,p)
        for idx in full.get(hashlib.sha256(y.tobytes()).digest(),()):exact[todo[idx][0]]+=1
        aa=list(anchors(y));used+=len(aa)
        pairs=set(hamming8(keys,head,link,np.array([s for k,s in aa],np.uint64)))
        for j,a,d,r in pairs:
            compares+=1;ix=targets[a];k=identifiers[a];l=aa[j][0];x=read(ix)
            z=float(abs(norm_wave(x[k-1920:k+1920])@norm_wave(y[l-1920:l+1920])))
            maximum=max(z,maximum)
            if z<.97:continue
            hits[ix,i,l-k].append(k)
            near[todo[ix][0]]+=1
        if count%10000==0:print('[PROGRESS]',count,used,compares,round(time.time()-start,1),'contacts',sum(near.values()),flush=True)
    out=dict(records=count,targets=len(todo),categories=Counter(k for k,p in todo),no_anchors=uncovered,
             anchors=len(keys),training_anchors=used,comparisons=compares,maximum=round(maximum,6),threshold=.97,
             exact=exact,events=near,contact_pairs=len(hits),multi=sum(max(t)-min(t)>=1920 for t in hits.values()),
             simulated=test)
    print('[RESULT]',out,flush=True)
    print('[DONE]',json8('fuzzy8.json',out),flush=True)
if __name__=='__main__':
    try:run()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
