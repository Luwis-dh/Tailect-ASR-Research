"""Score every meaning in every proposed blank. Independent of proposal identity.
Only cached V5.1 text and an alignment with the same recording are used.
Never send a transcript outside the authorized evaluation environment.
"""
from scope import *
import numpy as np,torch,time
from collections import defaultdict
from word8 import flat,stripped
from reader8 import Read
from fetchbert8 import SIG
torch.set_num_threads(2);torch.set_num_interop_threads(1)
AUDIO=HERE/'private1';ROOM=HERE/'private2'
GLOSSES=['自己','本人','老婆','祖母','祖父']
RADII=[.28,.48]
SIDE=.12
def limits(obs,raw,a,b):
    if len(obs)!=len(raw) or not len(raw):return '', '', '', False
    assert (np.diff(obs)>=0).all()
    i=int(np.searchsorted(obs,a,side='left'))
    j=int(np.searchsorted(obs,b,side='right'))
    return raw[:i][-24:],raw[j:][:24],raw[i:j],True
def contexts(test,scores):
    c,path,g,entry=test
    raw=flat(stripped(entry['parts'][0]['raw']))[0]
    pos=scores['ctc'].astype('float64')/13.
    v=scores['grid'][0]
    peaks=np.argmax(v,axis=0)
    yields=[limits(pos,raw,t/13.-r,t/13.+r) for r in RADII for t in peaks]
    # Oracle used for all labels equally, never to select the claimed time.
    a,b=c['span']
    yields+=[limits(pos,raw,a-SIDE,b+SIDE)]
    # Also include shifts of both boundaries to expose unstable time assumptions.
    yields+=[limits(pos,raw,a-SIDE+d,b+SIDE+d) for d in (-.15,.15)]
    return yields
class Language:
    def __init__(self,words):
        self.read=Read('cpu')
        self.words=words;self.tbl=defaultdict(list)
        for j,w in enumerate(words):
            idx=self.read.tokens(w)
            assert len(idx)==len(w) and self.read.tok.unk_token_id not in idx
            self.tbl[len(idx)].append((j,idx))
        self.prior=self.score([('','')])[0]
    @torch.inference_mode()
    def score(self,ctx):
        ans=np.empty((len(ctx),len(self.words)),dtype=np.float64)
        r=self.read
        pairs=[(r.tokens(l),r.tokens(q)) for l,q in ctx]
        for n,idx in self.tbl.items():
            select,sub=zip(*idx,strict=True)
            cols=torch.as_tensor(sub).T.contiguous()
            for a in range(0,len(ctx),32):
                v=pairs[a:a+32]
                ids=[torch.tensor([r.start,*l,*([r.mask]*n),*q,r.end]) for l,q in v]
                pos=torch.tensor([1+len(l) for l,q in v])[:,None]+torch.arange(n)[None,:]
                inputs=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True)
                assert (inputs[torch.arange(len(v))[:,None],pos]==r.mask).all()
                h=r.m.bert(input_ids=inputs,attention_mask=(inputs!=0).long()).last_hidden_state
                loc=h[torch.arange(len(v))[:,None],pos]
                logits=r.m.cls(loc).float().log_softmax(-1)
                ll=logits.gather(2,cols[None].expand(len(v),n,-1)).double().mean(1)
                ans[a:a+len(v),list(select)]=ll.numpy()
        assert np.isfinite(ans).all()
        return ans
def prepare():
    assert sha(CACHE)=='6108b155dd8a0f55f4b6dff5d9fda7a6f1545d6880a7d3e03b916dd8594266a0'
    assert sha(AUDIO/'identity.json')=='96af8e567e66375324455c9441f079f3dc890fad81db2bed75282e7c24f1b61e'
    assert not ROOM.is_symlink()
    ROOM.mkdir(exist_ok=True,mode=0o700)
    assert ROOM.stat().st_mode&0o077==0
    ds=[Path(__file__),HERE/'scope.py',C/'reader8.py',C/'fetchbert8.py',C/'word8.py',AUDIO/'identity.json']
    d=dict(bert=SIG,files={f.name:sha(f) for f in ds},radii=RADII,side=SIDE)
    write_once(ROOM/'identity.json',d)
    return sha(ROOM/'identity.json')
def main():
    sig=prepare();ref,tests=fixed();tic=time.monotonic()
    names=[v['word'] for v in ref]+GLOSSES
    assert len(names)==len(set(names))
    lm=Language(names)
    print('[TEXT START]',len(names),sig)
    for i,test in enumerate(tests):
        target=ROOM/('%03d.npz'%i)
        path=AUDIO/target.name
        src=sha(path)
        if target.exists():
            with np.load(target) as z:assert z['identity']==sig and z['source']==src
            continue
        with np.load(path) as z:
            assert z['identity']==sha(AUDIO/'identity.json') and z['index']==i
            c=contexts(test,z)
        contexts_seen=list(dict.fromkeys((l,r) for l,r,_,_ in c))
        values=lm.score(contexts_seen)
        ordering=[contexts_seen.index((l,r)) for l,r,_,_ in c]
        logp=values[ordering];lift=logp-lm.prior
        assert np.isfinite(lift).all() and lift.shape==(2*len(ref)+3,len(names))
        # Binary diagnostics only, no saved text or positions within the transcript.
        leak=np.asarray([[w in l or w in r for w in names] for l,r,old,yes in c])
        cut=np.asarray([[w in old for w in names] for l,r,old,yes in c])
        stats=np.asarray([[len(l),len(r),len(old),int(yes)] for l,r,old,yes in c],dtype=np.int16)
        tmp=target.with_suffix('.writing')
        with open(tmp,'wb') as f:
            np.savez_compressed(f,index=i,identity=sig,source=src,score=lift,prior=lm.prior,leak=leak,cut=cut,stats=stats)
            f.flush();os.fsync(f.fileno())
        tmp.replace(target)
        if not i or (i+1)%6==0:print('[TEXT]',i+1,round(time.monotonic()-tic,2))
    print('[TEXT READY]',len(tests),round(time.monotonic()-tic,2))
if __name__=='__main__':main()
