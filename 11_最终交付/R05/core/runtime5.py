"""R05 online retrieval. Build once with python R05/runtime5.py build dev check, then build lock.
The service has no dependency on ephemeral feature caches. A register() call replaces the
optional final query in memory. Use speech only for that column. Positions include both ends.
"""
from pathlib import Path
import json,sys,threading,time
import numpy as np
import torch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import base,detector as dt,localize as lt,combine
from alt import portable as po
from contextlib import contextmanager
MUTEX=threading.RLock()
BG=D/'runtime5.bg.pt'
KEYS=('direct1e1400','context1e1400','label1e1400','one2200','many2200')

@contextmanager
def precision(level):
    old=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(level)
        yield
    finally:
        torch.set_float32_matmul_precision(old)

def readfile(path):
    return torch.load(path,weights_only=True,map_location='cpu',mmap=True)

def models():
    m,chars=dt.loadnet()
    return m,chars,dt.loadmetric(1,1400),lt.tower()

def query(md,qs,ranges,words,aug):
    m,_,net,tower=md
    with precision('highest'):
        q=dt.buildq(net,m,qs,ranges,aug)
    with precision('high'):
        t=lt.makebank(tower,dt.prep(m,qs),ranges,dt.prep(m,aug))
    return dict(words=words,q=q,t=t)

def prep(md,xs,pad=False):
    # Offline batches are zero padded. For a request, pad the longest clip too so
    # Conv1d sees the same type of neighbours in single- and multi-clip requests.
    if pad:
        padlen=max(map(len,xs))+3
        xs=list(xs)+[xs[0].new_zeros((padlen,5,1024))]
    ys=[]
    for prec in ('highest','high'):
        with precision(prec):
            v=dt.prep(md[0],xs)
            ys.append(v[:-1] if pad else v)
    return ys

def raw(md,bank,ys,pad=False):
    m,chars,net,tower=md
    with precision('highest'):
        d,c,loc,a,at=dt.scoreframes(m,chars,net,bank['q'],ys[0],bank['words'])
    with precision('high'):
        inp=ys[1]
        if pad:
            # Online engineering correction only. The trained tower normalizes
            # [B,T,C] along time. Keep that operation and its frozen parameters,
            # but give 12 s service windows a fixed 14 s normalization horizon.
            n=max(182,max(map(len,inp))+3)
            inp=inp+[inp[0].new_zeros((n,1536))]
        u,v,where=lt.detect(tower,bank['t'],inp)
    n=len(d)
    return [d,c,a,u[:n],v[:n]],dict(context1e1400_loc=loc,label1e1400_loc=at,many2200_loc=where[:n])

def calibrate(md,bank,bg):
    scores,_=raw(md,bank,bg)
    bank['stats']=torch.stack([torch.stack((s.mean(0),s.std(0).clamp_min(.02))) for s in scores])

def score(md,bank,xs,ys,params,pad=False,prefix=0):
    scores,locs=raw(md,bank,ys,pad)
    scores=[s[prefix:] for s in scores]
    d={k:v[prefix:].cpu().numpy() for k,v in locs.items()}
    for k,s,(mu,sd) in zip(KEYS,scores,bank['stats']):
        d[k]=s.cpu().numpy()
        d[k+'z']=((s-mu)/sd).cpu().numpy()
    a,b=po.infer(bank['alt'],xs,details=True)
    d.update(port_avg_direct=a[0],port_avg_bridge=b[0])
    f=combine.design(d)
    result={k:combine.apply(f[k],params[k]) for k in ('speech','both')}
    result.update(speech_loc=d['many2200_loc'],label_loc=d['label1e1400_loc'])
    return result

def archive(split):
    if split not in ('dev','lock'):raise ValueError('Expected dev or lock')
    return D/f'runtime5.{split}.pt'

@torch.inference_mode()
def build(split):
    path=archive(split)
    md=models()
    qs,ranges,words,_=dt.qsinfo(split)
    bank=query(md,qs,ranges,words,dt.data(split+'.altbridge'))
    bg=dt.data('bg')
    ys=prep(md,bg)
    calibrate(md,bank,ys)
    # Background activations for registering arbitrary clips, with no need to rerun
    # the large encoder over either the fixed vocabulary or the background audio.
    if not BG.exists():
        base.save([[v.cpu() for v in g] for g in ys],BG)
    assert (D/'alt'/f'{split}.bank_avg.npz').exists()
    base.save({k:v.cpu() if torch.is_tensor(v) else v for k,v in bank.items()},path)
    print('built',split,len(words),path.stat().st_size,BG.stat().st_size)

class Finder:
    def __init__(self,split='lock',wrapper=None):
        path=archive(split)
        with MUTEX:
            self.md=models()
            self.main={k:v.cuda() if torch.is_tensor(v) else v for k,v in readfile(path).items()}
            self.main['alt']=po.load(D/'alt'/f'{split}.bank_avg.npz')
            self.params=json.loads((D/'calibration.json').read_text())
            self.w=base.backbone() if wrapper is None else wrapper
            self.extra=None
            self.label_ok=False
    @property
    def words(self):
        return self.main['words']+(self.extra['words'] if self.extra else [])

    @torch.inference_mode()
    def register(self,wave16k_float32=None,meaning=''):
        """A single extra query. Passing None clears it. Serialize register/search across users."""
        with MUTEX:
            if wave16k_float32 is None:
                self.extra=None
                self.label_ok=False
                return
            wave=np.asarray(wave16k_float32,dtype=np.float32)
            if wave.ndim!=1 or not 3200<=len(wave)<=160000 or not np.isfinite(wave).all() or wave.std()<1e-5:
                raise ValueError('请提供 0.2 至 10 秒的非静音单声道词录音')
            word=str(meaning or '').strip() or '自录'
            env=po.load_env()
            orig=[]
            def encode(waves):
                xs=base.encode(self.w,waves)
                if len(waves)==1:orig.extend(xs)
                return xs
            with po.threadpool_limits(limits=2,user_api='blas'):
                direct,aug=po.registration([wave],encode,env)
                alt=[po.fit(*direct,env,'direct'),po.fit(*po.bridged(aug,False),env,'avg')]
            bank=query(self.md,orig,[dt.bounds(wave,len(orig[0]))],[word],aug)
            bg=[[x.cuda() for x in g] for g in readfile(BG)]
            calibrate(self.md,bank,bg)
            bank['alt']=alt
            self.extra=bank
            self.label_ok=bool(str(meaning or '').strip()) and len(word)<=5 and all(c in self.md[1][1:] for c in word)

    def _batch(self,xs):
        ys=prep(self.md,xs,pad=True)
        out=score(self.md,self.main,xs,ys,self.params,pad=True)
        if self.extra:
            extra=score(self.md,self.extra,xs,ys,self.params,pad=True)
            if not self.label_ok:
                extra['both']=extra['speech']
                extra['label_loc']=np.full_like(extra['label_loc'],-1)
            out={k:np.concatenate([v,extra[k]],axis=1) for k,v in out.items()}
        return out

    @torch.inference_mode()
    def search(self,waves):
        """List of finite mono float waveforms, 16 kHz. Split long recordings before calling."""
        with MUTEX:
            waves=[np.asarray(w,dtype=np.float32) for w in waves]
            if any(x.ndim!=1 or not 0<len(x)<=480000 or not np.isfinite(x).all() for x in waves):
                raise ValueError('只接受 30 秒内的单声道波形')
            waves=[x if len(x)>=1600 else np.pad(x,(0,1600-len(x))) for x in waves]
            result={'words':self.words}
            groups=[self._batch(base.encode(self.w,waves[j:j+32])) for j in range(0,len(waves),32)]
            for k in ('speech','both','speech_loc','label_loc'):
                isloc=k.endswith('_loc')
                shape=(0,len(self.words))+((2,) if isloc else ())
                result[k]=np.vstack([g[k] for g in groups]) if groups else np.empty(shape,dtype=np.int64 if isloc else np.float32)
            return result

def compare(out,ref,title):
    for k in ('speech','both'):
        a=out[k]; b=ref[k]
        assert a.shape==b.shape and np.isfinite(a).all()
        delta=np.abs(a-b)
        print(title,k,a.shape,'abs(mean,p99,max)',np.round([delta.mean(),np.quantile(delta,.99),delta.max()],7),
              'corr',round(float(np.corrcoef(a.ravel(),b.ravel())[0,1]),7),
              'top1_same',float(np.mean(a.argmax(1)==b.argmax(1))))
    for k in ('speech_loc','label_loc'):
        print(title,k,'match',round(float((out[k]==ref[k]).all(-1).mean()),6))

@torch.inference_mode()
def check(split):
    f=Finder(split)
    xs=dt.data(split+'.inputs')
    bg=dt.data('bg')
    refs={k:np.load(D/f'{split}.{v}.npy') for k,v in dict(speech='speech',both='both',
                                                      speech_loc='speech.loc',label_loc='label1e1400.loc').items()}
    ys=prep(f.md,bg+xs)
    out=score(f.md,f.main,xs,ys,f.params,prefix=len(bg))
    compare(out,refs,'replay')
    del out,ys
    outs=[f._batch(xs[j:j+32]) for j in range(0,len(xs),32)]
    service={k:np.vstack([g[k] for g in outs]) for k in refs}
    compare(service,refs,'service')
    if 'prompts' in sys.argv:
        # Post-freeze audit only. Never used by Finder or for fitting.
        truth,_=combine.truth(split)
        for key,th in [('speech',0.1362571716308594),('both',1.4945154190063479)]:
            old=refs[key].astype('float64')>=th
            new=service[key].astype('float64')>=th
            for kind,hit in [('offline',old),('service',new)]:
                tp=int((truth&hit).sum()); total=int(hit.sum())
                neg=~truth.any(1)
                print('PROMPTS',split,key,kind,'n',total,'tp',tp,'fp',total-tp,
                      'precision',tp/max(1,total),'recall',tp/truth.sum(),
                      'negative_rows',int(hit[neg].any(1).sum()),int(neg.sum()))
            print('CHANGED',split,key,'lost',int((old&~new).sum()),'added',int((new&~old).sum()))
    if split=='dev':
        waves=[base.read(v['audio']) for v in base.loadrows(base.P/'dev.inputs.jsonl')[:8]]
        result=f.search(waves)
        compare(result,{k:v[:len(waves)] for k,v in refs.items()},'live')
        start=time.monotonic()
        f.register(base.read(base.loadrows(base.P/'dev.queries.jsonl')[0]['audio']),f.words[0])
        print('enroll_sec',round(time.monotonic()-start,2))
        start=time.monotonic()
        extra=f.search(waves)
        print('search8_sec',round(time.monotonic()-start,2))
        assert extra['words']==result['words']+[f.words[0]]
        for k in refs:
            assert np.isfinite(extra[k]).all()
            np.testing.assert_allclose(extra[k][:,:-1],result[k],atol=1e-4)
        one=f.search(waves[:1])
        compare(one,{k:extra[k][:1] for k in refs},'single_vs_batch')
        f.register()
        assert f.words==result['words']
    print('check OK',split)

if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[1]=='build':build(sys.argv[2])
    if 'check' in sys.argv:check(sys.argv[2])
