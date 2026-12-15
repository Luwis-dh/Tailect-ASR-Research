"""Independent CPU-only local intervention. Re-encode every isolated support and every
complete utterance. No generated audio files, training, hidden ASR decoding or new panels.
Writes a resumable private score array, no transcript or hidden vector. Requires scope.py.
"""
from scope import *
import time, numpy as np, torch
from torch.nn import functional as F
from listener8 import Speech,quantize
from word8 import flat,stripped,ctc_positions
from gridapi8 import GridScorer
from safetensors import safe_open
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRAudioEncoder,Qwen3ASRAudioEncoderConfig
from transformers import WhisperFeatureExtractor
assert not torch.cuda.is_available()
torch.set_num_threads(2);torch.set_num_interop_threads(1)
FOLDER=HERE/'private1'
OWNER='cpu8-1'
def once(p,**kwargs):
    assert p.parent==FOLDER and not p.is_symlink() and not p.exists()
    tmp=p.with_suffix('.writing')
    with open(tmp,'wb') as f:
        np.savez_compressed(f,**kwargs)
        f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def setup():
    assert sha(CACHE)=='6108b155dd8a0f55f4b6dff5d9fda7a6f1545d6880a7d3e03b916dd8594266a0'
    assert sha(G/'gridB.pt')=='7524cf61df00c7accee6ef88a4ee50d9397a05fe191280a5bf2ea7c9c75a65dc'
    assert sha(H/'hearB.pt')=='9c73aee85c6b44f42085162a7f02aa62cdf788f470ff1955ba060b6146b381dc'
    assert not FOLDER.is_symlink()
    FOLDER.mkdir(exist_ok=True,mode=0o700)
    assert FOLDER.stat().st_mode&0o077==0
    files=[HERE/'scope.py',Path(__file__),G/'gridB.pt',G/'gridapi8.py',G/'gridnet8.py',H/'hearB.pt',
           A/'qwen_asr/core/transformers_backend/modeling_qwen3_asr.py',C/'word8.py',C/'listener8.py',
           CACHE,M/'meaning.gold.jsonl',M/'bank.jsonl',BASE/'config.json',BASE/'preprocessor_config.json']
    d=dict(owner=OWNER,torch=torch.__version__,numpy=np.__version__,
           files={p.name:sha(p) for p in files})
    write_once(FOLDER/'identity.json',d)
    return sha(FOLDER/'identity.json')
def guard(layer,args):
    # Reproduce FA2's documented variable-length blocks on the CPU eager attention path.
    v,cu=args
    if len(cu)<=2:return
    mask=torch.full((1,1,len(v),len(v)),torch.finfo(v.dtype).min,dtype=v.dtype)
    for a,b in zip(cu[:-1],cu[1:]):mask[0,0,int(a):int(b),int(a):int(b)]=0.
    return (v,cu,mask)
class Detector:
    def __init__(self):
        cfg=Qwen3ASRAudioEncoderConfig(**read(BASE/'config.json')['thinker_config']['audio_config'])
        cfg._attn_implementation='eager'
        x=Qwen3ASRAudioEncoder(cfg)
        weights={};prefix='thinker.audio_tower.'
        for file in sorted(BASE.glob('model-*.safetensors')):
            with safe_open(str(file),framework='pt',device='cpu') as f:
                for k in f.keys():
                    if k.startswith(prefix):weights[k[len(prefix):]]=f.get_tensor(k)
        x.load_state_dict(weights,strict=True);del weights
        assert x.config._attn_implementation=='eager'
        self.back=x.float().eval().requires_grad_(False)
        self.front=WhisperFeatureExtractor.from_pretrained(str(BASE),local_files_only=True)
        self.outputs=[]
        for layer in x.layers:layer.register_forward_pre_hook(guard)
        for j in (8,12,16,22):
            x.layers[j-1].register_forward_hook(lambda m,a,y:self.outputs.append(y[0]))
        z=torch.load(H/'hearB.pt',map_location='cpu',weights_only=True)
        self.ear=Speech(**z['cfg']);self.ear.load_state_dict(z['net'],strict=True)
        self.ear=self.ear.float().eval().requires_grad_(False)
        self.alpha={c:i for i,c in enumerate(z['chars'])}
        self.head=[z['head'][n].float() for n in ('weight','bias')]
        self.grid=GridScorer(G/'gridB.pt',device='cpu',hear_sha=sha(H/'hearB.pt'))
    def frames(self,x):
        z=self.front([x],sampling_rate=16000,return_attention_mask=True,
                     padding='longest',return_tensors='pt',truncation=False)
        n=z.attention_mask.sum(1).long()
        self.outputs.clear()
        last=self.back(z.input_features[0,:,:int(n[0])],feature_lens=n).last_hidden_state
        v=torch.cat([*self.outputs,last],-1)
        self.outputs.clear()
        assert v.shape==(int((n[0]%100+7)//8+n[0]//100*13),6144)
        px=quantize(v)[None].float()/16.
        out=self.ear(px,torch.ones(px.shape[:2],dtype=torch.bool))[0]
        assert torch.isfinite(out).all()
        return out
    def teach(self,ref):
        examples=[]
        for i,r in enumerate(ref):
            x=sound(r['path'],r)
            y=self.frames(x)
            # Same RMS crop and nearest-index 16-step conversion as R07/nets.py and R08/core/ear8.py.
            power=np.sqrt(np.mean(np.pad(x,(0,-len(x)%320)).reshape(-1,320)**2,1))
            idx=np.flatnonzero(power>max(power.max()*.07,.0005));assert len(idx)
            a=max(0,idx[0]*320-640);b=min(len(x),idx[-1]*320+960)
            l=min(len(y)-1,int(a*13/16000));h=max(l+1,round(b*13/16000))
            v=y[l:h]
            examples.append(v[torch.linspace(0,len(v)-1,16).round().long()])
        self.grid.register(torch.stack(examples))
    def query(self,x):
        out=self.frames(x);v=self.grid(out)
        assert v.shape==(len(out),82) and torch.isfinite(v).all()
        return out,v.numpy()
    def align(self,out,daily):
        assert len(daily['parts'])==1
        z=daily['parts'][0];assert not z['a']
        text=flat(stripped(z['raw']))[0]
        pos=ctc_positions(text,F.linear(out,*self.head),self.alpha)
        if pos is None:return np.empty(0,dtype=np.float32)
        return np.asarray(pos,dtype=np.float32)
def masks(x,span):
    a,b=[int(round(t*16000)) for t in span]
    b=min(b,len(x));n=b-a
    assert 0<=a<b<=len(x) and n>160
    power=np.r_[0.,np.cumsum(x.astype('f8')**2)]
    tgt=power[b]-power[a]
    grid=np.arange(0,len(x)-n+1,160)
    valid=grid[(grid+n+1280<=a)|(grid>=b+1280)]
    if not len(valid):other=None
    else:
        val=power[valid+n]-power[valid]
        other=int(valid[np.argmin(np.abs(val-tgt))])
    def mask(i):
        ramp=min(192,n//5)
        v=np.zeros_like(x);v[i:i+n]=1.
        v[i:i+ramp]=np.linspace(0.,1.,ramp)
        v[i+n-ramp:i+n]=np.linspace(1.,0.,ramp)
        return v
    w=mask(a)
    q=mask(other) if other is not None else None
    assert q is None or not np.any(w*q)
    assert np.allclose(x*w+x*(1.-w),x,atol=1e-6)
    db=0. if other is None else 10*np.log10((power[other+n]-power[other]+1e-12)/(tgt+1e-12))
    return [x,x*(1.-w),x if q is None else x*(1.-q),x*w],(-1. if other is None else other/16000.),db
@torch.inference_mode()
def run():
    start=time.monotonic()
    ref,tests=fixed();sig=setup()
    print('[SCOPE]',len(ref),len(tests),sig)
    d=Detector();print('[CPU READY]',round(time.monotonic()-start,2))
    d.teach(ref)
    print('[SUPPORTS READY]',len(ref),round(time.monotonic()-start,2))
    for i,(c,path,g,entry) in enumerate(tests):
        f=FOLDER/('%03d.npz'%i)
        if f.is_file():
            with np.load(f) as z:assert str(z['identity'])==sig and int(z['index'])==i
            continue
        x=sound(path,g)
        cases,at,db=masks(x,c['span']);out,main=d.query(x)
        pos=d.align(out,entry)
        scores=np.stack([main]+[d.query(t)[1] for t in cases[1:]])
        once(f,index=i,identity=sig,off=at,db=db,ctc=pos,grid=scores)
        if not i or (i+1)%6==0:print('[PROBE]',i+1,round(time.monotonic()-start,2))
    print('[READY]',len(tests),round(time.monotonic()-start,2))
if __name__=='__main__':run()
