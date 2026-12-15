"""Research-only endpoint isolation for the frozen R07 engine.
Using one transcribe call per recording is still the reference for vocabulary scores.
"""
from contextlib import contextmanager
from pathlib import Path
from collections import Counter
import sys,json
from cohort8 import ROOT,OLD,sha,save,read
sys.path.insert(0,str(OLD/'auto'))
import engine
import torch,numpy as np
from transformers.feature_extraction_utils import BatchFeature
from torch.nn import functional as F

class IsolatedProcessor:
    """For engine.Engine._batch only. Isolate STFTs and prompt lengths, then pad."""
    def __init__(self,proc):
        self.proc=proc
    def __getattr__(self,name):
        return getattr(self.proc,name)
    def __call__(self,*args,**kwargs):
        signal=kwargs.get('audio')
        texts=kwargs.get('text')
        if not isinstance(signal,(tuple,list)) or len(signal)<2:
            return self.proc(*args,**kwargs)
        if (args or not isinstance(texts,list) or len(texts)!=len(signal)
                or kwargs.get('padding') is not True or kwargs.get('truncation') is not False
                or kwargs.get('return_tensors')!='pt'):
            raise ValueError('Unsupported packed input')
        seq=[self.proc(**dict(kwargs,text=[p],audio=[x])) for x,p in zip(signal,texts)]
        names={'input_features','feature_attention_mask','input_ids','attention_mask'}
        if not all(set(r)==names for r in seq):
            raise ValueError('Unexpected packed processor schema')
        new={}
        for name in sorted(names):
            n=max(z[name].size(-1) for z in seq)
            right=name in ('input_features','feature_attention_mask')
            val=self.tokenizer.pad_token_id if name=='input_ids' else 0
            pieces=[]
            for z in seq:
                delta=n-z[name].size(-1)
                pieces.append(F.pad(z[name],(0,delta) if right else (delta,0),value=val))
            new[name]=torch.cat(pieces,dim=0)
        return BatchFeature(data=new)
@contextmanager
def independent_endpoints(wrapper):
    """Use only with an exclusive engine. Does not change model weights or history."""
    original=wrapper.processor
    wrapper.processor=IsolatedProcessor(original)
    try:yield
    finally:wrapper.processor=original

def comp(ref,tmp,i):
    def item(o,k):
        audio=o.feature_attention_mask[k].bool()
        slots=o.attention_mask[k].bool()
        return o.input_features[k,:,audio],o.input_ids[k,slots]
    a,t=item(ref,0);b,u=item(tmp,i)
    return dict(mel_count=int(a.size(1)!=b.size(1)),prompt_changed=int(not torch.equal(t,u)),
                mel_fp32=int(not torch.equal(a,b)),mel_bf16=int(not torch.equal(a.bfloat16(),b.bfloat16())))
@torch.inference_mode()
def run():
    from qwen_asr import Qwen3ASRModel
    from qwen_asr.core.transformers_backend.processing_qwen3_asr import Qwen3ASRProcessor
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    prod=Qwen3ASRProcessor.from_pretrained(OLD/'auto/model',local_files_only=True)
    # A 1x1 placeholder supplies the wrapper's device. No decoder is loaded or executed.
    w=Qwen3ASRModel('transformers',torch.nn.Linear(1,1),prod)
    prompt=w._build_text_prompt('','Tiantai')
    def proc(xs):return w.processor(text=[prompt]*len(xs),audio=xs,padding=True,truncation=False,return_tensors='pt')
    def exercise(group,k):
        assert w.processor is prod
        ref=proc([group[k]])
        base=comp(ref,proc(group),k)
        with independent_endpoints(w):
            fix=comp(ref,proc(group),k)
        assert w.processor is prod and not any(fix.values())
        return base,fix
    out={}
    plan=json.loads((ROOT/'detail.private.json').read_text())
    for p,h in plan['files'].items():assert sha(p)==h
    g=read(OLD/'panel/fresh.gold.jsonl')
    assert len(g)==1982 and all(d['part']=='fresh' and d['source'] in {'magic','scene','ttrjs','luyin','douyin'} for d in g)
    inp=read(OLD/'panel/fresh.inputs.jsonl')
    assert [i['id'] for i in inp]==[i['id'] for i in g]
    def collect(group,rows):
        a=Counter();b=Counter()
        for orig,after in rows:
            a.update(orig);b.update(after)
        out[group]=dict(n=len(rows),before=dict(a),after=dict(b))
    real=[]
    for case in plan['cases']:
        j=case['group']*16
        ids=plan['groups'][j:j+16]
        xs=[engine.read_audio(inp[k]['audio']) for k in ids]
        real.append(exercise(xs,case['index']))
    collect('real',real)
    # Explicitly challenge fractional hops in arbitrary uploads.
    rng=np.random.default_rng(74285)
    ys=rng.normal(size=160*240).astype('float32')*.05
    hs=[11,16,20,24,96,100,101,108,199,201,204]
    for extra in [0,1,27,159]:
        cases=[]
        for n in hs:
            x=rng.normal(size=160*n+extra).astype('float32')*.08
            case=exercise([x,ys],0)
            err=case[0]
            def enc(m):return (m%100+7)//8+(m//100)*13
            assert err['mel_count']==int(extra>0)
            assert err['prompt_changed']==int(enc(n)!=enc(n+int(extra>0)))
            cases.append(case)
        collect('synth_extra_'+str(extra),cases)
    assert out['real']['before']['mel_bf16']==10
    print('[PANELS]',out)
    save(ROOT/'endpoint.json',dict(digest=sha(__file__),source=sha(ROOT/'cohort.json'),
             processor=sha(sys.modules[Qwen3ASRProcessor.__module__].__file__),torch=str(torch.__version__),panels=out,synthetic_hops=hs))
if __name__=='__main__':run()
