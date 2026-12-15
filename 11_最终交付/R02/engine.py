"""Tiantai Mandarin ASR. No network, one request at a time per Engine."""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
import json, math, re, time, unicodedata
from pathlib import Path
import numpy as np
import soundfile as sf
SR=16000
HERE=Path(__file__).resolve().parent

def read_audio(path):
    wave,sr=sf.read(path,dtype='float32',always_2d=True)
    if not len(wave) or not np.isfinite(wave).all():
        raise ValueError("音频为空或数值无效")
    # Avoid phase cancellation when stereo tracks have opposite polarity.
    x=wave.mean(axis=1)
    if wave.shape[1]>1 and x.std() < .12*wave.std():
        x=wave[:,np.argmax(wave.std(axis=0))]
    if sr!=SR:
        import soxr
        x=soxr.resample(x,sr,SR)
    return x

def silence_or_noise(x):
    # Strict stationary broadband detection. Do not drop a region from the timeline.
    if np.max(np.abs(x))<=1.e-5:return True
    if len(x)<SR:return False
    frames=x[:len(x)//400*400].reshape(-1,400)
    energy=np.mean(frames**2,axis=1)
    if energy.min()<1.e-9 or energy.max()>1.9*energy.min():return False
    bins=np.abs(np.fft.rfft(frames,axis=1))[:,1:]
    return bool(np.median(np.exp(np.log(bins+1.e-9).mean(axis=1))/bins.mean(axis=1))>.81)

def bounds(x,limit=25,pauses=True):
    """Disjoint intervals covering every sample exactly once, including silence."""
    hop=320
    if len(x)==0: raise ValueError("空音频")
    y=np.pad(x,(0,(-len(x))%hop)).reshape(-1,hop)
    power=np.sqrt(np.mean(y**2,axis=1))
    n=len(power)
    floor=max(1.e-6,min(.012,np.percentile(power,90)*.065))
    low=power<floor
    edge=np.diff(np.r_[0,low.astype(int),0])
    gaps=[(int((a+b)//2),b-a) for a,b in zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1))]
    i=0
    while i<n:
        stop=min(n,i+int(limit*50))
        soft=next((k for k,d in gaps if i+120<=k<=stop and n-k>=110 and d>=46),None) if pauses else None
        cliff=False
        if soft is not None:
            j=soft
        elif stop==n:
            j=n
        else:
            hi=min(stop,n-75)
            lo=max(i+100,hi-380)
            choices=[(min(d,40)+.045*(k-lo),k) for k,d in gaps if lo<=k<=hi and d>=7]
            if choices:
                j=max(choices)[1]
            else:
                # Cut only when required. Mark a boundary that had no safe gap.
                j=lo+int(np.argmin(np.convolve(power[lo:hi],np.ones(5),'valid')))+2
                cliff=True
        assert i<j and (j-i)*hop<=30*SR
        yield i*hop,min(len(x),j*hop),cliff
        i=j

def fast_audio(w):
    """Packed mel input, with independent attention regions per utterance."""
    import types, flash_attn
    t=w.model.thinker
    t.audio_tower.config._attn_implementation="flash_attention_2"
    for block in t.audio_tower.layers:
        block.self_attn.config._attn_implementation="flash_attention_2"
    def joint(self,input_features,feature_attention_mask=None,audio_feature_lengths=None):
        lens=feature_attention_mask.sum(-1).long()
        flat=input_features.permute(0,2,1)[feature_attention_mask.bool()].T.contiguous()
        return self.audio_tower(flat,feature_lens=lens).last_hidden_state
    t.get_audio_features=types.MethodType(joint,t)

def render(tok,ids,probs,status,cfg):
    # Probability is a warning signal, not a correctness guarantee.
    raw=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    s=raw.rstrip()
    if not s:
        return '[听不清]',[]
    suspect=[]
    critical='不没无别未非否错改约点时年月日号斤元零一二三四五六七八九十百千万两0123456789'
    for i,p in enumerate(probs[:len(ids)]):
        if p>=cfg['critical']:continue
        piece=tok.decode([ids[i]],skip_special_tokens=True)
        if not any(c.isalnum() for c in piece) and '\ufffd' not in piece:continue
        if p<cfg['weak'] or any(c in critical for c in piece):
            prev=tok.decode(ids[:i],skip_special_tokens=True,clean_up_tokenization_spaces=False).rstrip('\ufffd')
            pos=len(prev)
            if not suspect or pos-suspect[-1]>4:suspect.append(pos)
    if len(suspect)>3:
        suspect=[0]
    if status=='repeat':
        # Retain generated evidence; never abbreviate repeated digits into a plausible number.
        suspect=[0]
    for pos in reversed(suspect):
        if pos<len(s):s=s[:pos]+'[不确定]'+s[pos:]
    if status!='ok':s+='[听不清]'
    return s.strip(),suspect

class Engine:
    def __init__(self,path=None,cfg=None,wrapper=None):
        import torch,transformers
        from qwen_asr import Qwen3ASRModel
        transformers.logging.set_verbosity_error()
        self.cfg=cfg or json.loads((HERE/'policy.json').read_text(encoding='utf8'))
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("需要支持 BF16 的 NVIDIA CUDA 环境")
        self.w=wrapper or Qwen3ASRModel.from_pretrained(str(path or HERE/'model'),dtype=torch.bfloat16,device_map='cuda:0',local_files_only=True,attn_implementation='flash_attention_2')
        self.w.model.eval()
        if self.cfg['packed']:fast_audio(self.w)

    def batch(self,xs,diagnostic=False):
        import torch,transformers
        with torch.inference_mode():return self._batch(xs,diagnostic,torch,transformers)

    def _batch(self,xs,diagnostic,torch,transformers):
        if not xs:return []
        if any(x.ndim!=1 or not 0<len(x)<=30*SR or not np.isfinite(x).all() for x in xs):
            raise ValueError('批处理只接受 30 秒内的有限单声道波形')
        w=self.w;cfg=self.cfg;start=time.monotonic()
        waves=[np.pad(x,(0,max(0,1600-len(x)))) for x in xs]
        p=w.processor;token=p.tokenizer
        z=p(text=[w._build_text_prompt('',cfg['lang'])]*len(waves),audio=waves,padding=True,truncation=False,return_tensors='pt').to(w.model.device).to(w.model.dtype)
        prefix=z.input_ids.shape[1]
        caps=[max(32,math.ceil(len(x)/SR*cfg['per_sec'])+18) for x in xs]
        budgets=torch.tensor(caps,device=w.model.device)
        max_tokens=max(caps)
        class Guard(transformers.StoppingCriteria):
            def __init__(self):
                self.flags=torch.zeros(len(xs),dtype=torch.bool,device=budgets.device)
                self.when=torch.zeros(len(xs),dtype=torch.long,device=budgets.device)
            def __call__(self,input_ids,scores,**kwargs):
                n=input_ids.shape[-1]-prefix
                if n>=12 and n%4==0:
                    rep=torch.zeros_like(self.flags)
                    for k,r in ((1,12),(2,7),(3,6),(4,5),(5,5),(6,5),(8,4),(10,4),(12,4),(16,4)):
                        if n>=k*r:
                            a=input_ids[:,-k*r:].reshape(len(xs),r,k)
                            rep |= (a==a[:,-1:]).all(dim=2).all(dim=1)
                    self.when=torch.where(rep & ~self.flags,n,self.when)
                    self.flags |= rep
                return self.flags | (budgets<=n)
        guard=Guard()
        top=[]
        head=w.model.thinker.lm_head
        # Prefill only needs the last position. Never keep all vocab logits across steps.
        h1=head.register_forward_pre_hook(lambda m,args:(args[0][:,-1:,:],))
        def observe(m,args,out):
            values=out[:,-1,:].float()
            top.append(torch.exp(values.amax(-1)-values.logsumexp(-1)))
        h2=head.register_forward_hook(observe)
        try:
            out=w.model.generate(**z,max_new_tokens=max_tokens,do_sample=False,pad_token_id=151643,
                max_time=cfg['deadline'],stopping_criteria=transformers.StoppingCriteriaList([guard]))
        finally:
            h1.remove();h2.remove()
        seq=out.sequences[:,prefix:].tolist()
        conf=torch.stack(top,dim=1).tolist()
        when=guard.when.tolist()
        results=[]
        for j,(x,ids,probs) in enumerate(zip(xs,seq,conf)):
            n=next((i for i,v in enumerate(ids) if v in (151645,151643)),len(ids))
            status='ok'
            if when[j] and when[j]<=n:status='repeat'
            elif n>=caps[j]:status='cap'
            elif n==len(ids):status='timeout'
            hyp,marks=render(token,ids[:n],probs,status,cfg)
            sec=len(x)/SR
            if n and n < sec*cfg['sparse'] and not marks and sec>=6:
                hyp='[不确定]'+hyp
            row=dict(hyp=hyp,tokens=n,status=status,seconds=round(sec,4),empty=(hyp=='[听不清]'))
            if diagnostic:
                row.update(raw=token.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False),
                           token_ids=ids[:n],prob=probs[:n])
            results.append(row)
        return results

    def recognize(self,xs,diagnostic=False):
        """Keep context, then check for a substantial shortfall across long pauses."""
        def simple(waves):
            decoded=[dict(hyp='[听不清]',tokens=0,status='silent',empty=True) for _ in waves]
            real=[(i,x) for i,x in enumerate(waves) if not silence_or_noise(x)]
            for start in range(0,len(real),32):
                indices,signals=zip(*real[start:start+32])
                for i,r in zip(indices,self.batch(signals,diagnostic=diagnostic),strict=True):
                    decoded[i]=r
            return decoded
        def count(s):
            return sum(c.isalnum() for c in s.replace('[不确定]','').replace('[听不清]',''))
        whole=simple(xs)
        checks=[];chunks=[]
        for i,x in enumerate(xs):
            if not self.cfg['pauses'] or whole[i]['status']!='ok':continue
            cuts=list(bounds(x,pauses=True))
            if len(cuts)<2:continue
            checks.append((i,len(chunks),len(cuts)))
            chunks.extend(x[a:b] for a,b,_ in cuts)
        if checks:
            partial=simple(chunks)
            for i,start,n in checks:
                pieces=partial[start:start+n]
                r=whole[i]
                r['pause_check']=n
                r['check_tokens']=sum(q['tokens'] for q in pieces)
                if any(q['status']!='ok' or q.get('empty') for q in pieces):
                    r['check_incomplete']=True
                    if not r['hyp'].startswith('[不确定]'):r['hyp']='[不确定]'+r['hyp']
                    continue
                s='\n'.join(q['hyp'] for q in pieces)
                short=count(r['hyp']);long=count(s)
                if long-short>=4 and short<.8*long:
                    # Use one complete alternative. Never concatenate competing hypotheses.
                    if diagnostic:r['whole_hyp']=r['hyp']
                    r['hyp']=('[不确定]' if not s.startswith('[不确定]') else '')+s
                    r['used_parts']=True
                    r['empty']=False
        return whole

    def transcribe(self,x,callback=None):
        """Use one warmed worker. CLI separately enforces a hard wait limit."""
        if isinstance(x,(str,Path)):x=read_audio(x)
        spans=list(bounds(x,pauses=False))
        fragments=[];last=False
        for i,(a,b,cliff) in enumerate(spans):
            start=time.monotonic()
            if callback:callback('begin',i,len(spans),a/SR,b/SR)
            y=x[a:b]
            r=self.recognize([y])[0]
            if last or cliff:
                r.update(hyp=('[不确定]' if last else '')+r['hyp']+('[不确定]' if cliff else ''),boundary_start=last,boundary_end=cliff)
            last=cliff
            r.update(start=round(a/SR,4),end=round(b/SR,4),elapsed=round(time.monotonic()-start,4))
            fragments.append(r)
            if callback:callback('result',r)
        return combine(fragments)

def combine(rows):
    text='\n'.join(r['hyp'] for r in rows)
    return dict(text=text,unclear_segments=sum('[' in r['hyp'] for r in rows),complete=all(r['status'] in ('ok','silent') for r in rows),segments=rows)
