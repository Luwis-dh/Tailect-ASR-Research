"""Check a strong periodic sequence against a second full-audio pass.
Self-contained for inference, no training package imports. Inherit R02 short-period criteria."""
import time,math
import numpy as np
from engine import SR,render,silence_or_noise
import r3_reviewengine as review
def safe_gap(x):
 # Longest low energy region in the interior. Refuse speech cutting.
 sr=16000;f=160
 e=np.sqrt((x[:len(x)//f*f].reshape(-1,f).astype('float64')**2).mean(1))
 cut=min(.005,max(.0001,np.quantile(e,.95)*.018))
 z=np.r_[0,(e<cut).astype('int8'),0]
 runs=[(j-i,i,j)for i,j in zip(np.where(np.diff(z)>0)[0],np.where(np.diff(z)<0)[0]) if j-i>=22 and i>=80 and len(e)-j>=80]
 if not runs:return None
 size,i,j=max(runs,key=lambda a:(a[0],-abs(a[1]+a[2]-len(e))))
 return int((i+j)*f//2)

class Periods:
    def __init__(self,torch,device):
        # Adjacent repeat blocks with stride k, offsets 0..3k-1 checked against the preceding k.
        k=torch.arange(7,33,device=device)[:,None]
        j=torch.arange(96,device=device)[None,:]
        self.k=k[:,0]
        self.use=j<3*k
        self.lag=torch.where(self.use,j+k,0)
    def detect(self,generated):
        n=generated.shape[-1]
        assert n>=28
        newest=generated[:,-128:].flip(-1)
        # Compare only complete 4-period windows, no prompt/padding tokens.
        upper=min(n//4-6,26)
        w=3*(upper+6)
        lag=self.lag[:upper,:w];use=self.use[:upper,:w]
        same=newest[:,lag]==newest[:,None,:w]
        return (same|~use).all(-1).any(-1)
class Engine(review.Engine):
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
        long_gate=Periods(torch,budgets.device)
        can_recheck=torch.tensor([len(x)>3*SR and safe_gap(x) is not None for x in xs],device=budgets.device,dtype=torch.bool)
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
                    if n>=28:rep |= can_recheck & long_gate.detect(input_ids[:,prefix:])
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
        started=time.monotonic()
        out=super().recognize(xs,diagnostic=diagnostic)
        jobs=[];signals=[]
        for i,(x,r) in enumerate(zip(xs,out,strict=True)):
            if 'silent' in r.get('check_status',()) and r.get('whole_hyp') and review.plain(r['whole_hyp']):
                # With one side silent, keep the existing voiced reading. A novel extension was unreliable.
                r['alternate_review']=r['hyp']
                r['hyp']=review.mark(r['whole_hyp'])
                r['used_parts']=False
            if r['status'] not in ('repeat','cap'):continue
            r['first_stop']=r['status']
            gap=safe_gap(x)
            if gap is None:continue
            if any(silence_or_noise(t)for t in (x[:gap],x[gap:])):continue
            jobs.append((i,gap))
            signals.extend((x[:gap],x[gap:]))
        if jobs and time.monotonic()-started<5.5:
            # No recursive retries. One batch containing both halves, full audio in chronological order.
            checks=self.batch(signals,diagnostic=False)
            for j,(i,gap) in enumerate(jobs):
                v=out[i];parts=checks[2*j:2*j+2]
                v.update(retry_pivot_s=round(gap/SR,4),retry_tokens=sum(u['tokens'] for u in parts),
                         retry_status=[u['status']for u in parts])
                if any(u['status']!='ok' or not review.plain(u['hyp']) for u in parts):continue
                cleaned='\n'.join(u['hyp']for u in parts)
                v.update(whole_hyp=v['hyp'],hyp=review.mark(cleaned),status='ok',empty=False,
                         recovered=True,used_parts=True,critical_review=True)
        return out
def test():
    import torch
    g=Periods(torch,'cpu')
    for stride in (7,9,11,13,17,20,32):
        row=list(range(stride))
        x=torch.tensor([[100,101]+row*4,list(range(2+4*stride))])
        assert g.detect(x).tolist()==[True,False]
        if x.shape[-1]-stride>=28:assert not g.detect(x[:,stride:]).any()
    for size in [28,35,44,97,127,128,200]:
        x=torch.randint(0,100,(3,size))
        x[0,-28:]=torch.arange(7).repeat(4)
        assert g.detect(x).tolist()==[True,False,False]
    talk=np.sin(np.linspace(0,240,48000)).astype('float32')*.2
    signal=np.r_[talk,np.zeros(16000,'float32'),talk]
    k=safe_gap(signal)
    assert np.array_equal(np.r_[signal[:k],signal[k:]],signal)
    class Demo(Engine):
        def __init__(self,second):
            self.cfg=dict(pauses=False)
            self.n=0;self.second=second
        def batch(self,waves,diagnostic=False):
            self.n+=1
            if self.n==1:return [dict(status='repeat',hyp='重复[听不清]',tokens=56)]
            assert self.n==2 and np.array_equal(np.concatenate(waves),signal)
            return [dict(status='ok',hyp='三点',tokens=3),dict(status=self.second,hyp='不对四点左右',tokens=6)]
    ok=Demo('ok').recognize([signal])[0]
    assert ok['recovered'] and ok['status']=='ok' and ok['first_stop']=='repeat' and '四点左右' in ok['hyp']
    fail=Demo('cap').recognize([signal])[0]
    assert fail['status']=='repeat' and not fail.get('recovered')
    print('[STREAM PASS]')
if __name__=='__main__':test()
