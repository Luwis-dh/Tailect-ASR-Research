"""Paired interventions on the already opened, non-call R07 fresh subset.
The target, group and output criterion never enter the ASR prompt.
Private waves, embeddings, token IDs and recognized transcripts are never written here.
"""
from pathlib import Path
import sys,os,json,time,hashlib,traceback
from types import SimpleNamespace
from collections import Counter
from cohort8 import OLD,ROOT,read,digest,sha,save
sys.path.insert(0,str(OLD/'auto'))
import torch,numpy as np
from torch.nn import functional as F
import engine,autoword
sys.path.insert(0,str(OLD/'panel'))
import score7
def diff(x,y):
    x=x.detach().cpu().float()
    y=y.detach().cpu().float()
    assert x.shape==y.shape
    return dict(relative=round(float((x-y).norm()/x.norm().clamp_min(1e-9)),9),
                maximum=round(float((x-y).abs().max()),9),
                same=bool(torch.equal(x,y)))
def diffsteps(x,y):
    z=diff(x,y)
    bad=(x.cpu()!=y.cpu()).reshape(len(x),-1).any(1)
    z['frames']=int(bad.sum())
    z['first']=int(bad.long().argmax()) if z['frames'] else None
    return z
def concat(x,key):
    return torch.stack(getattr(x,key)).detach().cpu()
def topstep(r,j):
    if not r.route:return None
    return r.route[j]
def summarize_decisions(raw,post,r,l,full):
    # Check every scalar decision with the unmodified, already-frozen R07 rules.
    rows=[]
    for j,(s,win,gap,take,chosen,ptr,timeidx,alternate) in enumerate(r):
        prev,progress=l[j]
        target=full['ids'].gather(1,progress[:,None]).squeeze(-1)
        pref=progress>0
        leader=int(raw[j].argmax())
        assert ((target==leader)==win).all()
        eligible=((~win.any())|pref)&(leader<151643)&~alternate&~win
        if prev is not None:eligible&=((target!=prev)|pref)
        signed=s.clamp_max(3.15)-gap
        margin=signed.masked_fill(~eligible,-99.)
        ranking=margin.topk(2).values
        k=int(chosen[0]);delta=float(margin[k]);sep=float(ranking[0]-ranking[1])
        assert bool(take[0])==(delta>.05 and sep>.20)
        assert int(post[j])==(int(target[k]) if take[0] else leader)
        focus=full['focus']
        rows.append(dict(take=bool(take[0]),margin=round(delta,6),sep=round(sep,6),
                target_took=bool(take[0]) and k==focus,
                target_score=round(float(s[focus]),6),target_gap=round(float(gap[focus]),6),
                target_pointer=round(float(ptr[focus]),6),target_eligible=bool(eligible[focus]),
                target_margin=round(float(signed[focus]),6),leading_word=full['words'][k] if delta>-99 else None))
    return rows
class Pad:
    """Add masked ASR prefix tokens to just the decoder. Do not pad the acoustic input."""
    def __init__(self,orig,n):self.orig=orig;self.n=n
    def __getattr__(self,k):return getattr(self.orig,k)
    def __call__(self,*a,**kw):
        z=self.orig(*a,**kw)
        z['input_ids']=F.pad(z['input_ids'],(self.n,0),value=151643)
        z['attention_mask']=F.pad(z['attention_mask'],(self.n,0),value=0)
        return z
class Probe:
    def __init__(self):
        self.e=autoword.Engine()
        self.d=self.e.router
        self.words=self.d.words
        self.t=self.e.w.model.thinker
        self.calls=0
    @torch.inference_mode()
    def run(self,mode,waves,i,case,*,mel=None,tape=None,side=None,pad=0,tile=False):
        e=self.e;d=self.d;t=self.t
        d.words=self.words if mode=='R07' else []
        d.last=[];d.calls=0
        z=SimpleNamespace(raw=[],post=[],state=[],history=[],position=[],late=[],b=len(waves))
        get=t.get_audio_features;listen=d.listen;proc=e.w.processor;hooks=[]
        def hear(x,sizes):
            if tape is not None:
                x=x.clone()
                if tile:x.copy_(torch.cat([tape.speech]*len(waves)))
                else:x[z.l:z.r].copy_(tape.speech)
            z.speech=x[z.l:z.r].clone()
            listen(x,sizes)
            n=sizes[i]
            if side is not None:
                # Preserve this utterance's valid positions only. Padding remains masked.
                d.ct[i].copy_(side.ct);d.audio[i].copy_(side.audio)
                d.loc_key[i,:,:n].copy_(side.loc)
                d.local[i,:n].copy_(side.local)
                d.at[i].copy_(side.at)
            z.ct=d.ct[i].clone();z.audio=d.audio[i].clone()
            z.loc=d.loc_key[i,:,:n].clone();z.local=d.local[i,:n].clone();z.at=d.at[i].clone()
        def audio(input_features,feature_attention_mask=None,audio_feature_lengths=None):
            n=feature_attention_mask.sum(-1).long()
            sizes=((n%100+7)//8+n//100*13).tolist()
            z.n=int(n[i]);z.l=sum(sizes[:i]);z.r=z.l+sizes[i]
            if mel is not None:
                input_features=input_features.clone()
                input_features[i,:,:z.n].copy_(mel.mel)
            z.mel=input_features[i,:,:z.n].clone()
            y=get(input_features,feature_attention_mask=feature_attention_mask,audio_feature_lengths=audio_feature_lengths)
            if tape is not None:
                y=y.clone()
                if tile:y.copy_(torch.cat([tape.y]*len(waves)))
                else:y[z.l:z.r].copy_(tape.y)
            z.y=y[z.l:z.r].clone()
            return y
        def decoder(m,args,kwargs):
            em=kwargs['inputs_embeds']
            if not z.position:
                p=int((kwargs['attention_mask'][i]==0).sum())
                z.pad=p
                z.prefix=em[i,p:,:].clone()
                a=kwargs['position_ids'][:,i,p:].clone()
                z.prepos=a
            z.position.append(kwargs['position_ids'][:,i,-1].clone())
        def layer(m,args,out):
            v=out[0] if isinstance(out,tuple) else out
            z.late.append(v[i,-1,:].clone())
        def before(m,args,out):
            z.raw.append(out[i,-1,:].clone())
            z.state.append(args[0][i,-1,:].clone())
            if d.words:
                z.history.append((None if d.lastword is None else d.lastword[i].clone(),d.progress[i].clone()))
        def after(m,args,out):z.post.append(out[i,-1,:].argmax())
        try:
            if pad:e.w.processor=Pad(proc,pad)
            d.listen=hear;t.get_audio_features=audio
            hooks.append(t.model.register_forward_pre_hook(decoder,with_kwargs=True))
            hooks.extend(t.model.layers[k].register_forward_hook(layer) for k in [0,7,15,-1])
            hooks.append(t.lm_head.register_forward_hook(before,prepend=True))
            hooks.append(t.lm_head.register_forward_hook(after))
            out=e.batch(waves,diagnostic=True)[i]
            assert out['status']=='ok' and d.calls==1
            self.calls+=1
        finally:
            t.get_audio_features=get;d.listen=listen;e.w.processor=proc
            for h in hooks:h.remove()
        z.text=score7.norm(out['hyp'])
        k=len(out['token_ids'])+1
        z.raw=concat(z,'raw')[:k].float()
        z.post=concat(z,'post')[:k]
        z.state=concat(z,'state')[:k].float()
        z.late=concat(z,'late').view(-1,4,z.state.shape[-1])[:k].float()
        z.position=concat(z,'position')[:k]
        assert z.post[:-1].tolist()==out['token_ids'] and int(z.post[-1]) in [151643,151645]
        if d.words:
            u=[torch.stack(a,dim=0)[:k,i].cpu() for a in zip(*d.last)]
            history=[(a.cpu() if a is not None else None,c.cpu()) for a,c in z.history[:k]]
            z.route=summarize_decisions(z.raw,z.post,zip(*u),history,
                    dict(ids=d.ids[0].cpu(),words=d.words,focus=d.words.index(case['word'])))
        else:
            z.route=[]
            assert torch.equal(z.raw.argmax(1),z.post)
        del z.history
        return z
    def compare(self,p,q):
        j=next((k for k,(a,b) in enumerate(zip(p.post.tolist(),q.post.tolist())) if a!=b),None)
        if j is None:assert len(p.post)==len(q.post)
        n=j+1 if j is not None else len(p.post)
        out=dict(same_text=p.text==q.text,same_tokens=j is None,padding=[p.pad,q.pad],
            position=bool(torch.equal(p.prepos,q.prepos) and torch.equal(p.position[:n],q.position[:n])),
            mel=diffsteps(p.mel.T,q.mel.T),voice=diffsteps(p.y,q.y),decoder_input=diff(p.prefix,q.prefix),
            same_first_hidden=bool(torch.equal(p.state[:n],q.state[:n])),
            same_all_logits=bool(torch.equal(p.raw[:n],q.raw[:n])),
            prefill_layers=[diff(a,b) for a,b in zip(p.late[0],q.late[0])])
        if p.route:
            out['side']={k:diff(getattr(p,k),getattr(q,k)) for k in ('speech','local','audio','ct','loc')}
            out['side']['last3']=diff(p.local[-3:],q.local[-3:])
            out['side']['earlier']=diff(p.local[:-7],q.local[:-7])
        if j is None:return out
        # Compare two alternatives at the first unequal token, still with identical generated prefix.
        chosen=[int(p.post[j]),int(q.post[j])]
        mat=self.t.lm_head.weight[chosen].detach().cpu().double()
        assert self.t.lm_head.bias is None
        rv=[]
        for a in (p,q):
            raw=a.raw[j]
            ordered=raw.topk(2).values
            value=mat@a.state[j].double()
            rv.append(dict(top_gap=round(float(ordered[0]-ordered[1]),6),raw_prefers=(chosen.index(int(raw.argmax())) if int(raw.argmax()) in chosen else 2),
                route=topstep(a,j),pair_bf16=round(float(raw[chosen[0]]-raw[chosen[1]]),7),
                pair_linear64=round(float(value[0]-value[1]),7)))
        r,s=rv
        out['first']=dict(step=j,before_same=int(p.raw[j].argmax())==int(q.raw[j].argmax()),traces=rv,
            hidden=diff(p.state[j],q.state[j]),layers=[diff(a,b) for a,b in zip(p.late[j],q.late[j])])
        return out
def result(case,p,one,batch,eligible):
    return dict(matches_single=p.text==one.text,matches_batch=p.text==batch.text,
        term=case['word'] in score7.assign(p.text,eligible,True),
        take_steps=[j for j,a in enumerate(p.route) if a['take']],
        target_steps=[j for j,a in enumerate(p.route) if a['target_took']])
@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.45)
    assert Path.cwd().resolve()==OLD.parent
    tic=time.perf_counter();pr=Probe()
    plan=json.loads((ROOT/'detail.private.json').read_text())
    for path,hash_ in plan['files'].items():assert sha(path)==hash_
    g=read(OLD/'panel/fresh.gold.jsonl')
    assert len(g)==1982 and all(q['source'] in {'magic','scene','douyin','luyin','ttrjs'} for q in g)
    obs=read(OLD/'panel/fresh.inputs.jsonl')
    order=plan['groups'];jobs=plan['cases']
    assert len(jobs)==16
    print('[START]',len(jobs),'GPU',torch.cuda.get_device_name(),'mode',pr.t.lm_head.weight.dtype)
    print('[ENV]',torch.__version__,torch.version.cuda,'elapsed',round(time.perf_counter()-tic,2))
    output=ROOT/'stream';output.mkdir(exist_ok=True)
    for case in jobs:
        code=case['code'];k=16*case['group'];i=case['index'];target=case['idx']
        dst=output/(code+'.json')
        if dst.exists():
            assert json.load(open(dst))['sha']==sha(__file__)
            print('[KEPT]',code);continue
        assert order[k+i]==target
        waves=[engine.read_audio(obs[j]['audio']) for j in order[k:k+16]]
        assert len(waves)==16 and all(0<len(x)<=480000 and not engine.silence_or_noise(x) for x in waves)
        y=waves[i];assert len(y)==case['frames'] and len(y)<=400000
        single=[y]
        eligible=set(g[target]['positive'])
        assert case['word'] in eligible
        primary=('V51' if (int(code[1:]) in [1,2,3,4,6]) else 'R07')
        assert code.startswith('C') or primary==('V51' if case['result']=='both' else 'R07')
        task=dict(code=code,word=case['word'],result=case['result'],primary=primary,sha=sha(__file__))
        for mode in ['R07','V51']:
            one=pr.run(mode,single,0,case);batch=pr.run(mode,waves,i,case)
            checks=[digest(r.text)==case['hash'][t+'_'+mode] for r,t in ((one,'one'),(batch,'batch'))]
            assert all(checks),(code,mode,checks)
            row=dict(matched_previous=checks,diff=pr.compare(one,batch))
            def measure(obj):return result(case,obj,one,batch,eligible)
            row['single']=measure(one);row['batch']=measure(batch)
            if mode==primary:
                variants={}
                def test(name,cond,idx,**kw):
                    r=pr.run(mode,cond,idx,case,**kw)
                    variants[name]=dict(score=measure(r),diff=pr.compare(one,r))
                test('repeat',single,0)
                test('copies',[y]*16,i)
                test('copies_fixed',[y]*16,i,tape=one,tile=True,side=one)
                if code.startswith('D'):
                    rev=[x if j==i else x[::-1].copy() for j,x in enumerate(waves)]
                    test('same_shapes_new_peers',rev,i)
                    test('batch_fixed_mel',waves,i,mel=one)
                    test('batch_fixed_encoder',waves,i,tape=one)
                    if mode=='R07':test('batch_fixed_both',waves,i,tape=one,side=one)
                    test('single_batch_encoder',single,0,tape=batch)
                    if mode=='R07':test('single_batch_both',single,0,tape=batch,side=batch)
                    if batch.pad:test('prefix_only',single,0,pad=batch.pad)
                row.update(variants=variants)
            task[mode]=row
            print('[PROGRESS]',code,mode,checks,row['diff'].get('first',{}).get('step'),
                  round(time.perf_counter()-tic,2),'sec',torch.cuda.max_memory_allocated()//1048576,'MiB')
        save(dst,task)
    report=dict(cases=[json.load(open(output/(case['code']+'.json'))) for case in jobs],
                digest=sha(__file__),cohort=sha(ROOT/'cohort.json'),env=dict(torch=str(torch.__version__),cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(),dtype=str(pr.t.lm_head.weight.dtype)))
    save(ROOT/'mechanism.json',report)
    print('[DONE]',pr.calls,'calls',round(time.perf_counter()-tic,2),'s',torch.cuda.max_memory_allocated()//1048576,'MiB')
if __name__=='__main__':
    try:main()
    except BaseException as er:
        print('[ERROR]',type(er).__name__,[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(er.__traceback__)][-9:])
        if isinstance(er,AssertionError) and len(er.args) and isinstance(er.args[0],tuple) and str(er.args[0][0]).startswith(('C','D')):print('[CHECK]',er.args)
        raise SystemExit(1)
