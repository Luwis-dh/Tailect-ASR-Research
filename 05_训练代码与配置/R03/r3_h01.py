"""H01. Hold AB fixed, intervene only on decoder history. No gradient, no label edits."""
if not __debug__:raise RuntimeError('checks required')
import r3_c6probe as v
import r3_cand4 as c
import r3_retention as ret
import torch,numpy as np
import os,sys,random,re,time,json,socket
from pathlib import Path as P
from collections import Counter,defaultdict
a=v.a;m=c.sp.m
OUT=P('runs/R03_H01')
F='f06507ae4a95a91d694a8cb2f6dc824e2b0b2d3a0105512bd726a98c436a7130'
PAD=151643;EOS=151645;SEED=936572
def progress(k,i,n):
    a.atomic(OUT/'progress.json',dict(stage=k,done=i,total=n,ts=time.time()))
    if i%128==0 or i==n:print('[H01]',k,i,n,flush=True)
def choose(rows,md):
    rng=random.Random(SEED);groups=defaultdict(list);seen=set()
    ids=sorted(rows);rng.shuffle(ids)
    for i in ids:
        r=rows[i];s=r[3];sec=md[i-1][2];spk=md[i-1][5]
        if r[1]!='magic' or not spk or 'unknown' in spk.lower() or not 1.3<=sec<=6:continue
        if not re.fullmatch(r'[\u3400-\u9fff，、]{6,19}[。？！]',s) or not 5<=len(m.norm(s))<=18:continue
        if not 1.8<=len(m.norm(s))/sec<=6.1 or m.norm(s) in seen:continue
        groups[spk].append(i);seen.add(m.norm(s))
    pairs=[]
    while groups:
        order=list(groups);rng.shuffle(order)
        for k in order:
            q=groups[k]
            if len(q)<2:del groups[k];continue
            i,j=q.pop(),q.pop()
            if ret.big(m.norm(rows[i][3]))&ret.big(m.norm(rows[j][3])):continue
            pairs.append((i,j,rng.choice([160,420,780])))
            if len(pairs)==1024:return pairs
    return pairs
def token(tok,s):
    ids=tok.encode(s,add_special_tokens=False)
    assert ids and max(ids)<PAD
    return ids
def text(tok,ids):return tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
def candidates(tok,pairs,rows,results):
    bank=defaultdict(list);ok=[];counts=Counter();same=[]
    for i,j,g in pairs:
        s=rows[i][3];k=token(tok,s)
        bank[len(k),s[-1]].append((k,s))
    for (i,j,g),y in zip(pairs,results,strict=True):
        target=rows[i][3];G=token(tok,target);H=y['token_ids'];h=y['raw'];s=rows[j][3];B=token(tok,s)
        if y['status']!='ok' or not H or max(H)>=PAD:counts['failed_or_empty']+=1;continue
        if h[-1:]!=target[-1:]:counts['punct_diff']+=1;continue
        if len(H)!=len(G):counts['length_diff']+=1;continue
        if H!=G and m.norm(h)==m.norm(target):counts['format_only']+=1;continue
        if H!=G and m.score(dict(ref=target,hyp=h,status='ok'))['errors']>len(m.norm(target))*.55:
            counts['large_mismatch']+=1;continue
        b=ret.big(m.norm(s))
        if b&ret.big(m.norm(h)):counts['overlap']+=1;continue
        D=next((ids for ids,q in bank[len(G),target[-1]] if ids!=G and ids!=H and not b&ret.big(m.norm(q))),None)
        if not D:counts['no_control']+=1;continue
        if any(token(tok,text(tok,x)+s)!=x+B for x in [G,H,D]):counts['token_boundary']+=1;continue
        t=(i,j,g,G,H,D,B)
        if H==G:same.append(t);counts['identical']+=1
        else:ok.append(t);counts['different']+=1
    assert sum(counts.values())==len(pairs)
    return ok[:96]+same[:16],dict(counts)
def pref(w,waves,heads):
    z=w.processor(text=[w._build_text_prompt('','Tiantai')]*len(waves),audio=waves,padding=True,
                  truncation=False,return_tensors='pt').to(w.model.device).to(w.model.dtype)
    seq=[]
    for ii,h in enumerate(heads):
        p=z.input_ids[ii,z.attention_mask[ii].bool()].tolist()
        assert p[-1]==151704 and h and max(h)<PAD
        seq.append(p+h)
    n=max(map(len,seq))
    z['input_ids']=torch.tensor([[PAD]*(n-len(x))+x for x in seq],device=w.model.device)
    z['attention_mask']=(z['input_ids']!=PAD).long()
    return z
def forced(w,waves,heads):
    z=pref(w,waves,heads);k=z.input_ids.shape[1]
    hook=w.model.thinker.lm_head.register_forward_pre_hook(lambda layer,args:(args[0][:,-1:,:],))
    try:
        t=w.model.generate(**z,max_new_tokens=55,do_sample=False,pad_token_id=PAD,max_time=15).sequences[:,k:].tolist()
    finally:hook.remove()
    out=[]
    for x in t:
        n=next((j for j,y in enumerate(x)if y in [PAD,EOS]),len(x))
        out.append((x[:n],n==len(x)))
    return out
def teacher(w,waves,heads,body):
    z=pref(w,waves,[h+b for h,b in zip(heads,body,strict=True)])
    cols=[[i,k]for i,x in enumerate(body)for k in range(-len(x)-1,-1)]
    ii,jj=torch.tensor(cols,device=w.model.device).T
    model=w.model.thinker
    hook=model.lm_head.register_forward_pre_hook(lambda layer,args:(args[0][ii,jj],))
    try:logit=model(**z,use_cache=False).logits.float()
    finally:hook.remove()
    target=torch.tensor(sum(body,[]),device=ii.device)
    assert torch.equal(z.input_ids[ii,jj+1],target) and logit.shape[0]==len(target)
    s=logit.logsumexp(1);gold=logit.gather(1,target[:,None]).squeeze(1)
    prob=(logit[:,[PAD,EOS]].logsumexp(1)-s).exp()
    stop=torch.isin(logit.argmax(-1),torch.tensor([PAD,EOS],device=ii.device))
    logit[:,[PAD,EOS]]=-torch.inf
    arr=torch.stack([s-gold,logit.logsumexp(1)-gold,prob,stop.float()],1).cpu().numpy()
    assert np.isfinite(arr).all()
    ans=[];i=0
    for x in body:
        z=arr[i:i+len(x)];i+=len(x)
        ans.append(dict(first_nll=float(z[0,0]),first_without_end=float(z[0,1]),
            p_eos=float(z[0,2]),end_top=int(z[0,3]),first3=float(z[:3,0].mean()),
            later=float(z[3:,0].mean()) if len(x)>3 else None,body=float(z[:,0].mean())))
    return ans
def check(ref,raw,failed=False):
    r=m.norm(ref);h=m.norm(raw)
    z=m.score(dict(ref=ref,hyp=raw,status='timeout' if failed else 'ok'))
    hit=ret.search(r,h,ret.big(r))[0]!=None and not failed
    return dict(hit=int(hit),words=int(bool(h)),**{k:z[k]for k in ['failed','neg_miss','neg_extra','number_miss','number_extra','fact_miss','fact_extra','errors','delete','insert']})
def ci(out,cluster):
    if not out:return None
    d=defaultdict(list)
    for i,t in enumerate(out):d[t['speaker'] if cluster else i].append(t['G']['hit']-t['H']['hit'])
    rng=np.random.default_rng(SEED)
    x=np.array([[sum(z),len(z)]for z in d.values()])
    y=x[rng.integers(len(d),size=(5000,len(d)))].sum(1)
    return np.quantile(y[:,0]/y[:,1],[.025,.975]).tolist()
def summary(out):
    z=dict(n=len(out),speakers=len({t['speaker']for t in out}),ci=ci(out,False),ci_speaker=ci(out,True))
    if not out:return z
    z.update(reached=sum(t['reached'] for t in out),solo_hit=sum(t['solo']for t in out),
             natural_failure=sum(t['raw_fail']for t in out),replay_unmatched=sum(t['mismatch']for t in out),
             restored=sum(t['G']['hit']>t['H']['hit'] for t in out),broke=sum(t['G']['hit']<t['H']['hit'] for t in out))
    for tag in ['G','H','D','blankG','blankH']:
        z[tag]={k:sum(t[tag][k]for t in out)for k in out[0][tag]}
        vals=[t['nll'][tag]for t in out]
        z[tag]['average']={k:float(np.mean([y[k]for y in vals if y[k]!=None])) if any(y[k]!=None for y in vals) else None for k in vals[0]}
    return z
def report(out):
    same=[t for t in out if t['same']]
    diff=[t for t in out if not t['same']]
    z=summary([t for t in diff if t['solo'] and t['reached']])
    n=z['n']
    same_ok=len(same)==16 and all(t['G']==t['H'] and t['blankG']==t['blankH']for t in same)
    replay_ok=not any(t['mismatch']for t in out)
    checks=dict(identity=same_ok,replay=replay_ok,support=n>=32,
        rescue=bool(n and z['restored']-z['broke']>=max(4,.08*n) and z['ci'][0]>0),
        harm=bool(n and z['blankG']['words']<=z['blankH']['words'] and
                all(z['G'][k]<=z['H'][k] for k in ['number_extra','neg_extra','failed'])))
    return dict(primary=z,different=summary(diff),control=summary(same),checks=checks,pass_gate=all(checks.values()))
def measure(model,group,rows,md):
    w=model.w;tok=w.processor.tokenizer
    aa=[a.read_audio(rows[i]) for i,*_ in group]
    bb=[a.read_audio(rows[j]) for i,j,*_ in group]
    ab=[];silent=[]
    for x,y,(_,_,gap,*_) in zip(aa,bb,group,strict=True):
        xx=np.pad(x,(0,gap*16));ab.append(np.concatenate((xx,y)));silent.append(np.pad(xx,(0,len(y))))
        assert len(ab[-1])==len(silent[-1])<=480000
    solo=model.batch(bb,diagnostic=True)
    whole=model.batch(ab,diagnostic=True)
    tags=['G','H','D','blankG','blankH']
    waves=[];hist=[];truth=[]
    for i,(_,_,_,G,H,D,B) in enumerate(group):
        waves.extend([ab[i]]*3+[silent[i]]*2);hist.extend([G,H,D,G,H]);truth.extend([B]*5)
    seq=forced(w,waves,hist)
    tf=teacher(w,waves,hist,truth)
    out=[]
    for k,(i,j,g,G,H,D,B) in enumerate(group):
        raw=whole[k]['token_ids'];ref=rows[j][3];suffix=raw[len(H):]
        y=dict(same=G==H,reached=raw[:len(H)]==H,raw_fail=whole[k]['status']!='ok',
               solo=check(ref,solo[k]['raw'],solo[k]['status']!='ok')['hit'],speaker=v.stamp(md[i-1][5]),nll={})
        for n,key in enumerate(tags):
            ix=5*k+n
            ids,fail=seq[ix]
            y[key]=check(ref if n<3 else '',text(tok,ids),fail)
            y[key]['immediate_stop']=int(not ids and not fail)
            y['nll'][key]=tf[ix]
        y['mismatch']=y['reached'] and (suffix[:1]!=seq[5*k+1][0][:1] or check(ref,text(tok,suffix),y['raw_fail'])['hit']!=y['H']['hit'])
        out.append(y)
    return out
@torch.inference_mode()
def main():
    os.umask(0o077)
    assert socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c' and P.cwd()==v.ROOT
    start=time.monotonic()
    assert c.checkpoint('R03_F1','4000')[1]['sha256']==F
    rows,md=v.training_only();pairs=choose(rows,md)
    assert len(pairs)>0 and len({x for i,j,g in pairs for x in [i,j]})==len(pairs)*2
    proof=dict(n=len(pairs),pairs=v.stamp(pairs),train=v.e.TRAIN_SHA,allowed=v.ALLOW_SHA,metadata=v.META_SHA,
               adapter=F,scripts={k:a.sha(k)for k in ['r3_h01.py','r3_retention.py','r3_cand4.py','R02_metrics.py','r3_c6probe.py']})
    print('[H01 DESIGN]',v.stamp(proof),len(pairs),flush=True)
    if sys.argv[1:]==['--plan']:
        assert check('天台早上好','天台早上好')['hit'] and not check('天台早上好','')['hit']
        assert check('','假设')['words'] and not report([])['pass_gate']
        return
    assert not sys.argv[1:]
    OUT.mkdir(mode=0o700,exist_ok=True)
    assert not (OUT/'summary.json').exists()
    f=OUT/'binding.json'
    if f.exists():assert a.read_obj(f)==proof
    else:a.atomic(f,proof)
    progress('预载',0,len(pairs))
    model=c.factory('R03_F1','4000')
    outputs=[]
    for j in range(0,len(pairs),24):
        path=OUT/('private_prefix_%04d.json'%j)
        if path.exists():ys=a.read_obj(path)
        else:
            group=pairs[j:j+24]
            raw=model.batch([a.read_audio(rows[i])for i,l,g in group],diagnostic=True)
            ys=[{k:y[k]for k in ['raw','token_ids','status']} for y in raw]
            assert len(ys)==len(group);a.atomic(path,ys)
        outputs.extend(ys)
        progress('单独前句',len(outputs),len(pairs))
    ts,counts=candidates(model.w.processor.tokenizer,pairs,rows,outputs)
    selection=dict(filter=counts,n=len(ts),selected_sha=v.stamp(ts))
    f=OUT/'selection.json'
    if f.exists():assert a.read_obj(f)==selection
    else:a.atomic(f,selection)
    print('[H01 FILTER]',counts,flush=True)
    out=[]
    for start_i in range(0,len(ts),4):
        p=OUT/('measure_%04d.json'%start_i)
        if p.exists():z=a.read_obj(p)
        else:
            z=measure(model,ts[start_i:start_i+4],rows,md)
            a.atomic(p,z)
        out.extend(z)
        progress('相同波形替换前文',len(out),len(ts))
    assert len(out)==len(ts)
    summary=report(out)
    summary.update(binding=proof,selection=selection,measures=v.stamp(out),peak_mib=torch.cuda.max_memory_allocated()/1048576,
                   elapsed_session=time.monotonic()-start)
    a.atomic(OUT/'summary.json',summary)
    print('[H01 CHECKS]',summary['checks'],flush=True)
if __name__=='__main__':main()
