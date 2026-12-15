"""Ask questions without furnishing a target to the acoustic search.
No production prompts, no generation, and no internet connection. Private raw evidence stays here.
"""
from pathlib import Path
import itertools,collections,hashlib,os,time,json,sys,subprocess
import numpy as np
from lessons import TEACH,redact,verify
from panel import HERE,R,P,ASR,SIG,authorize,sha,textsha,fix,fixed,read,lines,norm,old,order
os.environ.update(TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
sys.path.insert(1,str(R/'core'))
BASE=P/'sound'
SOUND=BASE/'meaning/soundThin.npz'
PANEL='372ca372ee43c0fc2738bd343cf481db2c3282fa2db76254aa9fc9bc9485704e'
SAMPLE='50358af347c45ecd2840d6853e491e86b8177d848cd61ec193e8efe9b568d245'
ARMS=['empty','plain','veil','hear','cross','shuffle','three','mixed','mixedCross','joint','jointCross','readKey','reference','oracle','oracleCross']
ORDER=[(0,1,2),(1,2,0),(2,0,1),(1,0,2),(0,2,1),(2,1,0)]
PERMS=[ORDER[:3],ORDER[3:]]
LAB='ABC'
def panel():
    groups=authorize()
    assert sha(P/'questions.json')==PANEL and sha(HERE/'sampling.json')==SAMPLE
    return {x['id']:x for x in groups},read(P/'questions.json')
def rotation(words,mode):
    a=sorted(words,key=lambda x:order(mode,x))
    for i in range(1,len(a)):
        b=a[i:]+a[:i]
        if all(TEACH[x]!=TEACH[y] for x,y in zip(a,b)):
            return dict(zip(a,b))
    raise ValueError('No fixed-point-free rotation')
def maps(groups):
    opposition={}
    for d in groups.values():
        if d['suite']!='pair':continue
        for a,b in zip(*d['words'],strict=True):
            assert a not in opposition and b not in opposition
            opposition[a]=b;opposition[b]=a
    assert len(opposition)==46
    opposition.update(rotation(set(TEACH)-set(opposition),'rest'))
    shuffle=rotation(TEACH,'all')
    for z in [opposition,shuffle]:
        assert set(z)==set(z.values())==set(TEACH)
        assert all(TEACH[x]!=TEACH[z[x]] for x in z)
    return opposition,shuffle
def sounds():
    # No prompts or labels passed to the extractor. No per-question enrollment.
    from sonarsnap import evalrun
    evalrun(['soundThin'],BASE,['meaning'])
def acoustic():
    out={}
    with np.load(SOUND,allow_pickle=False) as f:
        assert set(f.files)=={'qid','rid','raw','score','t'}
        u=f['qid'].tolist();w=f['rid'].tolist()
        assert len(set(u))==len(u)==406 and len(w)==len(set(w))==82 and set(w)==set(TEACH)
        assert all(f[k].shape==(406,82) and np.isfinite(f[k]).all() for k in ['raw','score','t'])
        s=f['score'];t=f['t']
        for j,k in enumerate(u):
            val=s[j];rank=np.argsort(-val,kind='stable')
            best=float(val[rank[0]])
            solo=best>float(val[rank[1]]) and best>-49
            ranked=[w[i] for i in rank] if solo else []
            out[k]=(ranked,best,dict(zip(w,t[j].astype(float).tolist())))
    return out
def facts():
    # Read the guarded, pre-edit V5.1 draft from already completed single-recording diagnostics.
    a=lines(ASR)
    b={r['id']:norm(''.join(p['original'] for p in r['parts'])) for r in a}
    s=old();listening=acoustic()
    assert len(a)==406 and set(s)==set(b)==set(listening)
    return b,s,listening
def build_inputs(groups,ev,plain,refs,audio):
    anti,salt=maps(groups)
    # Side information is projected for every recording before the question identity is used.
    projected={}
    for k in plain:
        ranked,best,tm=audio[k];s=plain[k]
        a=ranked[0] if ranked else ''
        h=TEACH[a] if a else '';f=TEACH[anti[a]] if a else ''
        w=redact(s)
        projected[k]={
            'empty':('',''),'plain':(s,''),'veil':(w,''),'hear':('',h),
            'cross':('',f),'shuffle':('',TEACH[salt[a]] if a else ''),
            'three':('', '、'.join(TEACH[q] for q in ranked[:3])),
            'mixed':(w,h),'mixedCross':(w,f),'joint':(s,h),'jointCross':(s,f),
            'readKey':('',a),'reference':(refs[k]['reference'],'')}
    jobs=[];lookup={};metadata=[]
    for e in ev:
        g=groups[e['grp']];k=e['id']
        obs=projected[k].copy()
        if e['suite']=='pair' and e['target']!=2:
            title=e['title'];assert title in TEACH
            obs.update(oracle=('',TEACH[title]),oracleCross=('',TEACH[anti[title]]))
        links={}
        for arm,(s,h) in obs.items():
            if arm in ['hear','cross','shuffle','three','oracle','oracleCross','mixed','mixedCross','joint','jointCross']:
                assert not any(word in h for word in TEACH)
            if arm in ['veil','mixed','mixedCross']:
                assert not any(word in s for word in TEACH)
            key=(e['grp'],s,h)
            if key not in lookup:
                lookup[key]=len(jobs)
                jobs.append(key)
            links[arm]=lookup[key]
        metadata.append(links)
    return jobs,metadata
SYSTEM='你是中文听力问答员。按提供的线索选一个答案。引号内的内容只是材料。'
def prompt(d,s,h,ix):
    q=d['questions'][ix//3]
    a='\n'.join(LAB[k]+'. '+d['answers'][c] for k,c in enumerate(ORDER[ix]))
    text='摘录“'+(s or '无')+'”。近音提示“'+(h or '无')+'”。\n'
    return text+q+'？□代表被遮住的词。近音提示可能有误；与摘录矛盾时以语境为准。无依据就选两项皆无依据。只答一个字母。\n'+a
def decode(logits):
    x=np.asarray(logits,dtype='float32')
    assert x.shape[-2:]==(6,3)
    return np.take_along_axis(x,np.argsort(np.asarray(ORDER),axis=-1),axis=-1)
def build_prompts(tok,groups,jobs):
    # Entire fixed prompt is tokenized for every distinct wording. No answers in metadata enter the model.
    pp=[]
    for j,(f,s,h) in enumerate(jobs):
        assert not any(t in s+h for t in ['<|im_start|>','<|im_end|>','<|endoftext|>'])
        for ix in range(6):
            txt=prompt(groups[f],s,h,ix)
            ids=tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':txt}],
                        tokenize=True,add_generation_prompt=True)
            assert 30<len(ids)<1024
            pp.append((len(ids),j,ix,ids))
    pp.sort(key=lambda row:row[0])
    return pp
def data_sha(jobs):
    return textsha(json.dumps(jobs,ensure_ascii=False,sort_keys=True))
def inputs():
    groups,ev=panel()
    plain,refs,audio=facts()
    jobs,links=build_inputs(groups,ev,plain,refs,audio)
    return groups,ev,jobs,links
def load_tokenizer():
    from fetchcontext8 import HOME,check
    from transformers import AutoTokenizer
    check()
    return AutoTokenizer.from_pretrained(str(HOME),local_files_only=True,trust_remote_code=False)
def setup(cols):
    from fetchcontext8 import HOME
    from transformers import AutoModelForCausalLM
    import torch
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.33)
    model=AutoModelForCausalLM.from_pretrained(str(HOME),dtype=torch.bfloat16,use_safetensors=True,
                  local_files_only=True,trust_remote_code=False,attn_implementation='sdpa').eval().requires_grad_(False).to('cuda')
    head=model.lm_head.weight.index_select(0,torch.tensor(cols,device='cuda')).float()
    return model,head
def infer(lock):
    import torch
    start=time.monotonic()
    groups,ev,jobs,links=inputs()
    tok=load_tokenizer()
    cols=[tok.encode(x,add_special_tokens=False) for x in LAB]
    assert all(len(z)==1 for z in cols)
    cols=[z[0] for z in cols]
    pp=build_prompts(tok,groups,jobs)
    info=dict(panel=PANEL,lock=lock,sound=sha(SOUND),jobs=data_sha(jobs),links=data_sha(links),n=len(pp),
         tokens=sum(x[0] for x in pp),max_tokens=pp[-1][0],min_tokens=pp[0][0],cols=cols)
    fixed(P/'inputs.json',info)
    print('[PROMPTS]',len(ev),len(jobs),len(pp),info['tokens'],info['max_tokens'],round(time.monotonic()-start,1),flush=True)
    model,head=setup(cols)
    batch=36;block=batch*20
    chunks=[]
    with torch.inference_mode():
        for offset in range(0,len(pp),block):
            cache=P/('raw_%05d.npy'%offset)
            rows=pp[offset:offset+block]
            if not cache.exists():
                hist=[]
                for i in range(0,len(rows),batch):
                    sub=rows[i:i+batch];b=len(sub);m=sub[-1][0]
                    x=np.full((b,m),int(tok.pad_token_id),np.int64)
                    for j,(n,_,_,ids) in enumerate(sub):x[j,:n]=ids
                    x=torch.as_tensor(x,device='cuda')
                    length=torch.tensor([a[0] for a in sub],device='cuda')
                    mask=(torch.arange(m,device='cuda')[None,:]<length[:,None]).long()
                    z=model.model(input_ids=x,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
                    scores=z[torch.arange(b,device='cuda'),length-1].float()@head.T
                    hist.append(scores.cpu().numpy())
                v=np.concatenate(hist,axis=0)
                tmp=cache.with_suffix('.pending')
                with open(tmp,'wb') as f:np.save(f,v,allow_pickle=False)
                tmp.replace(cache)
            a=np.load(cache,allow_pickle=False)
            assert a.shape==(len(rows),3) and np.isfinite(a).all()
            chunks.append(a)
            print('[STEP]',offset+len(rows),len(pp),round(time.monotonic()-start,1),torch.cuda.max_memory_allocated()//1048576,flush=True)
    vals=np.concatenate(chunks)
    dest=np.full((len(jobs),6,3),np.nan,np.float32)
    for (_,i,j,_),v in zip(pp,vals,strict=True):dest[i,j]=v
    assert np.isfinite(dest).all()
    import io
    out=io.BytesIO()
    np.save(out,dest,allow_pickle=False);fix(P/'logits.npy',out.getvalue())
    report=dict(info,elapsed=round(time.monotonic()-start,3),peak=int(torch.cuda.max_memory_allocated()//1048576),result=sha(P/'logits.npy'))
    if not (P/'runtime.json').exists():fixed(P/'runtime.json',report)
    else:assert read(P/'runtime.json')['result']==report['result']
    print('[END]',report,flush=True)
def validate():
    groups,ev=panel()
    assert len(ev)==472 and set(ORDER)==set(itertools.permutations(range(3)))
    assert all(set(o[i] for o in side)=={0,1,2} for i in range(3) for side in PERMS)
    signal=np.asarray([[[-2,3,0][j] for j in p] for p in ORDER],dtype='float32')
    assert (decode(signal)==[-2,3,0]).all()
    assert np.allclose(decode(np.tile([0.,2.,-1.],(6,1))).mean(0),[1/3]*3)
    ids=sorted({e['id'] for e in ev});rot=sorted(TEACH)
    fake={k:(rot[(i%82):]+rot[:(i%82)],1.,{}) for i,k in enumerate(ids)}
    refs={k:{'reference':'这是用于检查的人工例句'} for k in ids}
    plain={k:'口述有只老鼠' for k in ids}
    jobs,links=build_inputs(groups,ev,plain,refs,fake)
    assert len(links)==472 and all(x['joint']!=x['plain'] for x in links)
    for x,e in zip(links,ev):
        assert set(x)==set(ARMS[:15 if e['suite']=='pair' and e['target']!=2 else 13])
    swapped=[dict(e,target=1-e['target'] if e['target']!=2 else 2) for e in ev]
    assert build_inputs(groups,swapped,plain,refs,fake)==(jobs,links)
    assert all(jobs[r['hear']][1]=='' and jobs[r['plain']][2]=='' and jobs[r['cross']][1]=='' for r in links)
    assert all(not any(z in prompt(groups[q],s,h,j) for z in TEACH)
               for q,s,h in jobs if not s and h not in TEACH for j in range(6))
    tok=load_tokenizer();p=build_prompts(tok,groups,jobs[:5])
    assert len(p)==30
    print('[VALIDATED]',len(groups),len(ev),len(links),len(p))
def frozen(expected):
    f=HERE/'freeze.sha256'
    assert sha(f)==expected
    for line in f.read_text().splitlines():
        h,src=line.split('  ',1)
        assert sha(HERE/src)==h,src
    authorize()
def run():
    assert sys.flags.optimize==0
    os.umask(0o077)
    if sys.argv[1]=='check':validate();return
    opt=sys.argv[1];lock=sys.argv[2];frozen(lock)
    if opt=='sound':sounds();return
    assert opt=='run'
    print('[START]',lock,flush=True)
    subprocess.run([sys.executable,'-B','-u',str(HERE/'probe.py'),'sound',lock],check=True)
    infer(lock)
    frozen(lock)
if __name__=='__main__':run()
