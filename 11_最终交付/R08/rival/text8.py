"""Prespecified no-audio contrast with two ASR decoders. Diagnostic, not a recognizer.

Positions and distractor pairs are supplied on purpose, so this can only test conditional ranking.
On-disk scores omit input texts. We retain hashes of all rows and scoring source.
"""
from pathlib import Path
import os,sys,hashlib,re,json,time
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
S=HERE.parents[1]/'R07'
A=S/'auto'
sys.path.insert(0,str(A))
PAIRS=[('暑假','水果'),('柚子','油'),('今天','今年'),('去年','昨天'),('苹果','平角'),('帽子','猫头')]
PANELS=['fresh','foil','cold']
EXAMPLES=['pd884d70492e5b84ea600','ucda6fd2ec91bd03f071c','ub310074300b65c012a42',
          'ub8e236263fd1f3506160','u33bc5a41cddb00d2da56','uf0b91852e2fbdb927273']
MODES=['asr','bare']
HEADERS={'asr':'<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\nlanguage Tiantai<asr_text>',
         'bare':'<|endoftext|>'}
def rows(p):return [json.loads(x) for x in p.read_text('utf8').splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(s):return ''.join(c.lower() for c in re.sub(r'\[[^\]]*\]|<[^>]*>','',s) if c.isalnum())
def write(name,z):
    p=HERE/name
    b=(json.dumps(z,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
    return sha(p)
def find(x,p):
    a,b=PAIRS[p]
    if x.count(a)+x.count(b)!=1:return None
    return 0 if a in x else 1
def trials():
    # No gold labels used to generate the challenges.
    v=[]
    for part in PANELS:
        for row in rows(S/f'{part}.V51.jsonl'):
            s=norm(row['text'])
            for p,pair in enumerate(PAIRS):
                original=find(s,p)
                if original is None:continue
                left,right=s.split(pair[original])
                v.append(dict(panel=part,id=row['id'],pair=p,orig=original,left=left[-32:],right=right[:12]+'。'))
    return v
def seal():
    src={str(p.relative_to(S)):sha(p) for part in PANELS for p in (S/f'{part}.V51.jsonl',S/f'panel/{part}.gold.jsonl')}
    g=trials()
    assert all(any(t['id']==k for t in g) for k in EXAMPLES)
    z=dict(src=src,script=sha(Path(__file__)),pairs=PAIRS,n=len(g),
           rows=hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest(),counts=Counter(x['pair'] for x in g),
           primary='V51 ASR text scaffold, prior-subtracted contrast on word and next 12 characters; classification by sign. Zero keeps original.',
           baseline='Unchanged V51 string, unique occurrence of exactly one of the two supplied terms on both reference and hypothesis.',
           secondary='Raw conditional word, raw joint, right-only, bare scaffold, original Qwen3-ASR decoder.')
    print('[SEAL]',write('text8.lock.json',z),z['counts'])
def eval_text(model):
    import torch
    import engine
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.27)
    t=time.perf_counter()
    config={'V51':A/'model','Qwen':HERE.parents[2]/'Qwen3-ASR-1.7B'}
    assert model in config
    assert (HERE/'text8.lock.json').exists()
    seal()
    print('[START]',model,torch.cuda.mem_get_info())
    e=engine.Engine(config[model])
    m=e.w.model.thinker;token=e.w.processor.tokenizer
    def encode(s):return token.encode(s,add_special_tokens=False)
    assert e.w._build_text_prompt('',e.cfg['lang']).replace('<|audio_start|><|audio_pad|><|audio_end|>','')==HEADERS['asr']
    g=trials()
    pairs=[[encode(a),encode(b)] for a,b in PAIRS]
    print('[VOCAB]',[[len(x),len(y)] for x,y in pairs])
    result={'model':model,'config':sha(config[model]/'config.json'),'terms':pairs,
            'lock':sha(HERE/'text8.lock.json'),'modes':{}}
    for mode in MODES:
        bos=encode(HEADERS[mode]);assert bos
        items=[]
        for row in g+[dict(pair=i,left='',right='') for i in range(len(PAIRS))]:
            left=bos+encode(row['left']);right=encode(row['right'])
            for option in pairs[row['pair']]:
                items.append((left+option+right,len(left),len(option)))
        out=[]
        for j in range(0,len(items),24):
            vals=items[j:j+24]
            idx=[torch.tensor(v[0],dtype=torch.long) for v in vals]
            x=torch.nn.utils.rnn.pad_sequence(idx,batch_first=True,padding_value=151643).cuda()
            mask=(torch.arange(x.size(1),device='cuda')[None,:]<torch.tensor(list(map(len,idx)),device='cuda')[:,None]).long()
            pos,_=m.get_rope_index(mask)
            hidden=m.model(input_ids=None,inputs_embeds=m.get_input_embeddings()(x),attention_mask=mask,position_ids=pos,use_cache=False)[0]
            states=torch.cat([hidden[i,k-1:len(a)-1] for i,(a,k,l) in enumerate(vals)])
            targets=torch.cat([x[i,k:len(a)] for i,(a,k,l) in enumerate(vals)])
            logp=-F.cross_entropy(m.lm_head(states).float(),targets,reduction='none')
            for y,(_,_,l) in zip(logp.split([len(a)-k for a,k,l in vals]),vals):
                out.append([round(float(y[:l].sum()),6),round(float(y[l:].sum()),6),round(float(y[l:l+1].sum()),6),round(float(y[l:l+3].sum()),6)])
        out=np.asarray(out).reshape(-1,2,4)
        prior=out[len(g):,:,0]
        result['modes'][mode]=dict(raw=out[:len(g)].tolist(),prior=prior.tolist())
        print('[PROGRESS]',mode,len(out),round(time.perf_counter()-t,2))
    print('[DONE]',model,write('text8_'+model+'.json',result),round(time.perf_counter()-t,2),torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:
        import torch
        with torch.inference_mode():eval_text(sys.argv[1])
