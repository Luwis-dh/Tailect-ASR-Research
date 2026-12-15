"""CPU replay of the old lexical side branch with fixed real hidden states.
No token generation. Model and audio stay on this machine. The CPU eager tower
is evaluated one utterance at a time with explicit attention blocks.
"""
import os,sys,hashlib,types,time,json
from cohort8 import ROOT,OLD,read,sha,save
from edges8 import reference,fixed,fields,restore_net
import parser7,nets,engine,lexicon7
import torch
from safetensors import safe_open
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRAudioEncoder,Qwen3ASRAudioEncoderConfig
from transformers import WhisperFeatureExtractor

def cpu_tower():
    model=OLD/'auto/model'
    v=json.loads((model/'config.json').read_text())['thinker_config']['audio_config']
    cfg=Qwen3ASRAudioEncoderConfig.from_dict(v)
    cfg._attn_implementation='eager'
    tower=Qwen3ASRAudioEncoder(cfg)
    prefix='thinker.audio_tower.'
    fingerprint=hashlib.sha256()
    with safe_open(model/'model.safetensors',framework='pt',device='cpu') as f:
        weights={k[len(prefix):]:f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
        for k in sorted(weights):
            fingerprint.update(k.encode())
            fingerprint.update(weights[k].view(torch.uint8).numpy())
        tower.load_state_dict(weights,strict=True)
    tower=tower.float().eval().requires_grad_(False)
    def with_blocks(module,args,kwargs):
        h,cs=args
        assert int(cs[0])==0 and int(cs[-1])==h.size(0)
        mask=tower._prepare_attention_mask(h,cs)
        assert mask is not None
        kwargs['attention_mask']=mask
        return args,kwargs
    for layer in tower.layers:
        layer.register_forward_pre_hook(with_blocks,with_kwargs=True)
    ff=WhisperFeatureExtractor.from_pretrained(model,local_files_only=True)
    def extract(x):
        z=ff([x],sampling_rate=16000,padding=True,return_attention_mask=True,truncation=False,return_tensors='pt')
        n=z.attention_mask.sum(-1).long()
        assert n[0]==len(x)//160==z.input_features.size(-1)
        parts=[]
        hooks=[tower.layers[i].register_forward_hook(lambda m,a,v:parts.append(v[0])) for i in [15,21]]
        try:y=tower(z.input_features[0].bfloat16().float(),feature_lens=n).last_hidden_state
        finally:
            for h in hooks:h.remove()
        assert len(y)==int((n%100+7)//8+n//100*13)
        return torch.cat(parts+[y],dim=-1)
    return extract,fingerprint.hexdigest()

def cpu_route():
    base=OLD/'auto'
    t=types.SimpleNamespace()
    t.metric=restore_net(nets.Relate,'relate900.pt')
    t.duet=restore_net(nets.Duet,'duet2000.pt')
    t.loc=restore_net(nets.Locator,'loc1500.pt')
    t.ctc=restore_net(parser7.Bridge,'ctc7.pt')
    s=torch.load(base/'ctc7.pt',map_location='cpu',weights_only=True)
    c={k:i for i,k in enumerate(s['chars'])}
    t.enc=[s['head'][k] for k in ('weight','bias')]
    data={e['word']:e for e in json.loads((base/'factory7.json').read_text())}
    t.words=sorted(data)
    assert len(t.words)==64
    vals=torch.stack([lexicon7.decode7(data[k]) for k in t.words])
    t.keys=t.metric(vals[:,0,:])
    t.refs=t.duet(vals[:,1:,:])
    t.table=[torch.tensor(row) for row in zip(*[(c.get(w[0],0),c.get(w[min(1,len(w)-1)],0),
         float(w[0]==w[min(1,len(w)-1)]),len(w)==1,all(t in c for t in w[:2])) for w in t.words])]
    return t

def comparison(ref,tmp,k):
    row={}
    for name in ('local','audio','ct','at','loc'):
        delta=(tmp[name].float()-ref[name].float()).abs()
        row[name]=float(delta.max())
        if name=='local':
            row['earlier']=float(delta[:-7].max())
            row['frames']=int((delta.amax(1)>1e-5).sum())
            row['local_target']=float(delta[:,k].max())
        if name in ['audio','ct','at']:
            row[name+'_target']=float(delta[k]);row[name+'_words']=int((delta>1e-5).sum())
    return row

@torch.inference_mode()
def run():
    assert not torch.cuda.is_available()
    assert OLD.parent==__import__('pathlib').Path.cwd().resolve()
    torch.set_num_threads(2)
    tic=time.perf_counter()
    plan=json.loads((ROOT/'detail.private.json').read_text())
    for p,h in plan['files'].items():assert sha(p)==h
    inputs=read(OLD/'panel/fresh.inputs.jsonl')
    g=read(OLD/'panel/fresh.gold.jsonl')
    assert len(inputs)==len(g)==1982 and all(d['part']=='fresh' and d['source'] in {'magic','scene','ttrjs','luyin','douyin'} for d in g)
    src={}
    for case in plan['cases']:
        offset=case['group']*16
        group=plan['groups'][offset:offset+16]
        i=case['index'];assert group[i]==case['idx']
        waves=[engine.read_audio(inputs[j]['audio']) for j in group]
        assert len(waves)==16 and all(0<len(x)<=480000 and not engine.silence_or_noise(x) for x in waves)
        assert len(waves[i])==case['frames'] and len(waves[i])<=400000
        width=max(map(len,waves))//160
        lengths=[min((len(x)+159)//160,width) for x in waves]
        assert lengths[i]*160==len(waves[i])
        sizes=[(n%100+7)//8+n//100*13 for n in lengths]
        src[case['code']]=(waves[i],i,sizes)
    print('[PREFLIGHT]',len(src))
    extract,tower=cpu_tower()
    d=cpu_route()
    rows={}
    for case in plan['cases']:
        code=case['code'];k=d.words.index(case['word']);x,i,sizes=src[code]
        z=d.ctc.hidden(extract(x));n=len(z)
        assert n==sizes[i]
        reference(d,z[None],[n])
        baseline=fields(d,0,n)
        item={'effective_frames':n,'right_padding':max(sizes)-n}
        for name,lengths in [('actual_width',sizes),('equal_width',[n]*16),('longer_peer',[n if j==i else n+12 for j in range(16)])]:
            # No operation in the lexical side path reads across the batch axis.
            # All neighbours are zero placeholders so only shape and lengths can change.
            tensor=torch.zeros((16,max(lengths),z.size(1)))
            tensor[i,:n]=z
            reference(d,tensor,lengths)
            before=comparison(baseline,fields(d,i,n),k)
            fixed(d,tensor,lengths)
            after=comparison(baseline,fields(d,i,n),k)
            assert after['local']<1e-5 and after['earlier']<1e-5 and after['audio']<1e-5
            assert before['earlier']<1e-5
            if max(lengths)==n:assert before['local']<1e-5
            item[name]=dict(before=before,after=after)
        rows[code]=item
        print('[ROW]',code,n,item['right_padding'],round(item['actual_width']['before']['local'],6),
              round(item['actual_width']['before']['local_target'],6),round(time.perf_counter()-tic,2))
    out=dict(cases=rows,digest=sha(__file__),utility=sha(ROOT/'edges8.py'),source=sha(ROOT/'cohort.json'),tower=tower,
             files={p:sha(OLD/'auto'/p) for p in ['factory7.json','ctc7.pt','relate900.pt','duet2000.pt','loc1500.pt','model/config.json']},
             torch=str(torch.__version__),variant='CPU FP32 single eager encoder, masked attention blocks, common projected h, CPU lexical path')
    save(ROOT/'real_edges.json',out)
if __name__=='__main__':run()
