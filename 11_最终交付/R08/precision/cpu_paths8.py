"""Backend control, two preselected D cases. CPU FP32 only, no generation exports.
This checks the measurement hooks and the direction of precision effects.
It cannot isolate GPU BF16 from the different kernel implementation.
"""
import os,sys,types,json,ast,resource,time,traceback
from pathlib import Path
import torch
from cohort8 import OLD,ROOT,save,read,sha,digest
from mechanism8 import Probe,engine,score7
from real_edges8 import cpu_route
from edges8 import reference,restore_net
import nets,parser7
from qwen_asr import Qwen3ASRModel

def setup():
    assert not torch.cuda.is_available() and os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    path=OLD/'auto'
    e=engine.Engine.__new__(engine.Engine)
    e.cfg=json.loads((path/'policy.json').read_text())
    e.cfg.update(pauses=False,deadline=180)
    e.w=Qwen3ASRModel.from_pretrained(str(path/'model'),dtype=torch.float32,device_map='cpu',
                   local_files_only=True,attn_implementation='eager')
    e.w.model.eval().requires_grad_(False)
    t=e.w.model.thinker
    assert t.lm_head.weight.dtype==torch.float32
    tower=t.audio_tower
    def masked(module,args,kwargs):
        h,blocks=args
        v=tower._prepare_attention_mask(h,blocks)
        assert v is not None
        kwargs['attention_mask']=v
        return args,kwargs
    for layer in tower.layers:layer.register_forward_pre_hook(masked,with_kwargs=True)
    def audio(input_features,feature_attention_mask=None,audio_feature_lengths=None):
        lens=feature_attention_mask.sum(-1).long()
        flat=input_features.permute(0,2,1)[feature_attention_mask.bool()].T.contiguous()
        return tower(flat,feature_lens=lens).last_hidden_state
    t.get_audio_features=audio
    d=parser7.Router.__new__(parser7.Router)
    for name,value in vars(cpu_route()).items():setattr(d,name,value)
    d.ptr=restore_net(nets.Pointer,'ptr2000.pt')
    d.t=t;d.fn=audio;d.tok=e.w.processor.tokenizer
    d.calls=0;d.mode='c';d.handles=[];d.last=[]
    d.cal=torch.load(path/'calib7.pt',map_location='cpu',weights_only=True)
    bg=2.8*(d.cal['y'].float()@d.keys.T)+3*(d.cal['z'].float()@d.refs.T)
    d.bg=bg.quantile(.9993,dim=0)
    tok=[d.tok.encode(w,add_special_tokens=False) for w in d.words]
    d.widths=torch.tensor([len(t) for t in tok])
    d.ids=torch.tensor([t+[0]*(max(map(len,tok))-len(t)) for t in tok])[None,:,:]
    nodes=ast.walk(ast.parse((path/'parser7.py').read_text()))
    keep,=[ast.literal_eval(n.value) for n in nodes if isinstance(n,ast.Assign) and any(isinstance(j,ast.Name) and j.id=='keep' for j in n.targets)]
    def alternatives(w):
        x=[d.tok.encode(v,add_special_tokens=False) for v in keep.get(w,[])]
        return ([v[0] for v in x if len(v)==1]+[-1,-1])[:2]
    d.keep=torch.tensor([alternatives(w) for w in d.words])
    d.multi=d.widths>1
    d.short=torch.tensor([len(w)==1 for w in d.words])
    def listen(x,sizes):
        h=d.ctc.hidden(x)
        h=torch.nn.utils.rnn.pad_sequence(h.split(sizes),batch_first=True)
        reference(d,h,sizes)
        d.sizes=sizes;d.last=[];d.state=[None]*len(nets.LAY);d.lastword=None
        d.mask=torch.arange(h.size(1))[None,:]<torch.tensor(sizes)[:,None]
        d.progress=torch.zeros((len(sizes),len(d.words)),dtype=torch.long)
        d.cache=torch.zeros_like(d.progress,dtype=torch.float)
    d.listen=listen
    e.router=d;d.install()
    p=Probe.__new__(Probe)
    p.e=e;p.t=t;p.d=d;p.calls=0;p.words=d.words
    return p
@torch.inference_mode()
def run():
    assert Path.cwd().resolve()==OLD.parent
    plan=json.loads((ROOT/'detail.private.json').read_text())
    for fn,h in plan['files'].items():assert sha(fn)==h
    g=read(OLD/'panel/fresh.gold.jsonl')
    assert len(g)==1982 and all(d['part']=='fresh' and d['source'] in {'magic','scene','ttrjs','luyin','douyin'} for d in g)
    inp=read(OLD/'panel/fresh.inputs.jsonl')
    assert [z['id'] for z in inp]==[z['id'] for z in g]
    tic=time.perf_counter()
    p=setup();rows={}
    print('[START] FP32 eager, peak RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    for code,mode in [('D1','V51'),('D7','R07')]:
        z,=[q for q in plan['cases'] if q['code']==code]
        i=z['index']
        y=engine.read_audio(inp[z['idx']]['audio'])
        assert not z['bits']['padded'] and len(y)==z['frames']
        def stats(x):
            return dict(matches_old_gpu_single=digest(x.text)==z['hash']['one_'+mode],
                        matches_old_gpu_batch=digest(x.text)==z['hash']['batch_'+mode],
                        term=z['word'] in score7.assign(x.text,set(g[z['idx']]['positive']),True))
        a=p.run(mode,[y],0,z)
        print('[STEP]',code,'one',round(time.perf_counter()-tic,2))
        b=p.run(mode,[y]*16,i,z,tape=a,tile=True,side=a)
        delta=p.compare(a,b)
        assert delta['position'] and delta['decoder_input']['same'] and delta['voice']['same'] and delta['mel']['same']
        assert 'first' not in delta or 'traces' in delta['first']
        # Probe.compare uses pair_bf16 as an old column label. On this backend it is FP32.
        for r in delta.get('first',{}).get('traces',[]):r['pair_cpu32']=r.pop('pair_bf16')
        rows[code]=dict(mode=mode,one=stats(a),copies_fixed=stats(b),diff=delta)
        print('[STEP]',code,'copies_fixed',delta['same_tokens'],delta['same_all_logits'],round(time.perf_counter()-tic,2))
    result=dict(cases=rows,digest=sha(__file__),probe=sha(ROOT/'mechanism8.py'),source=sha(ROOT/'cohort.json'),
          torch=str(torch.__version__),variant='CPU FP32 eager with attention blocks, 1 vs 16 tiled fixed encoder')
    save(ROOT/'cpu_paths.json',result)
    print('[DONE] elapsed',round(time.perf_counter()-tic,2),'peak RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
if __name__=='__main__':
    try:run()
    except BaseException as x:
        print('[ERROR]',type(x).__name__,[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(x.__traceback__)][-9:])
        raise SystemExit(1)
