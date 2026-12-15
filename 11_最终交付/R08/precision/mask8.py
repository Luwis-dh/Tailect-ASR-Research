"""CPU input-shape audit of the frozen R07 text-processor path.
This resolves which attention-mask branch the installed code selects.
It does not run the CUDA kernel or infer that one kernel causes a transcript.
"""
import sys,json
from pathlib import Path
from cohort8 import OLD,ROOT,read,sha,save
sys.path.insert(0,str(OLD/'auto'))
import engine
import torch
from qwen_asr import Qwen3ASRModel
from qwen_asr.core.transformers_backend.processing_qwen3_asr import Qwen3ASRProcessor
from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRConfig
from transformers import masking_utils as masks
from transformers import modeling_flash_attention_utils as fa

@torch.inference_mode()
def run():
    assert not torch.cuda.is_available()
    assert Path.cwd().resolve()==OLD.parent
    torch.set_num_threads(2)
    layout=json.loads((ROOT/'detail.private.json').read_text())
    for name,h in layout['files'].items():assert sha(name)==h
    g=read(OLD/'panel/fresh.gold.jsonl')
    assert len(g)==1982 and all(v['part']=='fresh' and v['source'] in {'magic','scene','ttrjs','luyin','douyin'} for v in g)
    obs=read(OLD/'panel/fresh.inputs.jsonl')
    assert [z['id'] for z in g]==[z['id'] for z in obs]
    proc=Qwen3ASRProcessor.from_pretrained(OLD/'auto/model',fix_mistral_regex=True,local_files_only=True)
    config=Qwen3ASRConfig.from_pretrained(OLD/'auto/model',local_files_only=True).thinker_config.text_config
    config._attn_implementation='flash_attention_2'
    model=Qwen3ASRModel('transformers',torch.nn.Linear(1,1),proc)
    prompt=model._build_text_prompt('','Tiantai')
    prior={v['code']:v for v in json.loads((ROOT/'mechanism.json').read_text())['cases']}
    def layout_of(waves,index):
        b=len(waves)
        z=proc(text=[prompt]*b,audio=waves,padding=True,truncation=False,return_tensors='pt')
        t=z.input_ids.shape[-1]
        m=z.attention_mask.bool();cs=torch.arange(t)
        left=(~m).sum(dim=1)
        assert not ((m.long().diff(dim=1))<0).any()
        pos=m.float().cumsum(-1)-1
        pos.masked_fill_(~m,1)
        out=masks.create_causal_mask(config=config,input_embeds=torch.zeros((b,t,1),dtype=torch.bfloat16),
                                attention_mask=z.attention_mask,cache_position=cs,past_key_values=None,position_ids=pos)
        assert (out is None)==bool(m.all())
        if out is not None:assert torch.equal(m,out.bool())
        packed=bool(fa._is_packed_sequence(pos,batch_size=b))
        return dict(batch=b,width=t,target_pad=int(left[index]),any_rows=int((left>0).sum()),sum_pad=int(left.sum()),
                    returns_mask=out is not None,packed_sequence=packed,
                    expect_varlen=bool(out is not None or packed))
    rows={}
    for item in layout['cases']:
        k=item['code'];i=item['index'];j=item['group']*16
        subset=layout['groups'][j:j+16]
        assert subset[i]==item['idx']
        xs=[engine.read_audio(obs[c]['audio']) for c in subset]
        assert all(0<len(x)<=480000 and not engine.silence_or_noise(x) for x in xs)
        y=xs[i]
        one=layout_of([y],0)
        tiled=layout_of([y]*16,i)
        mixed=layout_of(xs,i)
        assert not one['expect_varlen'] and not tiled['expect_varlen']
        expected=prior[k][prior[k]['primary']]['diff']['padding']
        assert [one['target_pad'],mixed['target_pad']]==expected
        assert mixed['width']-one['width']==mixed['target_pad']
        rows[k]=dict(one=one,copies=tiled,mixed=mixed)
        print(k,mixed['target_pad'],mixed['any_rows'],mixed['sum_pad'],mixed['returns_mask'])
    files={Path(m.__file__).name:sha(m.__file__) for m in [masks,fa]}
    files['modeling_qwen3_asr.py']=sha(OLD/'auto/qwen_asr/core/transformers_backend/modeling_qwen3_asr.py')
    save(ROOT/'mask.json',dict(cases=rows,code=sha(__file__),source=sha(ROOT/'cohort.json'),previous=sha(ROOT/'mechanism.json'),files=files))
if __name__=='__main__':run()
