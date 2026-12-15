"""Synthetic Qwen3-ASR interface test. No data, pretrained weights, network, or CUDA."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
import argparse,sys,types,torch,numpy as np
from pathlib import Path
from types import SimpleNamespace as NS
torch.manual_seed(813)
torch.set_num_threads(1)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source",type=Path,required=True,help="local Qwen3-ASR source root")
args=parser.parse_args()
if not __debug__:raise RuntimeError("optimized mode disabled")
import r3_search as m
pkg = types.ModuleType("qbackend")
pkg.__path__=[str((args.source/"qwen_asr/core/transformers_backend").resolve())]
sys.modules[pkg.__name__]=pkg
from qbackend.configuration_qwen3_asr import Qwen3ASRConfig
from qbackend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
cfg=Qwen3ASRConfig(thinker_config=dict(audio_token_id=151676,
  audio_config=dict(num_mel_bins=16,encoder_layers=1,encoder_attention_heads=2,encoder_ffn_dim=32,d_model=32,output_dim=32,downsample_hidden_size=4),
  text_config=dict(hidden_size=32,intermediate_size=48,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=16,rope_scaling=dict(rope_type='default',mrope_section=[4,2,2]))))
cfg._attn_implementation="eager"
model=Qwen3ASRForConditionalGeneration(cfg).cpu().eval()
class Batch(dict):
    def to(self,*args):return self
    def __getattr__(self,k):return self[k]
class Proc:
    tokenizer=NS(decode=lambda ids,**kw:"".join(chr(0x4e00+(i%500)) for i in ids))
    def __call__(self,text,audio,**kw):
        n=len(audio)
        return Batch(input_ids=torch.tensor([[7,151676,151676,151704]]*n,dtype=torch.long),
                     attention_mask=torch.ones(n,4,dtype=torch.long),
                     feature_attention_mask=torch.ones(n,16,dtype=torch.long),
                     input_features=torch.linspace(-1,1,steps=n*16*16).reshape(n,16,16))
engine=NS(w=NS(processor=Proc(),model=model,_build_text_prompt=lambda *a:"fake"),
          cfg=dict(lang="Tiantai",per_sec=9))
xs=[np.zeros(16000,dtype=np.float32)]*3
with torch.inference_mode():
    prefix=m.feature_prefix(engine,xs)
    answer=[1997,2013,2020]
    fast=m.score_ids(model.thinker,prefix,answer,m.TIME()+20)
    batch=m.encode_inputs(engine,xs)
    batch["input_ids"]=torch.cat([batch.input_ids,torch.tensor([answer]*3)],dim=1)
    batch["attention_mask"]=torch.ones_like(batch.input_ids)
    logits=model.thinker(**batch,use_cache=False).logits[:,3:,:].contiguous()
    slow=torch.nn.functional.cross_entropy(logits.view(-1,logits.shape[-1]),torch.tensor((answer+[m.EOS])*3),reduction="none").reshape(3,4).numpy()
    print("max difference",abs(fast-slow).max())
    assert np.allclose(fast,slow,atol=1e-5)
    beams,state=m.beam_candidates(engine,xs[0],3,m.TIME()+15.)
    print("3-beam result statuses",state,[(x["rank"],x["status"],x["tokens"]) for x in beams])
    assert len(beams)==3 and all(v["status"]=="cap" for v in beams)

calls=[0]
def synth_logits(layer,args,out):
    calls[0]+=1
    out=torch.full_like(out,-60)
    if calls[0]==1:out[...,1000:1003]=torch.tensor([5.,4.,3.])
    elif calls[0]==2:out[...,2011]=6.
    else:out[...,151645]=7.
    return out
hook=model.thinker.lm_head.register_forward_hook(synth_logits)
try:
    cases,status=m.beam_candidates(engine,xs[0],3,m.TIME()+15.)
    print("force EOS",status,[(x["rank"],x["status"],x["tokens"]) for x in cases])
    assert len(cases)==3 and all(x['status']=='ok' and x['tokens']==2 for x in cases)
finally:hook.remove()

