"""Run with python -B. CPU only. No corpus, no model weights, no networking."""
import os, sys, ast, json, dataclasses, typing, importlib.metadata
from pathlib import Path
here = Path(__file__).resolve().parent
cache = here / "R01_review_cache"
for k in ("HF_HOME", "TMP", "TEMP", "NUMBA_CACHE_DIR", "XDG_CACHE_HOME","MPLCONFIGDIR", "TORCH_HOME"):
    os.environ[k] = str(cache)
cache.mkdir(exist_ok=True)
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
src = here.parents[1] / "Qwen3-ASR"
sys.path.insert(0, str(src))
model = Path(r"E:\模型中心\Tailect版本\Tailect_v5.1")
import numpy as np
import torch
from qwen_asr import Qwen3ASRModel
from transformers import AutoProcessor
processor = AutoProcessor.from_pretrained(str(model), local_files_only=True, fix_mistral_regex=True)
sft = src / "finetuning" / "qwen3_asr_sft.py"
tree = ast.parse(sft.read_text("utf-8"))
tree.body = [node for node in tree.body if getattr(node, "name", None) in
             ("DataCollatorForQwen3ASRFinetuning", "build_prefix_messages", "make_preprocess_fn_prefix_only")]
cases = {1:"甲。", 7:"乙丙，丁。", 33:"戊。"}
audio = {k: np.zeros(k*16000, dtype=np.float32) for k in cases}
env = dict(dataclass=dataclasses.dataclass, Any=typing.Any, List=typing.List, Dict=typing.Dict, torch=torch,
           load_audio=lambda k,sr: audio[k])
exec(compile(tree, str(sft), "exec"), env)
fn = env["make_preprocess_fn_prefix_only"](processor)
examples = [fn({"audio":k,"text":"language Chinese<asr_text>" + v}) for k,v in cases.items()]
full = env["DataCollatorForQwen3ASRFinetuning"](processor)(examples)
prefix = processor(text=[ex["prefix_text"] for ex in examples], audio=list(audio.values()),
                   padding=True, truncation=False, return_tensors="pt")
lens = prefix.attention_mask.sum(1)
selected = full.attention_mask.bool() & (full.attention_mask.cumsum(1)>lens[:,None])
print(json.dumps({"versions": {k:importlib.metadata.version(k) for k in ("torch","transformers","tokenizers")},
                  "local_src":str(src)}, ensure_ascii=False))
for i,ex in enumerate(examples):
    x = full.input_ids[i]
    expect = processor.tokenizer(ex["target"]+processor.tokenizer.eos_token,add_special_tokens=False)["input_ids"]
    assert torch.equal(x[full.attention_mask[i].bool()][:lens[i]], prefix.input_ids[i][prefix.attention_mask[i].bool()])
    assert x[selected[i]].tolist() == expect
    old = full.labels[i] != -100
    print(json.dumps(dict(seconds=ex["audio"], frames=int(full.feature_attention_mask[i].sum()),
        left_pad=int(full.attention_mask[i].argmax()), prefix=int(lens[i]), target_incl_eos=len(expect),
        official_supervised=int(old.sum()), unintended_prefix=int((old&~selected[i]).sum()),
        bad_audio_tokens=int(((x==151676)&old).sum()), corrected_supervised=int(selected[i].sum()))))

