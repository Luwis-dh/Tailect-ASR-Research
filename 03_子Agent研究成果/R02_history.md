# R02　V5.1 权重、历史训练与异常时延核查

2026-12-14，history 子 Agent。仅后台只读核对本机历史文件。未访问现行测试集，未访问远程，未运行模型，未传输音频，未看历史识别原文，也未作人工听校。以下是文件静态检查、本地摘要计算和可验证的推断。任何新的实测都应另列。

## 结论

- E 盘 V5.1 权重及配置、分词器、预处理配置与本地保存的远程历史哈希逐项匹配。该证据不能确认 11 月事故时线上服务的实际权重哈希。
- 找到一条能定位原始波形的历史慢例。11 月 10 日，该音频整段返回成功，分成 21 个短片段后，其中一个 5 秒片段等待 120.014 秒后客户端超时。该例来自台州多地方言试听站点，不能作为天台话准确性样本。
- 11 月 12 日内网 180 秒超时是另一组事件。历史调研记载了超时和工作台重复请求，三例本机直连均完成，缺失请求关联证据。不能把服务超时直接归给模型，更不能据此认定漏译、重复或模型死循环的原因。
- 候选历史训练目录与 V5.1 训练状态冲突。即使部分历史训练与本地验证音频哈希没有交集，V5.1 对正式评测样本的暴露情况仍应全部标为未知。建议只比较在同一批输入上的实用性，不据此主张对未见样本的泛化优势。

## 权重与训练身份

本地目录 E:\模型中心\Tailect版本\Tailect_v5.1。比对记录为本项目 09_运行状态与恢复\recheck.txt 中此前的远程哈希。本机用 PowerShell Get-FileHash -Algorithm SHA256 及 Python hashlib 校验。

| 本地文件 | SHA256 | 远端历史记录 |
|---|---|---|
| model.safetensors | 13689e0fdc342ea86c2641b6e72db5f9a1f6a92d83b7269d511341c5fbed78c7 | 一致，4076191640 字节 |
| config.json | 2e74a751548b8ad7d7526d29365ad8144c345d8b412b1152d25dc6698452712f | 一致 |
| tokenizer.json | 765730b866a766806c9e61183cf3844357bec96a3b559eb466046316ed0029a4 | 一致 |
| preprocessor_config.json | 45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d | 一致 |
| generation_config.json | 1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c | 文件内容一致，历史未列哈希 |
| trainer_state.json | 7b6cc581affcc298cdd55b5aa0255132abbe1b3f50a225ff43dbf91f6dfad4e1 | 仅本地核实 |
| training_args.bin | f6d4d058bfa0396c19135912bc92edae9dac2256f52dad3fd00998225bd250e3 | 仅本地核实 |

用 zipfile 和 pickletools.genops 静态检查 training_args.bin 的 data.pkl 操作码，未反序列化对象。状态记录为单设备 batch 6，梯度累积 5，学习率 2e-5，cosine，预热比例 0.05，BF16，gradient_checkpointing，paged_adamw_8bit，按 duration 分组，seed 42，输出 /work/checkpoints。trainer_state.json 记录单轮 14666 步、每 1000 步保存、每 10 步记日志。目录中有 rng_state_0.pth 和 rng_state_1.pth。

正 epoch 日志中 step × 5 / epoch 均近似 73,327。若是两进程常规分布式采样、未丢末批且无额外样本调度，对应约 879,913–879,924 行。该行数依赖假设。E:\Tailect_Taizhou_Qwen3_Training_20261101 的 run_config.json、launch_training.ps1 记载 592,537 行、单卡 batch 2、累积 8、每 3000 步保存，检查点目录为 checkpoint-3000。另一个 11 月交付目录七个通用包 train 合计 884,107 行，若计入单列 110 包为 887,445 行。没有训练作业 ID、最终清单摘要或日志能将其中一份确认为该权重的真正训练集合，过滤或混采都可能改变行数。

## 有限的交叉查重

对 11 月 1 日候选 data\train.jsonl 天台行与 11 月交付本地天台 validation.jsonl 进行文件级哈希对比，未解码语音。候选训练中 2,676 条文件可读，计 2,660 个不同 SHA256。本地验证 6,239 条中排除 430 条受限来源，8 条 magic 路径在本地未找到，其余 5,801 条均可读且 SHA256 各异。两侧整文件哈希交集为 0。此处未比较波形再编码、截取片段、同人同稿或训练清单变种。11 月交付验证与 12 月正式验证的样本范围不同。正式划分与泄漏检查以本次主作业审计为准。

以下为可复现本段汇总的本地只读程序。可用 PowerShell 将代码块以 here-string 传给 python -B -X utf8 -，只输出计数。

~~~python
from pathlib import Path
from collections import Counter
import hashlib, json

old = Path("E:/Tailect_Taizhou_Qwen3_Training_20261101/data/train.jsonl")
dev = Path("E:/浙江省方言内网数据交付_20261101/浙江省/台州市/天台方言/validation.jsonl")

def index(path):
    counts, digests = Counter(), set()
    for line in path.open(encoding="utf-8-sig"):
        if path == old and "tiantai" not in line.lower():
            continue
        rel = json.loads(line)["audio"]
        if "110" in rel.split("/")[:-1] or "110_audio" in rel or "110_biaozhu" in rel:
            counts["skip"] += 1
            continue
        f = Path("E:/方言") / rel.removeprefix("/audio/") if path == old else path.parent / rel
        if not f.is_file():
            counts["missing"] += 1
            continue
        with f.open("rb") as audio:
            digests.add(hashlib.file_digest(audio, "sha256").hexdigest())
        counts["read"] += 1
    print(counts, len(digests))
    return digests

print(len(index(old) & index(dev)))
~~~

## 历史时延事件 A　2026 年 11 月 10 日

证据根目录 E:\Tailect_server\experiments。脚本为 scripts\run_full_transformer.py 与 scripts\run_whole_transformer.py。结果为 results\transformer_full_results.json 与 results\transformer_whole_file.json。脚本名含 transformer，但切片结果的 engine 字段明确为 vLLM 0.14.0，均向同一个本机 /v1/audio/transcriptions 地址提交 model=Tailect_v5.1、language=zh、response_format=json。未记录当时生成策略或服务端请求结束时间。两脚本均定位至同一个 WAV，且 Path.samefile 为真。本地路径从脚本 src 或 p 静态读取，勿执行旧脚本。站点标题含台州、铠甲勇士、试听，页面涉及多个地区。音频没有核实为纯天台话。

源文件 H01 的 SHA256 为 1b200628d5746023df4abc915f943b17459591e59f785815224ce0b26f2eebca。单声道 16 kHz PCM16，1,645,133 帧，102.8208125 秒。旧脚本在请求后移除了各短片段，原文件仍可定位。只核对文件字节与 WAV 头。

| 历史操作 | 结果 |
|---|---|
| 未额外处理的整段，客户端超时阈值 1200 秒 | HTTP 200，用时 30.16 秒 |
| 从零起按 5 秒切片，执行 volume=-6dB,alimiter=limit=0.89 后编码为 PCM16，串行请求，阈值 120 秒 | 21 段中的 20 段为 HTTP 200，成功用时中位数 1.8605 秒，范围 1.268–3.321 秒 |
| 上述切片索引 1，原始时间 [5, 10) 秒 | 记录 status=0 与 timeout，120.014 秒客户端未拿到结果。不能当作生成已完成，不能归入成功分位数 |

若获授权仅作延迟回放，核对 H01 哈希后可用以下无标签管线按旧脚本重建慢例。旧处理同时更改了切点、响度和容器编码，不能单因素归因。避免在原目录运行旧脚本或覆盖任何历史结果。

~~~sh
ffmpeg -v error -ss 5 -t 5 -i "$H01" -af 'volume=-6dB,alimiter=limit=0.89' -c:a pcm_s16le -f wav pipe:1
~~~

建议在独立性能回放中同时测原波形同一范围和前后相邻片段，记录软件版本、首次/预热延迟、EOS、生成 token 数、连续重复、未完成、退化路径与重新就绪时间。分离进程级超时和生成上限。勿借用整段标签评短片段，勿将其纳入训练，根据正式评测划分独立处理。

## 历史时延事件 B　2026 年 11 月 12 日内网

E:\Tailect_server\docs\research\V5.1内网超时差异调研.md 为历史调研记录，未重新检查内网原始日志。记录称 API 等待原生 ASR 达到 180 秒后 ReadTimeout，工作台曾对同一输入提交两次并发纯识别，直接调用统一 API 也曾超时。跨重启的多实例 max_num_seqs 有 4、7、32，缺统一 request ID，无法将队列、重复调用、服务端生成与具体超时逐一对应。另有说话人分段失败后整段回退超时的例子，应单独看待。文档称本机三段历史音频用原始 WAV 直连 v14 镜像 qwen-asr-serve，vLLM 0.14、单实例 max_num_seqs 4、max_model_len 65536，分别用时 22.23、40.34、34.27 秒，均成功。权重载入约 150 秒，服务约 3 分钟就绪，和热态延迟分开。缺三条可唯一对应的文件哈希，不将事件 A 混同到事件 B。

E:\Tailect_server\Tailect_server_official 的 config.py、deploy\tailect.py、core\native_asr_client.py 与记录吻合。原生 HTTP 只传模型与文件，无显式语言、max_tokens 或 repetition_penalty。普通整段请求默认不经 VAD，统一接口会转 16 kHz 单声道，工作台还有额外响度和首尾处理。V5.1 的 .tailect-runtime-qwen3\sitecustomize.py 为 qwen-asr 0.0.4 补足 tokenizer 注册。权重目录 generation_config.json 为贪心，EOS 候选 151643 与 151645、PAD 151643。vLLM 原生 HTTP 当时的生效解码参数仍不明，不能用其他嵌入式分支配置或 Python 库默认值替代。

本次若使用 Transformers 统一后端与配置，可用于隔离比较权重，须单独标为受控比较。建议分别给出所有后端的原始行为、交付端保护行为与超时后剩余工作，并区分业务端到端等待和 GPU 解码时间。未经当前实测，不宣称历史慢例已解决。
