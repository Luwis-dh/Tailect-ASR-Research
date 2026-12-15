# 天台话听译 R03 使用手册

将本机的一份天台话录音转成普通话初稿。偶尔处理一份录音，按第 1 节操作。连续处理多份录音，使用第 3 节的常驻模式。首次在另一台电脑部署，先看第 5 节。

**采用初稿前先回听原声。** 请逐一核对人名、地名、数字、单位、日期、否定词和说话人临时改口的地方。即使没有任何标记，也可能出现漏听或误听。请勿让程序依据初稿自动执行付款、下单、身份确认等操作。

## 1　识别一份录音

在已部署 R03 的 Linux 主机上运行。AutoDL 交付目录是 `/root/autodl-tmp/Tiantai_ASR_R03`。请先确认该目录已有 `MODEL.json`、完整的 `model/`、`qwen_asr/` 和可用的 `runtime/bin/python`。只有脚本和依赖清单时，无法进行识别。

把 `/data/input.wav` 换成**运行程序的主机上**实际可读的录音路径，保留引号。优先使用 WAV 或 FLAC。每次只传一个文件，不接受目录、网址或网络共享形式的路径。

```bash
cd /root/autodl-tmp/Tiantai_ASR_R03 &&
bash run.sh "/data/input.wav"
```

终端会先显示片段序号和时间范围，最后给出全文。每次调用都会重新加载模型。程序默认不保存结果。如需回听定位，建议直接用下面的命令代替上面的识别命令，一次生成带时间的 JSON 和便于阅读的文本。每次在主目录下新建私人目录，避免覆盖上次结果。

```bash
(
  set -eu
  umask 077
  cd /root/autodl-tmp/Tiantai_ASR_R03
  out=$(mktemp -d "$HOME/tiantai-r03.XXXXXXXX")
  printf '本次结果保存在 %s\n' "$out"
  rc=0
  bash run.sh "/data/input.wav" --json > "$out/result.json" || rc=$?
  runtime/bin/python -B -c '
import json, sys
r = json.load(sys.stdin)
print(r["text"])
print("完整处理", r["complete"], "首处异常起点（秒）", r["first_incomplete_start"], file=sys.stderr)
' < "$out/result.json" > "$out/result.txt"
  exit "$rc"
)
```

将 `result.json` 和 `result.txt` 一起保留。标准输出只含识别结果，进度和报错走标准错误。不要用 `2>&1` 合并两路输出。单文件识别正常完成返回 `0`，程序报告处理不完整或参数错误时返回 `2`。其他非零退出码、空文件和无法解析的 JSON 都按失败处理。只要出现异常，就按第 4 节检查。

## 2　按标记回听

在 `result.json` 中找到含标记的 `segments` 条目。用该段的 `start` 和 `end` 定位原录音，单位为秒。先听上下文，再核对这一段的文字 `hyp`。`text` 是依次拼接的全文，换行可能来自分段或停顿复核，不能据此区分说话人。

| 看到的提示 | 怎么处理 |
|---|---|
| `[不确定]` | 可能是局部把握较低、整段文字偏少、切点附近有连续说话声，或两次识别有分歧。段首标记可能涉及整段。若 `boundary_start` 或 `boundary_end` 为真，连相邻片段一起听。 |
| `[听不清]` | 先看 `status`。`silent` 表示程序判为静音或噪声，仍保留时间范围。其他情况可能是空答、截断或处理失败，不能据此断言无人说话。 |
| `critical_conflict` 或 `review_conflict` | 整段和停顿处分开识别的结果存在分歧。优先核听否定、数值、约数和更正。若出现 `whole_hyp` 或 `alternate_review`，可对照查看。不要把互相竞争的两种文字直接拼在一起。 |
| `recovered=true` | 首次遇到重复或长度上限，程序在合适的停顿处又识别了一次。核对 `first_stop` 和原声，尤其留意真正的重复、逐位报数和改口。 |

`complete=true` 只说明处理流程完成。含疑点、自动重试成功、整段静音时也可能为真。`unclear_segments` 按输出含左方括号的片段计数，无法推算错误率。`review_complete` 只反映停顿复核情况，`false` 表示有复核未完成，`null` 表示没有记录到这类复核，`true` 也不代表有人听过原声。

## 3　连续识别多份录音

多份录音可共用一个已加载模型。在交付主机上执行以下命令。

```bash
(
  set -eu
  cd /root/autodl-tmp/Tiantai_ASR_R03
  umask 077
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
  export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1
  runtime/bin/python -B -u session.py
)
```

1. 等标准错误出现 `ready` 和启动秒数。启动失败时可能先收到一条 `error_stage` 为 `load` 的错误 JSON，随后进程退出，退出码为 `2`。
2. 每次向标准输入提交一行 UTF-8 JSON。把下面两行中的路径改为各自的实际路径。每行按回车提交，收到一个完整 JSON 后再提交下一行。
3. 逐条核对返回的 `complete`、`issues` 和 `error`。正常结束整个会话的退出码可能为 `0`，即使其中有单条请求失败。最后一条返回后，关闭标准输入即可释放模型。在交互终端可在空行按 Ctrl+D。

```jsonl
{"audio":"/data/first.wav"}
{"audio":"/data/second.flac"}
```

常驻模式按顺序逐份处理，不开放网络端口。工作进程异常退出时，程序会尝试在下一条有效请求时重新加载。失败的那一份需另行检查和重试。不要并发写入同一个会话。为避免重复占用显存，建议一张卡先只开一个会话。

`load_seconds` 是当前工作进程的加载耗时，不能按每次请求重复累加。单文件模式的 `elapsed` 含加载和收尾，常驻模式成功请求的 `elapsed` 从加载就绪后计算。两者都是秒。

## 4　长录音和异常处理

程序用 SoundFile 读取整份文件，转为单声道、16 kHz，再按顺序分段。外层每段最多 25 秒，尽量在低能量处切开。段内有较长停顿时可能再做复核。程序会等整份录音处理结束或发生可报告的中断后才返回结果，片段进度本身不能用来恢复识别。

**优先看 `issues` 和 `first_incomplete_start`。** 异常列表中的 `index` 从 0 开始，终端进度从 1 开始。`error=null` 也可能伴随 `complete=false`。先保存已有结果，再根据下表处理。

| 现象 | 下一步 |
|---|---|
| `input` 或 `read` 阶段失败 | 确认路径、权限、文件非空和格式可解码。常驻模式还需检查每行是一个 JSON 对象，`audio` 为字符串，键名没有重复。 |
| `load` 阶段失败 | 检查权重、解释器、CUDA、BF16、FlashAttention 和空闲显存。请勿依赖 `run.sh` 自动选择环境，缺少可执行的 `runtime/bin/python` 时它会退回环境中的 `python`。 |
| `repeat`、`cap`、`timeout` | 分别表示重复、生成长度到限、超时。保留已输出的文字，对照原声核查。后续片段可能已经正常返回，勿把首次异常后的全部内容丢弃。 |
| `empty`、`partial` 或 `check_incomplete` | 存在空答、只恢复了部分内容或停顿复核未完成。即使单段 `status=ok` 也要检查 `issues`。 |
| `worker_exit`、`EOFError`、`TimeoutError` 或处理未完成 | 先看 `failed_segment` 定位故障段，再看 `unattempted_start` 和 `unattempted_segments` 定位尚未尝试的部分。尚未确定总段数时可能为 `null`。 |
| `error_stage=finish` | 即使已经收到全部片段，仍缺最后的完成确认。核查结尾，必要时重跑。 |

`returned_segments` 统计实际收到的片段，包含有问题的片段。发生中断时，`segments` 末尾可能另有一条错误提示。例如，第 2 段覆盖 18 至 36 秒，处理这段时发生中断，下一段从 36 秒开始。为防漏掉故障段，应从 18 秒附近开始回听，不能只从 36 秒继续。若更早的片段也有疑点，需逐项处理。

启动等待上限为 90 秒，读取和规划首段等待 45 秒，之后每次等下一条片段或结束消息的上限为 20 秒。单次模型生成还设置了 12 秒的时间参数。分段、复核及回收工作进程均需额外时间。以上数值不能用作整份录音的耗时承诺。

内存占用随录音时长、原始采样率和声道数增长。内存不足、读取超时或文件很长时，可先按自然停顿另存为较短的文件，保留各文件在原录音中的起始秒数。分开识别后，给段内时间加上相应偏移，并回听接缝。程序不会自动续跑。若格式不兼容，可用已安装的 FFmpeg 转成一个新文件，`-n` 防止覆盖已有文件。下面的 `-ac 1` 会把声道混为一轨，仅限确认单声道或各声道信号相容时使用。双轨分别说话、局部反相或声道不明时，先去掉 `-ac 1`，保留原有声道，按后文的 `check_channels.py` 检查和分轨。混好再检查已无法恢复相消的声音。

```bash
umask 077
ffmpeg -n -i "/data/input.m4a" -ac 1 -ar 16000 -c:a pcm_s16le "/data/input-converted.wav"
```

## 5　在另一台 Linux 电脑部署

### 准备完整副本

远程目录位于 AutoDL 数据盘。关机、释放实例和备份是三件不同的事。释放实例、平台回收或存储到期可能导致文件丢失。请在获得授权后将完整交付目录复制到独立的受控存储，保留隐藏文件、目录结构和执行权限，并在释放原存储前验证副本可用。源码和摘要无法还原权重。

- 保留 `model/` 下的全部权重分片、索引、配置及分词器文件，保留 `qwen_asr/`、`policy.json`、全部入口和复核脚本、测试、`requirements.lock`、`MODEL.json` 和 `QWEN_LICENSE`。不要混入其他版本的模型分片或脚本。
- 根据交付记录比对 `MODEL.json` 的 SHA-256。若另附 `SHA256SUMS`，先比对清单自身摘要，再在完整副本根目录执行 `sha256sum -c --quiet SHA256SUMS`。任何摘要不符都应先停止并核对副本。
- 下列命令可从副本根目录核对 `MODEL.json` 列出的脚本和模型文件，并排查额外权重分片。该检查只覆盖清单所列范围。

```bash
python3.12 -I -B - <<'PY'
import hashlib, json, pathlib
root = pathlib.Path.cwd()
meta = json.loads((root / "MODEL.json").read_text(encoding="utf-8"))
if meta.get("system") != "Tiantai_ASR_R03":
    raise SystemExit("交付版本不符")
for folder, table in [(root, meta["script"]), (root / "model", meta["model"])]:
    for name, expected in table.items():
        path = (folder / name).resolve(strict=True)
        if not path.is_relative_to(folder):
            raise SystemExit("文件路径超出目录")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise SystemExit("摘要不符 " + name)
shards = {p.name for p in (root / "model").glob("*.safetensors")}
if not shards or shards != {n for n in meta["model"] if n.endswith(".safetensors")}:
    raise SystemExit("权重分片不符")
print("所列文件和权重分片核对通过")
PY
```

### 重建运行环境

目标为 Linux x86-64、CPython 3.12 和一张支持 BF16、FlashAttention 2 的 NVIDIA CUDA 显卡。引擎使用第一个可见设备 `cuda:0`。用 `nvidia-smi` 检查驱动和空闲显存，确认驱动可运行 CUDA 12.8 对应的 PyTorch。用 `df -h . "$HOME"` 查看存储空间，给权重、依赖、新环境和安装缓存留出余量。此版本没有 CPU 推理入口。原生 Windows、macOS、WSL2 及其他硬件组合不在本手册的验证范围内。

R03 与 R02 的 `requirements.lock` 摘要一致，共 69 项。迁移参考版本为 PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、Transformers 4.57.6、FlashAttention 2.8.3。复制来的 `runtime` 仍可能依赖原主机的 Python 标准库和系统库。建议在副本之外另建虚拟环境，保留原目录。

在副本根目录按顺序执行，若有报错请先解决再继续。安装需要可用的软件源，或事先准备相同版本的离线安装包。以下示例指定了 CUDA 版 PyTorch 的软件源，FlashAttention 需另备与 Python、PyTorch、CUDA、系统架构和 C++ ABI 匹配的可信 wheel。请把 `/path/to/` 改成实际存放路径。

```bash
umask 077
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
V=$(mktemp -d "$HOME/tiantai-r03-venv.XXXXXXXX")
printf '请记下环境目录 %s\n' "$V"
python3.12 -m venv "$V"
source "$V/bin/activate"
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.8.0+cu128' 'torchvision==0.23.0+cu128'
grep -Eiv '^(torch|torchvision|flash[-_]attn)==' requirements.lock > "$V/deps.txt"
python -m pip install -r "$V/deps.txt"
python -B - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI)
PY
```

上行应显示 `2.8.0+cu128`、`12.8` 和 `True`，再安装下列文件名对应的 wheel。若输出不匹配，不要强装或改名安装。软件源找不到锁定版本时，先取得对应的安装包。

```bash
python -m pip install --no-deps "/path/to/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
python -m pip check
python -B - <<'PY'
import torch, flash_attn, transformers, soundfile, soxr, qwen_asr
from pathlib import Path
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("请检查 CUDA 和 BF16 支持")
if not Path(qwen_asr.__file__).resolve().is_relative_to(Path.cwd() / "qwen_asr"):
    raise SystemExit("未载入交付包内的 qwen_asr")
print(torch.cuda.get_device_name(0), transformers.__version__, flash_attn.__version__)
PY
python -B test_supervision.py
```

交付目录的 `runtime/bin/python` 已通过 `test_supervision.py` 的 8 项合成测试。它覆盖输入、超时、结果保留和工作进程恢复等行为，不加载真实权重。真实权重验收、耗时和资源占用以单独的验收记录为准。上述迁移步骤依据依赖清单及已有部署记录整理，新主机还需独立试运行。

保持新环境已激活，在副本根目录选用以下一条命令。先用一份经授权、内容已知的短录音核对全文、时间范围和 `complete`，再试长录音。以后进入新终端时，用记下的环境目录重新激活虚拟环境。直接调用新环境的 `python`，避免 `run.sh` 优先选用旧 `runtime`。

```bash
python -B -u transcribe.py "/data/input.wav" --json
```

```bash
python -B -u session.py
```

### 文件和访问权限

推理从本地 `model/` 加载权重，无需在线下载模型。若在云主机执行，录音和输出也在云主机上处理。仅处理获准使用的文件，给录音、转码副本、结果及日志设置私有权限。不要把常驻进程直接接到公开服务，也不要接受陌生人提交的文件路径。程序可以读取运行账户有权访问的本地文件。


## 6　检查双轨或立体声录音

如果左右声道分别能听见，合起来却漏了一段，先在交付目录运行独立检查。普通识别入口不会自动执行这一步。

```bash
runtime/bin/python -B check_channels.py "/data/input.wav"
```

提示的区间按秒标出，重点回听相位抵消处。报告提醒时也会正常退出，不能只看退出码。两边同时说不同的内容，即使没有相消也可能互相遮住。怀疑是双轨录音时，可为每个声道生成一份录音，分别识别。将输出改成能容纳多份未压缩录音、尚未存在的私人目录，父目录事先准备好。

```bash
runtime/bin/python -B check_channels.py "/data/input.wav" --split-to "/data/my_new_channels"
bash run.sh "/data/my_new_channels/channel_01.wav"
bash run.sh "/data/my_new_channels/channel_02.wav"
```

分轨保留原采样率和每轨解码样本，双精度 WAV 约需每秒每声道 8 倍采样率的字节数。工具会回读校验，源录音不变。若原本就是同一次发言，不要把两稿直接拼成两句话。若分属两人，按时间对读，核实谁说了什么。检测通过仅表示未检出相应的相消风险，不保证识别完整。

**输出完整性**　即使主稿有文字，分段复核失败仍可能返回 `complete=false` 或 `check_incomplete`。请看异常时间。相反，`complete=true` 只表示程序成功处理，并不证明保留了全部语义。`critical_conflict` 也不能覆盖“我给你”和“你给我”的颠倒。

## 两种推理入口与双稿回听

R03 主入口使用 F1 第 4000 步合并权重。另有一个对照入口，只把旧权重放在新的推理流程里。交付根目录保存两者共同的运行环境，完整复制时要包含 `guard51/` 、`review_pair.py` 与 `review.py`。

```bash
cd /root/autodl-tmp/Tiantai_ASR_R03
bash guard51/run.sh "/data/input.wav"
bash guard51/run.sh "/data/input.wav" --json
```

两条命令任选一条。第一条给出完整普通话初稿，第二条给出片段和复查状态。常驻版本使用 `bash guard51/run.sh --session`，每行输入仍按第 3 节。原生运行脚本依赖上级目录的运行环境。迁移到新环境时，在已安装全部依赖的激活环境中从副本的根目录执行以下命令，可明确选用新解释器。

```bash
PYTHONPATH="$PWD/guard51:$PWD" python -B guard51/transcribe.py "/data/input.wav" --json
```

先后运行两版并列出值得回听的时间范围，可以使用下面的可选入口。先确认随附环境在当前 Linux 主机能启动。这个入口调用两个 run.sh，若在另一台机器上重建了 Python 环境，需要在运行副本中让两个脚本都使用目标解释器。保留验签副本，修改后另做校验。

```bash
runtime/bin/python -B review.py "/data/input.wav"
```

需要结构化结果时追加 `--json`。一次只启动一版，先 V5.1 保护版，后 R03 F1。两次冷启动和两次推理的耗时都会产生。它把两份稿子各自保留，单列否定、改口、约数、数值单位和疑似缺段的差异。`review.py` 还会列出各自复听的关键信息冲突、重听替换和边界风险，即使两个主稿相同。`review_pair.py` 是其依赖的双稿比较模块，保留这两个文件并确保两个 `run.sh` 均有执行权限。提示范围以处理片段为单位，没有逐词对齐。时间或片段划分不一致会停止逐段比较。若一版失败，查看可用的文字、失败原因及未处理位置。文件变化或上一个进程没有安全退出时，会跳过后续处理。

只有两版完成且边界可比时返回 0，其他情况为 2。每版另外设 165 秒无输出、3600 秒总时限及 64 MiB 监督输出限制。两份同样的错误不会因对照自动暴露。请不要简单合并、不加核对地补回另一版多出的字，尤其遇到说话者改口、重复和一问一答时。原始录音和两份稿子都应留在可信设备。
