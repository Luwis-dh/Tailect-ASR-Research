# 天台话听译 · R02

输入一份本地录音，输出普通话文本。建议将结果用作可校对初稿。数字、否定、改口、人物关系、专名和土话需要对照原声。未出现提示也可能听错。请勿用未复核结果作出有实际后果的判断。

## 在已验证的 AutoDL 上使用

交付目录为 `/root/autodl-tmp/Tiantai_ASR_R02`。使用单张支持 BF16 的 NVIDIA 显卡。保留此目录内的 model、runtime、qwen_asr、policy.json 和源码。程序读取本地音频，不需要联网。不要将输入文件名、录音及输出放到公开目录。

```bash
cd /root/autodl-tmp/Tiantai_ASR_R02
bash run.sh "/绝对路径/录音.wav"
bash run.sh "/绝对路径/录音.wav" --json
```

默认只向标准输出写文本，进度写入标准错误。JSON 额外包含每段起止时间、耗时、生成长度和停止原因。退出码 2 表示部分完成或处理失败。保留已完成段，绝不把未完成当作完整输出。[不确定] 表示局部低置信、切点风险或两种解码差异，[听不清] 可能是静音、低信息噪声、空白识别或中断。complete 记录处理是否走完，不能当作准确率。

### 多条录音共用一个常驻进程

```bash
cd /root/autodl-tmp/Tiantai_ASR_R02
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
runtime/bin/python -u session.py
```

等待标准错误显示 ready，每行向标准输入提供一个 JSON 对象，例如 `{"audio":"/data/first.wav"}`。每行返回一个 JSON，按输入顺序串行处理，输入结束后退出。只在受信任的本机使用，不能接收陌生用户传入的文件路径。冷启动含解释器、依赖和模型加载。常驻 worker 正常时仅加载一次。worker 启动等待上限 90 秒，读文件与规划分段 45 秒，每段父进程等候上限 20 秒，超时后回收进程有额外开销。这些是按阶段的保护，并不保证任意时长的文件 20 秒内完成。异常时核对 error 和 complete。不得静默丢掉已标异常的片段。

## 输入和资源

首选 WAV 或 FLAC，解码依赖 libsndfile。自动转为浮点单声道 16 kHz。长音频先完整读取，内存随总时长增长。请用本地 FFmpeg 将不支持的封装转码到独立路径，避免覆盖原件。可用下面的命令转换单个文件。

```bash
ffmpeg -n -i input.m4a -ac 1 -ar 16000 -c:a pcm_s16le separate.wav
```

## 本地迁移

交付包以 Linux x86-64、CPython 3.12、PyTorch 2.8.0+cu128、Transformers 4.57.6、FlashAttention 2.8.3 为基准。实测平台为用户指定 AutoDL，单张 RTX 4080 SUPER，显存 32,760 MiB。建议先用相同或兼容环境。未验证原生 Windows、CPU、macOS 或其他驱动组合。Windows 可考虑带 NVIDIA 驱动的 WSL2 Linux，但没有做过本地 GPU 实测。运行前用 nvidia-smi 验证 CUDA 可用。下列操作在目标 Linux 的独立目录执行。

1. 在获准取回大文件后，把整个交付目录复制到本地，保留相对目录结构，按 SHA256SUMS 核验。运行环境含二进制包，仍需要宿主驱动和匹配的 Python 标准库。复制的 runtime 绑定 AutoDL 的 Python 3.12 安装路径。跨机器迁移应在新目录重建虚拟环境，原目录保持不动。
2. 以 Python 3.12 建虚拟环境，按下面命令安装。锁文件是实测二进制包版本清单。部分包依赖 CUDA 发行版和可用的软件源。FlashAttention wheel 在远端工作根 state 下单独保存，需要与目标 Python、Torch、CUDA 和 CXX11 ABI 一致。请勿将 Linux wheel 安装到 Windows 原生 Python。
3. 从包含 model 的交付根运行下列命令。重建时直接指定新解释器运行 transcribe.py 和 session.py，避免调用指向原 runtime 的脚本。

```bash
sha256sum -c SHA256SUMS
python3.12 -m venv ../tiantai-venv
source ../tiantai-venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
grep -Eiv '^(torch|torchvision|flash[-_]attn|nvidia-|triton)' requirements.lock > ../tiantai-python.txt
python -m pip install -r ../tiantai-python.txt
python -m pip install --no-deps /path/to/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
python -B test_cpu.py
python -B transcribe.py "/绝对路径/录音.wav" --json
```

推理只加载 model 下从原始千问合并的 C1 权重，外部 V5.1 不参与产品推理。模型指纹、运行时版本和代码见 MODEL.json、requirements.lock、SHA256SUMS。若校验失败应停止并核实副本。