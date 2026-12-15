# R06 可选单词注册

此工具给已导出模型临时加一个新词。每条支持录音只更新一个含 3 × 2048 个数的小矩阵，主干、原有 1005 条词向量和服务目录均不写入。注册后的权重文件独立存放。默认启动 R06 仍使用原版。仅适用于带 Lexical 或 Ordered 分支、同一组已训练词向量的 R06。

## 在现有 R06 环境使用

使用 R06 已有 Python 环境和支持 BF16 的 NVIDIA GPU。训练另需 scipy。以下命令从含 release/ 和 enroll/ 的目录执行。不要在同一块正在提供服务且没有足够空闲显存的 GPU 上另启任务。所有脚本都可加 -B 禁止在导出包生成字节码。

先录一遍要学的词，提供希望显示的标准写法。输入建议用单声道 WAV，录音首尾可留空白。默认仅接受单段清晰发音，音频总长 0.2 至 10 秒，有效发音 0.2 至 1.25 秒。侦测到多次朗读时会拒绝注册，确实要只用首段可追加 --first。目标为 1 至 8 个汉字或字母数字。输出路径须为一个新文件，所在目录必须存在且支持硬链接。

    python -B enroll/register6.py --release release --audio ./入词.wav --word 不认识 --out ./新词01.pt

比较另一条录音的注册前后结果，可对照输出中的 original.text 和 registered.text。平时移除 --compare 即只跑一次已注册模型。多个文件可以重复传 --extra 参数。

    python -B enroll/listen6.py --release release --audio ./另一段录音.wav --extra ./新词01.pt --compare

若要在已有 Python 进程中使用，需先将 release 和 enroll 加入模块查找路径。在独立、空闲的 Engine 上加载。每个 Engine 同时只运行一个请求。

    from runtime6 import Engine
    from cold6 import install
    engine = Engine()
    ext = install(engine, "./新词01.pt")
    try:
        print(engine.transcribe("./另一段录音.wav")["text"])
    finally:
        ext.remove()

不加载权重、在当前引擎执行 remove() 或重启原版进程即可恢复。不要用 sidecar 替换 dialect.pt。权重含可关联原录音的声学特征，按私有模型管理。只加载本地可信文件。校验覆盖旧词分支哈希、张量形状及数值范围，不鉴证模型主干、说话人身份或文件来源。

## 如何工作

- 截取一次发音，首尾各加 150 毫秒空白。用原声、0.86 和 1.14 倍重采样版本建立三个声学模板。速度变化同时改变音高。另生成三种不同留白和变速的训练视图。共用一个标准词标注，所有变体都来自同一条录音。
- 复用第 16、22 层的内部声学特征和原词分支标准化参数。每个模板保留首中尾三段。选出与它们接近的 4 条旧词模板作竞争项，无需加载旧录音。
- 匹配时向左右各考察最多 5 帧。新词三段顺序分数须高于 0.64，并且超过旧词竞争项至少 0.015，才会在局部传递连续权重。不同录音之间和首尾都禁止跨界。在没有顺序检查的原版 Lexical 上，新词仍做自己的顺序检查。
- 保持原分支和解码器冻结，梯度通过解码器回传，只训练三个时间位置对应的残差向量，共 24 步。加载后依据激活强度在音频特征送入解码器前相加，最多一个新增词在同一帧起作用。不会查文字表、替换字幕或启动第二次识别。长录音沿用原分段。
- 未触发时加值为零。相似词、同音词或说话速度改变仍可能误触发或未触发。若一个词改变了整句解码的起点，后续内容也可能变化。建议逐项比较未训练的说话人、自然句和近音无关词。注册成功本身不能证明理解或跨人泛化。加入多个词后应一并复测。

## 检查与重现

CPU 单元测试不需要数据或模型。

    CUDA_VISIBLE_DEVICES='' python -B enroll/test_cold6.py -v

demo6.py 供原始研究实例复现，另需原 R06/learn.jsonl、lex400.pt 和授权训练音频，输出子目录不能已存在。部署和日常注册均无需这些研究数据。实例上按现有 GPU 调度规则运行。

    python -B enroll/demo6.py enroll/replay01

在同一新目录内继续固定权重的位置对照与整段计分。

    python -B enroll/probe6.py enroll/replay01
    python -B enroll/audit6.py enroll/replay01/probe.json

已有演示模型及其本次评估记录位于 trial1/。结果、限制和受影响的相邻词见同目录下的《注册实验.md》。三个演示文件仅在明确传入 --extra 时加载。例如

    python -B enroll/listen6.py --release release --audio ./另一段录音.wav --extra enroll/trial1/extra82597.pt --extra enroll/trial1/extra93063.pt --extra enroll/trial1/extra98279.pt --compare

## 邻词保留研究分支

guard6.py 用旧词录音作为额外训练载体，不属于日常单词注册的依赖。它把三份新权重存放到 guard/，仍可通过 listen6.py 加载。同一录音请只选一个版本。在同一条命令中同时加载 trial1 和 guard 同源权重会被拒绝。研究结论见《注册实验.md》。

如需在原授权研究环境重跑这一对照，可在 R06/ 下创建一个空的独立目录（如 enroll_repeat），复制此处的 Python 脚本和 trial1/ 到该目录，**保留现有 guard/ 不动**。从 R06/ 执行以下命令，第一条仅在 CPU 构建固定的训练和评估载体分组，第二条使用 GPU。脚本要求生成计划与此次封存的哈希完全一致。计划同时绑定试验一的三份原始增量文件，因此需使用随附的 trial1/。

    CUDA_VISIBLE_DEVICES='' python -B enroll_repeat/freeze6.py
    python -B enroll_repeat/guard6.py
