"""Offline audit only. Never opens data or model tensors."""
import pathlib,json,tarfile,hashlib
base=pathlib.Path(__file__).resolve().parents[2]
src=base/'06_实验记录'/'R03'
dst=base/'07_评估报告'/'R03'
index=json.loads((base/'09_运行状态与恢复'/'R03'/'作业索引_lock_listened.json').read_bytes())
p=src/index['archive']
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(p.read_bytes())==index['sha256']
out=['# R03 训练记录与恢复','',
'按归档内实际完成的 13 组主训练列出，未把组合压力、重试、单纯推理或额外诊断头计作一个新主模型。参数量是可训练张量的元素数，学习率等详见每组 config.json。验证正文损失仅用作保存检查点的代理，与最终是否保住意思分开判断。最佳步为训练程序按改善阈值保存的指针。表中训练时间取训练器最终累计值，含暂停恢复的作业按记录本身解释，不能据此计算计费时长。','',
'|组|父模型|可训练参数|计划中不同训练行|完成步|最佳步|最佳正文损失|终点正文损失|记录训练分钟|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
commands=[];ev={}
with tarfile.open(p,'r:gz') as t:
 info=json.load(t.extractfile('index.json'))
 def readfile(k):
    data=t.extractfile(k).read()
    assert sha(data)==info['files'][k]['sha256']
    return data
 for name,z in index['checkpoints'].items():
    root='runs/'+name+'/'
    cfg=json.loads(readfile(root+'config.json'))
    mm=[json.loads(x)for x in readfile(root+'metrics.jsonl').splitlines()]
    x=mm[-1];best=z['best']
    assert x['event']=='target_steps' and x['step']==z['latest']['step']==z['args']['steps']
    for q in [best,z['latest']]:
        assert q['verified_reload'] and q['hashes']==json.loads(readfile(root+q['path']+'/checksums.json'))
    d=cfg['data'];ev[name]=[dict(step=r['step'],val_body_loss=r['val_body_loss']) for r in mm if r.get('event')=='checkpoint_reloaded' and r.get('val_body_loss')!=None]
    out.append('|{}|{}|{:,}|{}|{}|{}|{:.5f}|{:.5f}|{:.1f}|'.format(name,d['parent'],z['params'],d['unique'],x['step'],best['step'],best['val_body_loss'],x['val_body_loss'],x['train_seconds']/60))
    commands.append('|{}|{}|{}|'.format(name,'<br>'.join('`'+v+'`'for v in z['executed']),'`'+z['continue']+'`'))
    if name=='R03_F1':
        assert d['parent']=='R02_C1' and d['unique']==125609 and d['val_rows']==408 and d['targets']==16
        f1=[root,d,x,best,cfg]
root,d,x,best,cfg=f1
out+=['','## F1 如何得到','',
'原始 Qwen3-ASR-1.7B → R02_J2 3600 步 → R02_C1 480 步 → R03_F1 4000 步。与 E4 共用初值、完整采样顺序、尾部处理和学习率计划，并在构建时核对。E4 提供实验配对配置，没有把它完成训练后的权重加载进来。主差别是声学塔末 8 层的 fc1、fc2 共 16 处改为全秩增量，系数 0.1。旧版 V5.1 未作训练起点。','',
'单卡微批 16，梯度累积 2，种子 37401，起始预热 140 步，峰值学习率 3.4e-5。每 800 步检查验证损失并保存。每轮 32 个输入，共 128000 个完整训练输入。单句与组合计数为 '+str(d['counts'])+'。有效输入时长含重复、变速和间隔，不能解释为新的录音小时数。验证名单 408 行是 dev1 子集。','',
'F1 训练作业记录从北京时间 03:43:25 到 04:30:01。配置、metrics.jsonl、schedule.json 和 checkpoints 子目录下各保存点 checksums.json 在本地归档；adapter.safetensors 和 state.pt 只在服务器。最佳和实际使用均为 4000 步。完整续训点在 `/root/autodl-tmp/tt_asr_R01/runs/R03_F1/checkpoints/step-00004000/`。','',
'|文件|SHA-256|','|---|---|']+['|'+k+'|`'+v+'`|'for k,v in best['hashes'].items()]+['|schedule.json|`'+d['schedule']+'`|',
'','## 在同一布局复现或恢复','',
'先核实目标与现有进程、作业锁和磁盘。下表是实跑的历史命令及中断时可用的续训形式。全部主训练已到各自目标步，续训命令不会自动提高目标。不要直接在完成的原目录上重复执行。需要从零复现实验时，在干净且具备相同路径、数据和前置产物的独立副本上，按阶段依赖运行。恢复则只对真实中断的一组加载已验签完整检查点，勿重复提交。E5、EP1 记录保留失败前后的入口。','',
'```bash','cd /root/autodl-tmp/tt_asr_R01','source env.sh','cat state/R03_F1train.rc','ls runs/R03_F1/checkpoints/step-00004000/','```','',
'|组|执行过的命令（按时间先后）|如有中断的恢复命令|','|---|---|---|',*commands,
'','本地归档为 `06_实验记录/R03/'+p.name+'`，SHA-256 为 `'+index['sha256']+'`。程序从中只读核验训练配置、完整训练日志数字和指针，未读取原音频或参考稿。另参见 09_运行状态与恢复/R03 中的阶段作业索引和正式流程。']
(dst/'训练与恢复.md').write_text('\n'.join(out)+'\n',encoding='utf8')
print('verified',len(commands),best['step'])
