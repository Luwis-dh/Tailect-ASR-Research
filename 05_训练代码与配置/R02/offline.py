"""Create a fully offline HTML reference and a SHA-256 file inventory."""
from pathlib import Path as P
import json,hashlib,html,datetime
root=P(__file__).resolve().parents[2]
def read(path):return json.loads((root/path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256((root/path).read_bytes()).hexdigest()
def h(s):return html.escape(str(s))
where='09_运行状态与恢复/'
when=datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %z')
D=read(where+'R02_ledger.json')
L=D['files']
assert D['release_files']==23369
m=read('11_最终交付/R02/MODEL.json')
source='/root/autodl-tmp/Tiantai_ASR_R02/'
work='/root/autodl-tmp/tt_asr_R01/'
for f,v in m['model'].items():assert L[source+'model/'+f][1]==v
for f in ['engine.py','policy.json','session.py','transcribe.py','test_cpu.py','MODEL.json','QWEN_LICENSE','requirements.lock','run.sh','README.md']:
 assert L[source+f][1]==sha('11_最终交付/R02/'+f)
assert sha(where+'R02_frozen.json')=='4ff98edf85ce5b162b7e02fc562443ef58ef44302fd785977b8919ea6891cbc1'
assert sha('06_实验记录/R02_acceptance_logs.tar.gz')=='dd346505d3369f00bc948920d2b38de4c255c62c2f6ee70398a6f85c1ecc26a2'
assert sha('04_数据分析/R02_split.tar.gz')=='04abc9cd74b9230f8818d30310897bea28484332a015b8f62e095e7bff2d464e'
inputs=read(where+'R02_inputs.json')
for scope in ('all','latency','post'):
 for name,r in ([('replay','replay'),('paired','paired')] if scope=='post' else [('summary','score/summary'),('guard','guard/summary'),('evidence','evidence')]):
  assert sha('07_评估报告/R02_'+scope+'_'+name+'.json')==inputs['runs/R02_'+scope+'/'+r+'.json'][1]
for run,step in [('J2',3600),('C1',480)]:
 for f in ('adapter.safetensors','state.pt','checksums.json'):
  assert L[work+f'runs/R02_{run}/checkpoints/step-{step:08d}/'+f][0]>0
S=read('07_评估报告/R02_all_summary.json')
G=read('07_评估报告/R02_all_guard.json')
train=read('06_实验记录/R02_training.json')
def curve(k):
 d=train['R02_'+k]['metrics']
 t={x['step']:x['val_loss'] for x in d if x.get('val_loss')}
 first,last=list(t.values())[0],list(t.values())[-1];v=min(t.values());top=max(t.values())
 u=[(15+410*step/max(t),118-(z-v)/(top-v)*92) for step,z in t.items()]
 points=' '.join(f'{x:.1f},{y:.1f}' for x,y in u)
 dots=''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4"><title>{step} 步 · {t[step]:.4f}</title></circle>' for (x,y),step in zip(u,t))
 return f'<article><h3>{k}　{max(t):,} 步</h3><b>{first:.3f} → {last:.3f}</b><svg viewBox="0 0 440 140" aria-label="验证损失"><path d="M15 26h410M15 72h410M15 118h410" stroke="#d9e5e3"/><polyline points="{points}" fill="none" stroke="#01756c" stroke-width="3"/>{dots}</svg><small>{len(t)} 次测量 · 峰值显存 {train["R02_"+k]["peak"]:,.0f} MiB</small></article>'
paths={k:v for k,v in L.items() if v[0]>=90000000 or k.endswith('SHA256SUMS') or '/checkpoints/' in k}
inventory=['# 远端持久化文件与取回', '', '生成于 '+when+'。交付目录为 '+source+' ，工作根为 '+work+' 。正式大文件保存在指定实例的数据盘。本轮未回传权重、训练状态、音频或私有逐条转录。','',
'**风险**　关机和释放是不同操作。实例释放、平台回收或存储到期可能导致远端文件永久丢失。本地摘要无法还原权重。未承诺保留期限，未执行释放、自动开机或付费备份。','',
'## 取回与复用','',
'在获得大文件取回要求且实例已可用时，先根据恢复记录在后台核验实例完整 ID、主机、端口和主机指纹。只连接用户指定地址。使用本机已配置的 prompt 认证，密码只通过当前用户受保护的进程内提示交互传入。不得用命令行、日志、环境明文或配置文件传递密码。','',
'1. 通过已核验的 SSH/SFTP 会话以二进制递归复制整个 '+source+' 到独立 Linux 目录，包含隐藏文件和 SHA256SUMS。验证清单自身摘要后在交付目录执行 `sha256sum -c --quiet SHA256SUMS`。也可只取 model、qwen_asr、根目录代码、版本清单、许可证和 FlashAttention wheel，另建环境。部分复制无法通过整包核验，应仅按清单校对已取文件。参照 README.md。','2. 恢复训练另取工作根下 runs/R02_J2 与 runs/R02_C1、runs/R02_audit、代码和训练输入。在授权环境内保留目录结构。至少保留两套最优 checkpoint 下的 adapter.safetensors、state.pt、checksums.json 和每阶段的 latest.json、best_proxy.json、config.json、C1 的 lineage.json。完整恢复还依赖原始基座、固定划分、训练代码及优化器状态。','3. 看板进程 6998 是本次实测 PID，重启后须重新核查。工作根下 board.py 只监听 127.0.0.1:6006，state 目录下的 phase.json、events.jsonl、device.jsonl 和 runs/R02_archive 存放状态。服务和隧道均在线时才可使用 http://127.0.0.1:6006/ 。端口占用、服务和本机制备命令见 09_运行状态与恢复/R02_现场.md。','',
'交付内容为 23,369 个文件、13,110,283,035 字节，不含校验清单本身。以下是大文件、恢复点与清单 SHA256。其余交付及日志见 09_运行状态与恢复/R02_ledger.json，私有审计与验收文件见 R02_inputs.json，原模型和语料清单分别见 04_数据分析/R02_hashes.json 与 R02_final.json。代码和非敏感小文件保存在本地。','',
'| 文件 | 字节 | SHA256 |','|---|---|---|']
for k,(n,d) in paths.items():inventory.append(f'| `{k}` | {n} | `{d}` |')
inventory+=['','## 既有输入文件','','| 原始输入 | SHA256 |','|---|---|']
for k,v in read('04_数据分析/R02_hashes.json').items():
 if k.endswith('.safetensors'):inventory.append('| `/root/autodl-tmp/'+k+'` | `'+v+'` |')
for k,v in read('04_数据分析/R02_final.json').items():
 if 'sha256'in v:inventory.append('| `/root/autodl-tmp/tiantai_ready_1214/'+k+'.jsonl` | `'+v['sha256']+'` |')
(root/'11_最终交付/R02_文件与取回.md').write_text('\n'.join(inventory)+'\n',encoding='utf-8')
out=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>天台话听译 · R02 归档</title>
<style>*{box-sizing:border-box}body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;background:#eff4f2;color:#172f37;margin:0 auto;max-width:1100px;padding:24px}header{background:#103645;color:#fff;border-radius:16px;padding:30px}header b{color:#80ead0}h1{line-height:1.35;font-size:clamp(23px,3.5vw,36px);margin:14px 0}h2{font-size:22px;margin:28px 0 10px}a{color:#006960;margin-right:14px}article,section{padding:18px 22px;background:white;border:1px solid #d9e3df;border-radius:14px;overflow:auto}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(265px,1fr));gap:14px}h3,p{margin:6px 0}article b{font-size:27px;color:#006960}small{opacity:.82}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}th,td{border-bottom:1px solid #e0e9e4;padding:9px}th:first-child,td:first-child{text-align:left}tr.hl{background:#e2f5ef}svg{width:100%;fill:#00796c}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}summary{cursor:pointer;font-weight:bold;color:#00675d}footer{margin:20px 0} @media print{article,table,header{break-inside:avoid}body{padding:0}}</style>
<header><b>天台话听译　 /　 R02　 ·　 离线归档</b><h1>保留 V5.1 为默认，R02 辅助复听</h1>
<p>6,247 段同批测试中，新版少删 78 字，多插入 250 字。两版各有两处疑似整句遗漏。复跑旧版极慢个例可见改善，新版仍有重复中止。</p><small>'''+when+'''　·　静态快照，不反映实例当前电源状态</small></header>
<h2>封存验收</h2><section><table><tr><th>系统</th><th>字错率</th><th>连续删 ≥6 字</th><th>否定漏失</th><th>数字漏失</th><th>异常终止</th><th>单条 P99</th></tr>''']
for label,q,t in [('V5.1',S['models']['v51'],1.617),('R02',S['models']['new'],2.693),('V5.1 加保护',G['models']['new'],2.724),('原始千问',S['models']['base'],1.663)]:
 c=q['overall']['counts']
 out.append('<tr'+(' class="hl"' if label=='R02' else '')+'><td>'+label+'</td>'+''.join('<td>'+str(x)+'</td>'for x in [f"{100*c['errors']/c['chars']:.2f}%",c['drop6'],c['neg_miss'],c['number_miss'],c['failed'],str(t)+' 秒'])+'</tr>')
out.append('''</table><p>长删除分母 5,184 条，否定 2,439 次，数字 1,661 次。字面自动筛查，未获母语者人工验收。108 段固定单条另测，不含加载。历史模型接触测试音频的范围不明。</p></section>
<h2>异常个例与交付复载</h2><main><article><h3>旧版触顶的两段</h3><b>14.14 → 0.28 秒</b><br><b>14.28 → 3.95 秒</b><p>按异常筛选的单条复跑。第二段新版标疑，另一段新版重复中止。</p></article><article><h3>33.18 秒自然长验证</h3><b>常驻 2.19 秒</b><p>命令行冷启 22.43 秒，含约 18 秒加载。两段完整处理，仍有可疑词。</p></article></main>
<h2>两阶段验证损失</h2><main>'''+curve('J2')+curve('C1')+'''</main>
<p>纵轴各自缩放。开发集 408 条跟踪损失，487 条生成复核。3,600 + 480 步训练耗时合计约 42.8 分钟，单张 RTX 4080 SUPER 32,760 MiB。</p>
<h2>交付与保存</h2><section><p>独立交付目录 <code>/root/autodl-tmp/Tiantai_ASR_R02</code> 已重新加载验证。23,369 个文件约 13.11 GB，未回传大文件。关机后在线面板不可用。释放实例或平台回收可能丢失远端内容。</p>
<details><summary>查看大文件清单、SHA256、取回及看板恢复方法</summary><pre>'''+h('\n'.join(inventory))+'''</pre></details></section>
<footer><a href="../07_评估报告/R02_验收报告.md">验收报告</a><a href="../03_子Agent研究成果/R02_独立终审.md">独立终审</a><a href="../11_最终交付/R02/README.md">部署</a><a href="../06_实验记录/R02_复现与恢复.md">复现</a><a href="../09_运行状态与恢复/R02_现场.md">恢复记录</a></footer></html>''')
dest=root/'08_可视化看板/R02_离线摘要.html'
dest.write_text(''.join(out),encoding='utf-8')
print('verified',len(paths),'artifacts',sha(dest))
