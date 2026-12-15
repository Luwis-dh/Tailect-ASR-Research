from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parents[2]
D=R/'11_最终交付'/'R03'
L=R/'06_实验记录'/'R03'
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
inv=D/'R03_delivery_inventory.json'
assert sha(inv)=='aed0eae0ca1a9102afcbee7153815ab8f23cfd1504d9c2f9693b2947588564c5'
info=json.loads(inv.read_bytes())
assert info['verified'] and info['script']==sha(Path(__file__).with_name('r3_seal4.py'))
assert info['sha256sum_file']['sha256']==sha(D/'SHA256SUMS')
files={p:v for v,p in (s.split("  ",1)for s in (D/'SHA256SUMS').read_text('utf8').splitlines())}
assert len(files)==info['count']==23395
for k,v in info['heavy_or_entry'].items():assert files[k]==v['sha256']
for k,v in files.items():
 if '/' not in k and k!='.R03' or k.startswith('guard51/') and k.count('/')==1:
  j={'guard51/MODEL.json':'guard51_MODEL.json','MANUAL.md':'使用手册.md'}.get(k,k)
  p=D/j
  if not p.exists():p=D/p.name
  assert sha(p)==v,(p,k)
protected=info['protected']
assert len(protected)==153
states=sorted(k for k in protected if k.endswith('/state.pt'))
assert len(states)==18
for k in states:
 assert k.removesuffix('state.pt')+'adapter.safetensors' in protected
for n in ('BW01','ST01','Live','GC01','RG01','PW01','PW02','ED01','MA01','Pieces','PolarPool','PolarPair'):
 assert protected['runs/R03_'+n+'/summary.json']['sha256']==sha(L/(n+'.json')),n
extra=L/'Delay.json'
assert sha(extra)=='5823316751378fc4cbe11ed3022d52a4cb80241ac3a304210ef17a135649b8fe'
dep=D/'R03_dependencies.json'
assert sha(dep)=='7362d5b57703a6d6352a1f3108a4683497cfacb8c83c7f8de64c03c743393689'
x=json.loads(dep.read_bytes())
assert x['previous']==sha(inv) and len(x['files'])==62
for k in protected.keys() & x['files'].keys():assert x['files'][k]==protected[k]
for t in ['E0','E3','E4']:
 assert 'runs/R03_'+t+'/checkpoints/step-00000000/adapter.safetensors' in x['files']
l=['# R03 文件库存与恢复','',
'AutoDL 数据盘保留交付系统、续训状态和研究作业。本机保留实时试听、轻量档案和报告。**这份项目归档没有下载大权重，不能替代备份。** 实例当前按用户要求开机，可能继续计费。即便关机，释放实例、平台回收或存储到期也可能使数据不可恢复。未执行释放、休眠、重启或外传。','',
'## 对应目录','',
'- 独立运行包在 `'+info['delivery']+'`，普通文件 '+str(info['count'])+' 个，共 '+str(info['total_bytes'])+' 字节（不含校验表），另有 runtime/lib64 → lib 的相对链接。', 
'- 研究根在 `'+info['job']+'`，runs 下保留完整续训点，logs 和 state 保留作业记录。额外核实 '+str(len(protected))+' 项，合计 '+str(sum(v['bytes'] for v in protected.values()))+' 字节，含 '+str(len(states))+' 组训练状态和相应增量。', 
'- [交付清单](SHA256SUMS) 的 SHA-256 为 `'+sha(D/'SHA256SUMS')+'`。逐项包含权重、推理依赖、代码及说明。', 
'- [完整库存](R03_delivery_inventory.json) 的 SHA-256 为 `'+sha(inv)+'`。protected 以研究根为基准，heavy_or_entry 以交付目录为基准。Q47 在库存之外另附 [Delay.json](../../06_实验记录/R03/Delay.json)，SHA-256 为 `'+sha(extra)+'`。', 
'- [复现实验轻量包](../../06_实验记录/R03/R03_repro_delivery.tar.gz) 含 809 个受核文件。SHA-256 为 `'+sha(L/'R03_repro_delivery.tar.gz')+'`。[作业索引](../../09_运行状态与恢复/R03/作业索引_delivery.json) 解析 103 阶段、13 组训练和 201 份脚本。', 
'- 原始基座、历史模型、语料和 R02 研究状态仍在原位置。正式训练清单、行号、权重继承和恢复命令见[训练与恢复](../../07_评估报告/R03/训练与恢复.md)。原始资料、未入选旧点及私有评估缓存不在本次交付盘点范围内。','',
'## 训练恢复还需要什么','',
'另见[增补依赖清单](R03_dependencies.json)，SHA-256 为 `'+sha(dep)+'`。补核 62 项，与首份库存有交集，不将大小相加。相对路径从研究根算，基座与语料使用绝对路径。清单只含位置、长度和散列，不提供原文。','',
'F1 启动时会检查 E4 的第 0 步权重和 checksums.json。F0、F2 分别还需要 E0、E3 第 0 步。保留这些目录，并保留 R02_J2 第 3600 步、R02_C1 第 480 步、R03_E4check、R03_signal 及训练审计目录。需要原始基座和获准使用的原训练及验证音频，路径与硬链接勿改。仅回收 F1 终点和优化器状态无法满足完整恢复。脚本有绝对路径和主机检查，异机迁移训练尚未实测。清单不含音频文件本身，也不应以归档名义外传语料。','',
'## 取回和验证','',
'本轮只回传小文件。将来需要取回整包时，先核对 westc-28032 绑定、完整实例 ID 和两个绝对路径，并明确授权大文件传输。使用原 Windows 用户的安全 prompt 连接，勿复制凭据。可在数据盘之外已获授权、支持 Linux 权限和符号链接的挂载目录上执行下列示例。替换占位路径，先查可用空间。不要在当前数据盘创建第二份完整压缩包，核验时余量约 11.4 GiB。','',
'```bash','set -eu','umask 077','source_dir=/root/autodl-tmp/Tiantai_ASR_R03','backup=/path/to/authorized/separate/storage','test -d "$backup"','test "$(stat -c %d "$backup")" != "$(stat -c %d "$source_dir")"','df -h "$backup"','out=$(mktemp -d "$backup/tiantai.XXXXXXXX")','cp -a "$source_dir" "$out/"','cd "$out/Tiantai_ASR_R03"',"echo '"+sha(D/'SHA256SUMS')+"  SHA256SUMS' | sha256sum --check -",'sha256sum --check --quiet SHA256SUMS','test "$(readlink runtime/lib64)" = lib','```','',
'如目标是本机，先在有足够独立空间的受控存储保留 Linux 副本，按授权使用 SSH 文件传输取回保留权限与链接的 tar 文件，并在目标 Linux 文件系统解包复核。没有现成独立存储时，支持经核实 SSH 目标的流式归档传输也能避免远端再占整包容量。本次未做跨机传输或部署验证。恢复训练还要另取库存中 protected 对应的目录、所需父版、原基座和原始训练清单及声音。完整状态可以在可信环境内恢复，只有合并权重不能恢复优化器。','',
'## 主要大文件核验值','',
'下表从库存生成。前缀 app 和 job 依次表示交付目录与研究根。每个续训状态的同目录下另有对应的 adapter.safetensors 和 checksums.json。','',
'|位置|字节|SHA-256|','|---|---:|---|']
for prefix,dct in [('app',info['heavy_or_entry']),('job',protected),('依赖',{k:v for k,v in x['files'].items()if k not in protected})]:
 for k,v in sorted(dct.items()):
  if v['bytes']>=16*2**20 or k.endswith('state.pt'):
   l.append('|'+prefix+'/`'+k+'`|'+str(v['bytes'])+'|`'+v['sha256']+'`|')
(D/'库存与取回.md').write_text('\n'.join(l)+'\n',encoding='utf8')
print('archive checked',len(files),len(protected),len(states))