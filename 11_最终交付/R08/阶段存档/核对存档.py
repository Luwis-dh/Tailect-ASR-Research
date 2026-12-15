"""在本机离线运行。只读，不启动训练，不访问网络，不反序列化模型。"""
import argparse,hashlib,json,zipfile,shlex
from pathlib import Path
BASE=Path(__file__).resolve().parent
def check(launches=False):
 f=BASE/'pauseEvidence8.zip'
 with zipfile.ZipFile(f) as z:
  checks=json.loads(z.read('checksums.json'))
  assert set(checks)|{'checksums.json'}==set(z.namelist())
  for name,h in checks.items():
   b=z.read(name);assert hashlib.sha256(b).hexdigest()==h,name
   json.loads(b)
  pause=json.loads(z.read('logs/planned_break8.json'))
  cat=json.loads(z.read('logs/pauseCatalog8.json'))
  results=json.loads(z.read('logs/assign.focusA.json'))
 jobs={item['job']:item for item in cat['launches']}
 held=pause['waiting']
 assert len(jobs)==198 and len(held)==19
 assert {k for k,v in jobs.items() if v['rc']==143}==set(held)
 assert jobs['focusMain1']['rc']==0
 assert results['proxy']['models']['alias.-0.5']['all']['detected']==87
 print(f'汇总与凭据共 {len(checks)} 份，作业索引 {len(jobs)} 项，计划暂停 {len(held)} 项。')
 if launches:
  print('以下仅列出已暂停项当时的参数。需要重新核实缓存、路径、依赖与日志名。')
  for name,row in held.items():
   assert ' '.join(row['spec'])==jobs[name]['launch']
   print(name,shlex.join(row['spec']))
 root=BASE/'研究模型'
 d=json.loads((root/'SHA256.json').read_bytes())
 saved={p['path']:p['sha256'] for p in cat['weights']}
 assert len(d)==39
 for k,h in d.items():
  assert (root/k).resolve().is_relative_to(root.resolve())
  with (root/k).open('rb') as handle:assert hashlib.file_digest(handle,'sha256').hexdigest()==h,k
  assert saved[k]==h,k
 print('39 个研究模型文件均与实例作业结束时的 SHA-256 相同。')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--list',action='store_true',help='只列暂停项参数')
 check(p.parse_args().list)

