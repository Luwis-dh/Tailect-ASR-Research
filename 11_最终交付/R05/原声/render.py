"""Rebuild an offline listener in LOCALAPPDATA. This script never opens a remote connection."""
from pathlib import Path
import json,os,hashlib,wave,ast
D=Path(__file__).resolve().parent
F=Path(os.environ['LOCALAPPDATA'])/'Tailect/R05/盲辨'
def build():
 p=F/'bounds.json'
 assert hashlib.sha256(p.read_bytes()).hexdigest()=='c845998a9c62e2942f62da17ddfe84c6639a75c6dd3827b0cc5b9a115bfff648'
 data=json.loads(p.read_text())
 assert hashlib.sha256((F/'audition.wav').read_bytes()).hexdigest()==data['hash']
 cases=ast.literal_eval(next(z.value for z in ast.parse((D/'listen_pack.py').read_text('utf-8-sig')).body if isinstance(z,ast.Assign)))
 with wave.open(str(F/'audition.wav')) as w:
  seconds=w.getnframes()/w.getframerate()
  assert all(0<=a<b<=seconds for a,b in data['windows'].values())
 titles={'q01':'妻子','q02':'公公','q03':'婆婆','q04':'零钱'}
 matrix={z['id']:z for z in map(json.loads,(D/'speech.audit.jsonl').read_text().splitlines())}
 threshold=json.loads((D/'result.speech.json').read_text())['threshold']
 data['cases']=[]
 for q,n,start,end,note,hint in cases:
  key='M%03d'%n
  z=matrix[key];j=int(q[1:])-1
  left,right=data['windows'][key]
  lo,hi=z['loc'][j]
  a=lo/13-start;b=(hi+1)/13-start
  assert 0<=a<b<=right-left
  score=z['scores'][j]
  tag='报出' if score>=threshold else '未报'
  extra=' 该例音进入了本轮训练，仅作演示。' if j==2 else ''
  report=f'R05 声音检索在完整原句中{tag}“{titles[q]}”。最像的片段在本段 {a:.2f} 至 {b:.2f} 秒。分数 {score:.3f}，报出门限 {threshold:.3f}。这是音似判断，无法据此定译。{extra}'
  data['windows'][key+'_hit']=[left+a,left+b]
  data['cases'].append(dict(a=q,b=key,c=key+'_hit',title=titles[q],note=note,hint=hint,report=report))
 dest=F/'回听.html'
 dest.write_text((D/'blind.html.in').read_text('utf-8-sig').replace('@@PAYLOAD@@',json.dumps(data,ensure_ascii=False)),encoding='utf-8')
 print(dest)
 return dest
if __name__=='__main__':build()
