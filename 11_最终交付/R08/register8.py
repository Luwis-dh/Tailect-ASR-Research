"""Private one-record teacher. Called by the independent local R08 service."""
import base64,fcntl,json,sys
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'core'))
def main():
 from ear8 import Teacher,engine,valid,torch
 torch.set_num_threads(2)
 f,out,c=sys.argv[1:]
 def result(d):
  Path(out).write_text(json.dumps(d,ensure_ascii=False,allow_nan=False))
 try:
  w=base64.b64decode(c,validate=True).decode('utf8')
  if not valid(w):raise ValueError('请填写一至八个汉字、字母或数字')
  x=engine.read_audio(f)
  if not 3200<=len(x)<=160000 or engine.silence_or_noise(x):raise ValueError('需要 0.2 到 10 秒的清晰单词原声')
  from earside8 import attach
  teacher=Teacher()
  e=attach(teacher,teacher.teach(w,x),x)
  result(dict(entry=e))
 except ValueError as err:
  result(dict(rejected=str(err)))
  return 2
 return 0
if __name__=='__main__':
 with (R.parent/'R06/gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);sys.exit(main())
