"""Enroll a short utterance once. No ASR decoding or display of private audio."""
from pathlib import Path
import json,torch,base64,sys,fcntl
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'auto'))
import engine
from fusion import Bridge
from parser7 import net
from lexicon7 import entry7,BASE
def main():
 torch.set_num_threads(2)
 try:
  w=base64.b64decode(sys.argv[3],validate=True).decode()
  x=engine.read_audio(sys.argv[1])
  e=engine.Engine(BASE/'model')
  z=dict(entry=entry7(e,net(Bridge,'ctc7.pt'),w,x))
 except ValueError as err:z=dict(rejected=str(err))
 Path(sys.argv[2]).write_text(json.dumps(z,ensure_ascii=False,allow_nan=False))
 return 2 if 'rejected' in z else 0
if __name__=='__main__':
 with (R.parent/'R06/gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);sys.exit(main())
