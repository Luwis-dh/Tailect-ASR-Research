from compare6 import *
from finder6 import Finder
def run():
 start=time.time()
 x=read_audio(sys.argv[1]); y=read_audio(sys.argv[3])
 if not 0<len(x)<=16000*1800:raise ValueError('录音长度不在范围内')
 torch.set_num_threads(2)
 old=r3_stream.Engine(G/'model');new=Engine();f=Finder(new)
 key=f.support(y)
 f.start()
 try:out=compare(old,new,x)
 finally:f.end()
 out.update(query=f.locate(key,out['segments']),ref_calls=1,elapsed=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20)
 Path(sys.argv[2]).write_text(json.dumps(out,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':
 with (D/'gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);run()
