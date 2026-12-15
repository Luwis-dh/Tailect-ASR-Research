"""Reusable supervised local worker. stdin/stdout JSON lines, one request at a time, no network."""
import time,sys,multiprocessing as mp,json,os
from pathlib import Path
def serve(pipe):
    try:
        from engine import Engine
        engine=Engine()
        pipe.send(('ready',))
        while True:
            path=pipe.recv()
            if path is None:break
            try:
                engine.transcribe(path,callback=lambda *msg:pipe.send(msg))
                pipe.send(('done',))
            except Exception as exc:
                pipe.send(('error',type(exc).__name__))
                break
    except (EOFError,BrokenPipeError):pass
    except Exception as exc:
        pipe.send(('error',type(exc).__name__))
    finally:
        pipe.close()

class Session:
    """Parent holds only a supervisor and previously completed text."""
    def __init__(self):
        self.proc=None
        self.loaded=0
    def start(self):
        if self.proc and self.proc.is_alive():return
        self.close()
        ctx=mp.get_context('spawn');self.pipe,child=ctx.Pipe()
        self.proc=ctx.Process(target=serve,args=(child,),daemon=True)
        t=time.monotonic();self.proc.start();child.close()
        try:
            if not self.pipe.poll(90):raise TimeoutError('startup')
            msg=self.pipe.recv()
            if msg[0]!='ready':raise RuntimeError(msg[-1])
            self.loaded=time.monotonic()-t
        except Exception:
            self.close();raise
    def close(self):
        if self.proc:
            if self.proc.is_alive():
                try:self.pipe.send(None)
                except (BrokenPipeError,EOFError,OSError):pass
                self.proc.join(.5)
            if self.proc.is_alive():self.proc.terminate();self.proc.join(2)
            if self.proc.is_alive():self.proc.kill();self.proc.join(1)
            self.pipe.close();self.proc=None
    def __enter__(self):
        self.start();return self
    def __exit__(self,*args):self.close()
    def transcribe(self,path):
        p=Path(path).resolve(strict=True)
        if not p.is_file():raise ValueError('audio must be a local file')
        self.start()
        rows=[];t=time.monotonic();deadline=45;active=None;error=None;total=None
        try:
            self.pipe.send(str(p))
            while True:
                if not self.pipe.poll(deadline):raise TimeoutError('worker')
                msg=self.pipe.recv()
                if msg[0]=='begin':
                    _,i,total,a,b=msg;active=(a,b);deadline=20
                elif msg[0]=='result':
                    rows.append(msg[1]);active=None;deadline=20
                elif msg[0]=='done':break
                elif msg[0]=='error':
                    error=msg[1];break
        except (TimeoutError,EOFError,BrokenPipeError,OSError) as exc:
            error=type(exc).__name__
        if error:
            self.close()
            rows.append(dict(status='timeout' if error=='TimeoutError' else 'error',
                 start=active[0] if active else None,end=active[1] if active else None,
                 hyp='[听不清]（处理未完成，剩余音频未识别）'))
        return dict(text='\n'.join(r['hyp'] for r in rows),segments=rows,
            complete=not error and len(rows)==total and all(r['status'] in ('ok','silent') for r in rows),
            unclear_segments=sum('[' in r['hyp'] for r in rows),error=error,
            elapsed=round(time.monotonic()-t,4),load_seconds=round(self.loaded,4))
def main():
    with Session() as session:
        print('ready %.3f s'%session.loaded,file=sys.stderr,flush=True)
        for line in sys.stdin:
            try:
                x=json.loads(line);path=x['audio']
                if not isinstance(path,str):raise TypeError('audio')
                r=session.transcribe(path)
            except Exception as exc:
                r=dict(error=type(exc).__name__,complete=False,text='[听不清]')
            print(json.dumps(r,ensure_ascii=False),flush=True)
if __name__=='__main__':main()