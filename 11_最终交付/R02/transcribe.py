"""Supervised one-shot command. Stdout contains only the requested transcript or JSON."""
import argparse, multiprocessing as mp, time, json, sys, os
from pathlib import Path

def worker(out,path):
    try:
        from engine import Engine
        asr=Engine()
        out.send(('loaded',))
        asr.transcribe(path,callback=lambda *v:out.send(v))
        out.send(('done',))
    except Exception as e:
        out.send(('error',type(e).__name__))
    finally:out.close()

def supervise(path,worker_fn=worker,load_limit=90,segment_limit=20,read_limit=45):
    ctx=mp.get_context('spawn')
    rx,tx=ctx.Pipe(duplex=False)
    task=ctx.Process(target=worker_fn,args=(tx,path),daemon=True)
    t=time.monotonic()
    task.start();tx.close()
    pieces=[];why=None;waiting=load_limit;active=None;loaded=None;total=None
    try:
        while True:
            if not rx.poll(waiting):
                why='timeout'
                break
            try:item=rx.recv()
            except EOFError:
                why='worker_exit'
                break
            if item[0]=='done':break
            if item[0]=='error':
                why=item[1]
                break
            if item[0]=='loaded':
                loaded=time.monotonic()-t;waiting=read_limit
            if item[0]=='begin':
                _,idx,total,a,b=item;active=(a,b);waiting=segment_limit
                print('片段 %d/%d   %.2f–%.2f s'%(idx+1,total,a,b),file=sys.stderr,flush=True)
            if item[0]=='result':
                pieces.append(item[1]);active=None;waiting=segment_limit
    finally:
        rx.close()
        if why is not None and task.is_alive():task.terminate()
        task.join(2)
        if task.is_alive():task.kill();task.join(1)
    if why:
        pieces.append(dict(status='timeout' if why=='timeout' else 'error',
                      start=active[0] if active else None,end=active[1] if active else None,
                      hyp='[听不清]（处理未完成，剩余音频未识别）'))
    complete=(not why and len(pieces)==total and all(r['status'] in ('ok','silent') for r in pieces))
    return dict(text='\n'.join(r['hyp'] for r in pieces),segments=pieces,complete=complete,unclear_segments=sum('[' in r['hyp'] for r in pieces),
        error=why,elapsed=round(time.monotonic()-t,4),load_seconds=round(loaded,4) if loaded else None)

def main():
    p=argparse.ArgumentParser(description='天台话音频转普通话。片段进度写入 stderr。')
    p.add_argument('audio',type=Path)
    p.add_argument('--json',action='store_true',help='含起止秒数、耗时与停止原因')
    a=p.parse_args()
    if not a.audio.is_file():p.error('音频文件不存在')
    result=supervise(str(a.audio.resolve()))
    print(json.dumps(result,ensure_ascii=False) if a.json else result['text'])
    if not result['complete']:
        print('识别未完整结束。'+str(result['error'] or '检查各段状态'),file=sys.stderr)
        return 2
    return 0
if __name__=='__main__':
    raise SystemExit(main())
