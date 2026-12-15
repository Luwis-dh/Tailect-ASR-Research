"""R03 registered evaluation. One complete decode call is the durable resume unit."""
if not __debug__: raise RuntimeError('checks required')
import hashlib,os,time,json,tempfile
from pathlib import Path as P
import r3_split as sp
import r3_stream
ac=sp.ac
def once(path,data):
    assert not path.exists() and not path.is_symlink()
    fd,tmp=tempfile.mkstemp(prefix='.writing-',dir=path.parent)
    with os.fdopen(fd,'wb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.link(tmp,path)
    os.unlink(tmp)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def pack(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def unpack(p,auth,i,rows,mode):
    assert not p.is_symlink() and p.is_file()
    doc=json.loads(p.read_bytes())
    got=doc['outputs']
    assert doc['authorization']==auth and doc['first']==i and doc['sha']==sp.seal(got)
    assert got and len(got)<=len(rows)-i and (mode!='single' or len(got)==1)
    for y,x in zip(got,rows[i:i+len(got)],strict=True):
        assert all(y[k]==v for k,v in x.items()) and y['mode']==mode and type(y['hyp'])==str
        assert y['group_first']==rows[i]['id'] and y['group_size']==len(got)
    return got,doc['size']
def ordered(rows,mode):
    return rows if mode=='single' else sorted(rows,key=lambda x:x['sec'])
def prefix(path,rows,mode,auth):
    folder=path.parent/('shards_'+path.stem)
    assert not folder.is_symlink()
    folder.mkdir(mode=0o700,exist_ok=True)
    i=0;size=1 if mode=='single' else 40;allrows=[]
    for p in sorted(folder.glob('*.json')):
        assert p.name=='%06d.json'%i
        got,size=unpack(p,auth,i,rows,mode);allrows.extend(got);i+=len(got)
    if path.exists():
        assert i==len(rows) and not path.is_symlink() and list(map(json.loads,path.open()))==allrows
    return folder,allrows,size
def execute(model,rows,mode,path,auth):
    import torch
    rows=ordered(rows,mode)
    folder,saved,size=prefix(path,rows,mode,auth)
    i=len(saved)
    if i<len(rows):
        warm=next(x for x in sp.subset('dev1') if x['id']=='validation-4095')
        t=time.monotonic()
        w=ac.runbatch(model,[warm])
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        print('[WARM]',path.name,w[0]['status'],round(time.monotonic()-t,3),flush=True)
    t0=time.monotonic();last=-60;start=i
    while i<len(rows):
        n=1 if mode=='single' else min(size,40 if rows[i]['sec']<8 else 20 if rows[i]['sec']<16 else 10)
        block=rows[i:i+n];t=time.monotonic()
        try:
            results=ac.runbatch(model,block);torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            with (path.parent/'oom.jsonl').open('a') as f:
                print(json.dumps(dict(file=path.name,i=i,n=n,ts=time.time(),elapsed=time.monotonic()-t)),file=f)
            if n==1:raise
            torch.cuda.empty_cache();size=max(1,n//2);continue
        elapsed=time.monotonic()-t
        got=[]
        for r,pred in zip(block,results,strict=True):
            if isinstance(model,r3_stream.Engine):
                for v in pred['pieces']:v['trace_complete']=True
            got.append({**r,**pred,'mode':mode,'elapsed':elapsed if mode=='single' else None,
                'group_wall':elapsed,'group_size':len(block),'group_first':block[0]['id']})
        once(folder/('%06d.json'%i),pack(dict(authorization=auth,first=i,size=size,sha=sp.seal(got),outputs=got)))
        i+=len(block)
        if time.monotonic()-last>=15 or i==len(rows):
            last=time.monotonic()
            print('[DECODE]',path.name,i,len(rows),round(last-t0,2),'peak MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
            ac.write('state/progress.json',dict(run=path.parent.name,status='评估',ts=time.time(),step=i,total=len(rows),
                      issue=path.parent.name+' / '+path.name+' · 当前模型进度',eta=(last-t0)*(len(rows)-i)/(i-start)))
    folder,allrows,size=prefix(path,rows,mode,auth)
    assert len(allrows)==len(rows)
    if not path.exists():once(path,b''.join(pack(x)+b'\n'for x in allrows))
    sp.predicted(path,rows,mode)
def test():
    with tempfile.TemporaryDirectory(dir='runs') as tmp:
        path=P(tmp)/'demo.jsonl';rows=[dict(id=str(i),sec=i) for i in range(12)]
        folder,past,size=prefix(path,rows,'single','fake')
        assert not past and size==1
        for i,row in enumerate(rows):
            x=[dict(row,group_size=1,group_first=str(i),hyp='demo',mode='single',elapsed=.1)]
            p=folder/('%06d.json'%i);data=pack(dict(authorization='fake',first=i,size=1,sha=sp.seal(x),outputs=x))
            once(p,data)
            try:once(p,data)
            except AssertionError:pass
            else:raise ValueError('write twice')
            assert len(prefix(path,rows,'single','fake')[1])==i+1
        try:prefix(path,rows,'single','wrong')
        except AssertionError:pass
        else:raise ValueError('identity')
        print('[PASS] synthetic durable blocks, immutable writes, authorization')
if __name__=='__main__':test()
