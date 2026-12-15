"""Offline receipt and recovery index. No remote access, no training and no extraction."""
if not __debug__:raise RuntimeError('checks required')
import tarfile,hashlib,pathlib,json,sys,shlex,datetime,re
P=pathlib.Path
base=P(__file__).resolve().parents[2]
lab=base/'06_实验记录'/'R03';ops=base/'09_运行状态与恢复'/'R03'
def sha(x):return hashlib.sha256(x).hexdigest()
def iso(t):return datetime.datetime.fromtimestamp(t,datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def work(tag):
    assert re.fullmatch('[a-zA-Z0-9_]{1,32}',tag)
    pkg=lab/('R03_repro_'+tag+'.tar.gz')
    data={}
    with tarfile.open(pkg,'r:gz') as t:
        info=json.load(t.extractfile('index.json'))
        assert info['tag']==tag
        for k,v in info['files'].items():
            b=t.extractfile(k).read()
            assert sha(b)==v['sha256'],k
            if k.endswith('.json') and not k.endswith('/schedule.json'):data[k]=json.loads(b)
    scripts={};missing=[]
    for name,h in info['scripts'].items():
        assert P(name).name==name
        paths=[q/name for q in [base/'05_训练代码与配置'/'R03',base/'03_子Agent研究成果',base/'11_最终交付'/'R03',base/'08_可视化看板'/'R03']]
        same=next((p for p in paths if p.is_file() and sha(p.read_bytes())==h),None)
        if same:scripts[name]=str(same.relative_to(base))
        else:missing.append(name)
    stages=[]
    for k,v in data.items():
        if k.endswith('.receipt.json') and isinstance(v,dict) and 'stage'in v and 'cmd' in v['stage']:
            s=v['stage']
            stages.append(dict(job=s['job'],run=s['run'],command=shlex.join(s['cmd']),begin=iso(v['begin']),end=iso(v['end']),
                          exit=v['exit'],verified=v['verified'],log_hash=v['log_hash'],artifacts=v['artifacts']))
    stages.sort(key=lambda r:r['begin'])
    rec={}
    for k,v in data.items():
        if not k.endswith('/latest.json'):continue
        path=k.rsplit('/',1)[0];run=path.split('/')[-1]
        cfg=data[path+'/config.json'];a=cfg['args']
        parents=cfg['data']
        item=dict(latest=v,best=data[path+'/best_proxy.json'],args=a,root=path,parent=parents.get('parent'),
                 params=cfg.get('trainable'),schedule=parents.get('schedule'),
                 signatures={f:info['files'][path+'/'+f+'.json']['sha256'] for f in ['config','latest','best_proxy']})
        for p in [v,item['best']]:
            key=path+'/'+p['path']+'/checksums.json'
            assert p['verified_reload'] and data[key]==p['hashes'],key
        s=[q for q in stages if q['run']==run and q['command'].startswith('bash ')]
        commands=[q['command'] for q in s]
        item['executed']=commands
        if commands:
            cmd=commands[-1].split(' --pause-at')[0].split(' --resume')[0]
            if run=='R03_E5':cmd='bash r3_balresume.sh'
            item['continue']=cmd+' --resume latest'
        rec[run]=item
    obj=dict(archive=pkg.name,sha256=sha(pkg.read_bytes()),checked=len(info['files']),source_map=scripts,
        unchecked_local=missing,stages=stages,checkpoints=rec)
    out=ops/('作业索引_'+tag+'.json')
    text=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)
    if out.exists():assert out.read_text(encoding='utf8')==text
    else:out.write_text(text,encoding='utf8')
    print(json.dumps(dict(tag=tag,stages=len(stages),runs=len(rec),scripts=len(scripts),unresolved=missing,sha256=sha(out.read_bytes()))))
if __name__=='__main__':work(sys.argv[1])
