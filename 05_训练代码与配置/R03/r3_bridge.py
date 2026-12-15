"""Extra verification that the uncertainty inputs differ ONLY in the common seen flag."""
from pathlib import Path as P
import os,socket,hashlib,json
d=P('runs/R03_reg_lock')
def read(p):return json.loads(p.read_bytes())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def go():
    assert socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'and P.cwd()==P('/root/autodl-tmp/tt_asr_R01') and __debug__
    assert h(d/'report.json')=='22b66e6c571bcaf7d8aa38f9cac6a5da9fa55d6c4176f9dc0c5c7e0a9ceee84f'
    p=read(d/'report.json')
    for k,n in [('outputs','receipts'),('exposures','exposures'),('uncertainty','uncertainty/summary')]:assert h(d/(n+'.json'))==p[k]
    a=d/'audited';b=read(a/'binding.json')
    assert b['freeze']==p['freeze'] and b['lineage']==read(d/'exposures.json')['new']
    u=read(d/'uncertainty/summary.json')['binding'];r=read(d/'receipts.json')
    assert u['predictions_sha256']==b['files'] and set(b['files'])=={'new','v51','base','r02'}
    checks={};flags={}
    for key in b['files']:
        orig=d/(key+'_batch.jsonl');edited=a/orig.name
        assert h(orig)==b['raw'][key]==r[key+'_batch']['sha256'] and h(edited)==b['files'][key]
        common={};changes=0
        for x,y in zip(map(json.loads,orig.open()),map(json.loads,edited.open()),strict=True):
            i=x['id']
            assert i not in common and isinstance(y['seen'],bool)
            common[i]=y['seen'];changes+=int(x.get('seen')!=y['seen'])
            assert dict(x,seen=y['seen'])==y
        assert len(common)==4284 and sum(common.values())==b['lineage']['exposed']
        if flags:assert flags==common
        flags=common;checks[key]=changes
    assert hashlib.sha256(json.dumps(flags,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()==b['lineage']['flags_sha256']
    print('[BRIDGE]',len(flags),sum(flags.values()),checks,h(a/'binding.json'))
if __name__=='__main__':go()
