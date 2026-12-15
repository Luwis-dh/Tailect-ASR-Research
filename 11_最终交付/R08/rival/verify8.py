"""R08 independent checks. Pure stdlib. Run on the authorized account with --audio for private files."""
from pathlib import Path
import hashlib,json,os,sys,zipfile
from bundle8 import check,hash8,HERE

REQUIRED={
    'evidence8.zip':'04a6c93a83b702fe41a1fcb105131ca69fe18a0785fe6c8721d33f04631dbcf7',
    'duration8.json':'e02bbd71bed1a23e418866030ceef4c907fc4b38efc3811f4cafa8631a5c6c0c',
    'cluster8.json':'e2554dbb2efca9a6cd3f800051ab4ada9263a3397be09b3ada56976d95ea19b9',
    'speaker8.json':'a332ac6e86182938ade6d4bc3a1bcf74552f2683333a84f4ca4b542497b7c19b',
    'grid8/traces8.json':'3da26808fc67b2c31d7d8356b413961d6c329acba635c6fb5f3729b3db23c354',
}
def load(name):
    return json.loads((HERE/name).read_bytes())
def sha(name):
    return hash8((HERE/name).read_bytes())
def run(private=False):
    if not __debug__:raise SystemExit('Run normally, without python -O.')
    for name,expect in REQUIRED.items():assert sha(name)==expect,name
    z=check();remote=z['signatures']
    for k,v in z['fit8']['layers'].items():assert v['sha256']==remote[f'map8_{k}.npz']
    for u in (z['scan8']['outputs'],z['driftstats8']['files'],z['textstats8']['files']):
        assert all(c==remote[n] for n,c in u.items())
    assert z['text8.lock']['script']==sha('text8.py')
    assert z['metrics8']['select']==remote['select8.json']
    assert z['detail8']['source']==remote['metrics8.json']
    assert z['swap8']['cache']==remote['isolates8.pt']
    assert z['cases8']['zip_sha256']==remote['cases8.private.zip']
    with zipfile.ZipFile(HERE/'evidence8.zip') as f:
        for name in f.namelist():
            if name.endswith('.rc'):
                assert int(f.read(name))==(127 if name=='fit8.rc' else 0),name
    print('Evidence checked. Remote hashes are records, not a fresh read of the server.')
    cluster=load('cluster8.json');duration=load('duration8.json')
    speaker=load('speaker8.json')
    assert speaker['script']==sha('speaker8.py') and speaker['source']==remote['fit8.json']
    assert sum(speaker['conditions'].values())==z['fit8']['pairing']['pairs']
    print('Post-hoc group audit',speaker['conditions'])
    assert cluster['analysis']==sha('cluster8.py') and cluster['scores']==remote['scan8.json']
    assert duration['script']==sha('duration8.py') and duration['isolates']==remote['isolates8.pt']
    methods=z['detail8']['methods']
    assert z['select8']['chosen']==z['detail8']['preselected']=='out_cca'
    for k in ('L8_pca','L8_cca','L16_pca','L16_cca','L22_cca','out_pca','out_cca','ctc_cca','mean_cca'):
        q=methods[k]['fresh']
        assert q['positive']==2034 and q['miss']==260
        print(k,'AP',q['AP'],'top-1',q['first'],'miss-first',q['miss_first'],'reverse',z['metrics8']['fresh'][k]['reverse']['AP'])
    q=methods['out_cca']
    for k in ('fresh','double'):
        print(k,'(dev target, new hits, new unsupported alerts)',[(b,v['new'],v['fp']) for b,v in sorted(q['operating'][k].items(),key=lambda x:int(x[0]))])
    for part,k in (('fresh','all'),('fresh','new_voice'),('fresh','non_magic'),('cold','all')):
        x=cluster[part][k]
        print(part,k,x['n'],'paired AP difference [point, low, high]',x['pooled']['gain'],x['miss_only']['gain'])
    assert z['metrics8']['diagnostic']['L16_cca']['pomelo'][1]['window']==[4.385,4.692]
    for donor in ('W10','Oil1','Pomelo1'):
        v=z['swap8']['layers']['out']['trim'][donor]['cases']
        print('Rank count',donor,[x['negative_higher'] for k,x in v.items() if k.startswith('Pomelo') and k!=donor])
        s=duration['layers']['out']
        trials=[i for k,r in s.items() if k.endswith('stretch') for i in r[donor]['dest'].values()]
        print('Equal-frame individual peak',donor,sum(i['matched'] for i in trials),'of',len(trials))
    q=z['driftstats8']['all']
    for name in ('V51','R07'):
        t=q[name]
        assert t['same_mode_replication']==25
        print('Factorial',name,t['pairs'])
    assert all(x['flip_inputs_identical'] and all(d['neq']==0 for k in ('repeat','reversed_others') for d in x[k].values()) for x in z['driftdemo8'].values())
    rows=z['textstats8']['comparisons']
    group=z['textaudit8']['eligible']
    assert group['n']==414 and group['unique_ids']==396
    for k in ('V51','V51_asr_joint_pmi','Qwen_asr_joint_pmi'):
        q=rows[k]['all']
        assert q['correct']==rows['V51']['all']['correct']+q['fix']-q['harm']
        assert sum(v['correct'] for key,v in rows[k].items() if key!='all')==q['correct']
        print(k,q['correct'],q['fix'],q['harm'])
    assert group['scores']['decoder_pmi']['ok']==rows['V51_asr_joint_pmi']['all']['correct']
    print('Trigram',group['scores']['trigram_pmi'])
    ui=load('listen8.check.json')
    assert len(ui['profiles'])==3 and all(v['short_finished']==v['trace_finished']==8 and v['requests']==v['errors']==0 and v['exported']==8 for v in ui['profiles'])
    if private:
        p=Path(os.environ['LOCALAPPDATA'])/'Tailect/R08/实测原声'
        for t in z['cases8']['items']:
            assert Path(t['file']).name==t['file'] and hash8((p/t['file']).read_bytes())==t['sha256']
        assert hash8((p/'近音听辨.html').read_bytes())==ui['page']
        print('Five private recordings and hearing page verified.')
    print('PASS')
if __name__=='__main__':run('--audio' in sys.argv)
