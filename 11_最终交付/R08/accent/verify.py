"""Standard library only. Validate aggregate identities and optional file hashes, with no audio access."""
import json,hashlib,math
from pathlib import Path
D=Path(__file__).resolve().parent
def check_sha():
    with (D/'manifest.sha256').open(encoding='utf8') as f:
        files=0
        for line in f:
            h,name=line.rstrip().split('  ',1)
            assert Path(name).name==name and not name.startswith('private_')
            assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h,name
            files+=1
    print('Verified SHA-256 files',files)

def read(k):
    return json.loads((D/(k+'.json')).read_text(encoding='utf8'))
def near(x,y):
    assert abs(x-y)<1.e-9,(x,y)

def check():
    check_sha()
    samples=read('sampling')
    assert samples['N']==samples['n_anchored']==40670
    assert samples['old_script_overlap']==0
    folds=[samples[str(i)] for i in range(3)]
    assert sum(v['n_quad'] for v in folds)==40234
    assert sum(v['n_quad_pair'] for v in folds)==1395
    print('Quadruples, source pairs, utterances',40234,1395,sum(v['n_quad_record'] for v in folds))
    for key,layer in read('geometry').items():
        assert len(layer)==4
        for g in layer:
            var=g['variance_ratio']
            for i in range(8):
                near(var['erase8'],var['equal'+str(i)])
    for layer,g in read('abx').items():
        m=g['content']['mean']
        near(g['content']['erase_minus_base'][0],m['erase8']-m['unchanged'])
        assert g['content']['n_pairs']==1395 and g['exact']['n_trial']==305
        print('Layer',layer,'content/source/conflict',
              [[round(100*g[k]['mean'][i],2) for i in ('unchanged','erase8')] for k in ('content','source','conflict_content')])
    head=read('heads_abx')
    assert head['crop_error']<1e-4
    for layer,g in head['abx'].items():
        assert g['content']['n_pairs']==1395
        print('Head',layer,'source',round(100*g['source']['mean']['unchanged'],2))
    original=read('retrieval')
    internal=read('heads_retrieval')
    sensitivity=read('sensitivity')
    assert sensitivity['proxy']['same_source_count']==0
    assert max(sensitivity['cold']['freq'])==29 and sum(sensitivity['cold']['freq'])==50
    for label in ('proxy','cold'):
        for name in ('gridB','unitjoined'):
            pre=original[label][name]
            post=internal[label][name]
            strata=sensitivity[label][name]
            assert pre['all']['unchanged']==post['all']['unchanged']
            for mode in ['unchanged','erase8','erase32','head2','head8']:
                table,method=(post,'erase'+mode[-1]) if mode.startswith('head') else (pre,mode)
                values=table['extra' if label=='cold' else 'all'][method]
                slices=['dominant','rest9'] if label=='cold' else ['double','other']
                for key in ('terms','events','hit1','hit5'):
                    assert sum(strata[k][mode][key] for k in slices)==values[key],(name,mode,key)
                for k in strata:
                    a=strata[k][mode]
                    assert a['hit1']-strata[k]['unchanged']['hit1']==a['gain1']-a['loss1']
            print(label,name,'AP',*[round(pre['all'][mode]['ap'],4) for mode in ('unchanged','erase8','erase32')])
    sample=read('accumulation')
    assert sum(sample['n_pair_by_fold'])==sample['n_pair']<=1395
    for layer,g in sample.items():
        if isinstance(g,dict):
            near(g['unchanged']['8']['accuracy']-g['unchanged']['1']['accuracy'],g['unchanged']['n8_minus_n1'][0])
    print('Aggregate validation passed')
if __name__=='__main__':
    check()
