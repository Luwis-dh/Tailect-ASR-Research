"""Compute the 2 by 2 comparison on identical R07 historical cases.
Each cell records term presence in the original focus model, never the
difference between two models. The old V51 vs R07 estimand is not redefined.
"""
from summarize8 import load,sha,emit,classify
from collections import Counter
def readout():
    v=load('projection.json');p=load('project_cpu.json');prev=load('mechanism.json')
    assert v['env']==prev['env']
    assert all(sha(k)==h for k,h in v['provenance'].items())
    assert v['provenance']==p['provenance']
    rows={i['code']:i for i in prev['cases']}
    assert len(v['cases'])==16 and {a['code'] for a in v['cases']}==set(rows)
    detail={};summary={}
    for now in v['cases']:
        assert now['provenance']==v['provenance']
        k=now['code'];old=rows[k]
        assert old['primary']==now['primary']
        model=now['primary'];r=old[model]
        a,b=r['single'],r['batch'];e=now['bf_fixed']
        hi=now['hi_one'];raw=now['hi_batch'];fixed=now['hi_fixed']
        d=now['effect_of_projection_on_fixed']
        assert d['position'] and d['voice']['same'] and d['decoder_input']['same'] and d['same_first_hidden']
        if model=='R07':
            assert all(d['side'][t]['same'] for t in ['speech','local','ct'])
        assert now['hi_fixed_comparison']['mel']['same']
        for ns in ('bf_fixed','hi_one','hi_batch','hi_fixed'):
            if now[ns]['matches_legacy_single']:assert now[ns]['term']==a['term']
            if now[ns]['matches_legacy_batch']:assert now[ns]['term']==b['term']
        pairs=[('bf_legacy',a,b,r['diff']),('bf_corrected',a,e,None),
               ('fp32_legacy',hi,raw,now['hi_comparison']),('fp32_corrected',hi,fixed,now['hi_fixed_comparison'])]
        drow=dict(focus=model,word=old['word'])
        for name,one,batch,delta in pairs:
            q=one['term'];s=batch['term']
            same=delta['same_text'] if delta is not None else e['matches_legacy_single']
            if same:assert q==s
            count=dict(n=1,single=int(q),batch=int(s),term_flip=int(q!=s),norm_flip=int(not same),
                       both_hit=int(q and s),both_miss=int(not q and not s),
                       added_single=int(q and not a['term']),lost_single=int(not q and a['term']),
                       added_batch=int(s and not b['term']),lost_batch=int(not s and b['term']))
            drow[name]=dict(pair=str(int(q))+str(int(s)),same_text=same)
            if delta is not None:
                drow[name].update(first_kind=classify(delta),first_step=delta.get('first',{}).get('step'))
            for source in (k[0],k[0]+'_'+model):
                summary.setdefault(source,{}).setdefault(name,Counter()).update(count)
        detail[k]=drow
    return dict(summary=summary,rows=detail,source=sha('projection.json'),legacy=sha('mechanism.json'))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run Python without -O')
    result=readout()
    for label in ['D','D_V51','D_R07','C','C_V51','C_R07']:
        print(label,'condition n one batch term_differences text_differences both_hit both_miss')
        for n,c in result['summary'][label].items():
            print(n,*(c[k] for k in ['n','single','batch','term_flip','norm_flip','both_hit','both_miss']))
    for k,r in sorted(result['rows'].items()):
        print(k,r['focus'],*(r[n]['pair'] for n in ['bf_legacy','bf_corrected','fp32_legacy','fp32_corrected']))
    emit('projection_summary.json',result)
