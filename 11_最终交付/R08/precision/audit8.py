"""Cross-check claims in the R08 historical discrepancy report. Standard library only."""
from summarize8 import load,sha

def audit():
    g=load('mechanism.json');m=load('mask.json');c=load('round_head.json');q=load('project_cpu.json')
    assert m['code']==sha('mask8.py') and m['source']==sha('cohort.json') and m['previous']==sha('mechanism.json')
    assert all(sha(fn)==digest for fn,digest in q['provenance'].items())
    assert q['code']=='D5' and q['primary']=='R07'
    assert len(m['cases'])==16 and all(not v[k]['expect_varlen'] for v in m['cases'].values() for k in ('one','copies'))
    assert all(v['mixed']['returns_mask'] for k,v in m['cases'].items() if k[0]=='D')
    rows={v['code']:v for v in g['cases']}
    assert set(m['cases'])==set(rows)
    assert [m['cases'][k]['mixed']['any_rows'] for k in ('D1','D4','D7','D8')]==[8,8,1,9]
    assert m['cases']['D7']['mixed']['sum_pad']==1
    assert [m['cases']['D'+str(i)]['mixed']['target_pad'] for i in range(1,9)]==[0,2,1,0,1,1,0,0]
    matrix={};chosen=[]
    for code,v in rows.items():
        r=v[v['primary']];cond=r['variants']
        z=cond['repeat']['diff']
        assert z['same_all_logits'] and z['same_tokens'] and z['voice']['same']
        copied=cond['copies_fixed']['diff']
        assert copied['position'] and copied['decoder_input']['same'] and copied['voice']['same']
        chosen.append(copied)
        if code[0]=='C':
            assert cond['copies_fixed']['score']['term']==r['single']['term']
            continue
        assert r['diff']==cond['same_shapes_new_peers']['diff']
        assert cond['same_shapes_new_peers']['score']['matches_batch']
        assert cond['batch_fixed_mel']['diff']['mel']['same'] and not cond['batch_fixed_mel']['diff']['voice']['same']
        assert cond['batch_fixed_encoder']['diff']['decoder_input']['same']
        if 'prefix_only' in cond:
            t=cond['prefix_only']['diff']
            assert t['voice']['same'] and t['position'] and t['decoder_input']['same']
        names=['copies','copies_fixed','batch_fixed_mel','batch_fixed_encoder','single_batch_encoder','prefix_only','batch_fixed_both','single_batch_both']
        matrix[code]=''.join(str(int(cond[k]['score']['term'])) if k in cond else '-' for k in names)
        f=r['diff']['first'];a,b=f['traces']
        if v['primary']=='V51':
            assert not f['before_same'] and sorted([a['top_gap'],b['top_gap']])==[0.,.125]
            assert (a['pair_linear64']*b['pair_linear64']<0)==(code=='D3')
        else:
            assert f['before_same']
            x,y=a['route'],b['route']
            assert not x['take'] and y['target_took'] and x['leading_word']==y['leading_word']==v['word']
            assert x['target_eligible'] and y['target_eligible'] and min(x['sep'],y['sep'])>.2
            assert x['margin']<=.05<y['margin']
            if code=='D5':
                assert x['target_pointer']<.285<y['target_pointer'] and x['target_score']==-4
            else:
                assert x['target_gap']-y['target_gap']==.125
                assert x['target_score']-y['target_gap']>.05 and y['target_score']-x['target_gap']<.05
    assert [matrix['D'+str(i)] for i in range(1,9)]==['11001---','101100--','000000--','00000---','00111111','101100--','10100-00','10100-00']
    assert sum(not x['prefill_layers'][0]['same'] for x in chosen)==13
    for x in chosen:
        if x['prefill_layers'][0]['same']:assert all(v['same'] for v in x['prefill_layers']) and not x['same_first_hidden']
    cases={v['code']:v for v in c['cases']}
    assert c['weight_exact_bf16']
    for k,row in cases.items():
        a=row['round_output']['compare']
        assert a['same_tokens']==(k not in {'D2','D3','D4','D6'})
        if not a['same_tokens']:
            assert a['traces'][0]['top_gap']>0 and a['traces'][1]['top_gap']==0
        if k in {'D2','D3','D6'}:
            assert row['baseline']['matches_legacy_gpu_single'] and row['round_output']['score']['matches_legacy_gpu_batch']
        assert row['round_input']['compare']['same_tokens']
    print('Independent mechanism claims OK',len(rows),'rows')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run Python without -O')
    audit()
