"""Verify the public precision bundle without access to the server or private data."""
import sys,ast
import summarize8 as s
def verify_files():
    lines=(s.BASE/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    names=set()
    for line in lines:
        digest,filename=line.split('  ',1)
        if filename in names or '/' in filename or '\\' in filename or not filename.endswith(('.json','.md','.py')):
            raise ValueError('Unrecognized manifest entry')
        names.add(filename)
        if s.sha(filename)!=digest:raise ValueError('SHA256 mismatch '+filename)
        if filename.endswith('.py'):ast.parse((s.BASE/filename).read_bytes())
    required={'cohort.json','frontend.json','edges.json','real_edges.json','endpoint.json','mechanism.json',
              'cpu_paths.json','round_head.json','cpu_summary.json','gpu_summary.json',
              'cohort8.py','frontend8.py','edges8.py','real_edges8.py','endpoint8.py','mechanism8.py',
              'cpu_paths8.py','round_head8.py','verify8.py','summarize8.py',
              '实验方案.md','精度补充设计.md','批量与单条差异.md'}
    required.update({'audit8.py','mask8.py','mask.json','projection8.py','project_cpu.json',
                     'projection_summary8.py','干预复查方案.md','复跑与检查.md'})
    required.update({'projection.json','projection_summary.json','audit_projection8.py','job_audit8.py','jobs.json'})
    if required!=names:raise ValueError('Manifest mismatch')
    print('SHA256 OK',len(names))
def rounding():
    a=s.load('cpu_paths.json');b=s.load('round_head.json')
    assert a['digest']==b['utility']==s.sha('cpu_paths8.py')
    assert b['digest']==s.sha('round_head8.py')
    assert a['probe']==b['probe']==s.sha('mechanism8.py')
    assert a['source']==b['source']==s.sha('cohort.json')
    assert set(a['cases'])=={'D1','D7'}
    for row in a['cases'].values():
        r=row['diff']
        assert r['same_tokens'] and r['same_text'] and not r['same_all_logits']
        assert r['decoder_input']['same'] and r['position'] and row['one']==row['copies_fixed']
        assert row['one']['matches_old_gpu_batch'] and not row['one']['matches_old_gpu_single']
    assert {row['code'] for row in b['cases']}=={'D'+str(i) for i in range(1,9)}
    print('CPU POSTPROJECTION rounding. Columns: token changes, normalized changes, term flips.')
    for mode in ['round_output','round_input','round_both']:
        n_tokens=n_text=n_words=0
        for row in b['cases']:
            assert row['sha']==b['digest']
            cmp=row[mode]['compare'];score=row[mode]['score']
            n_tokens+=not cmp['same_tokens']
            n_text+=not cmp['same_text']
            n_words+=score['term']!=row['baseline']['term']
            if not cmp['same_tokens']:
                a0,b0=cmp['traces']
                assert a0['pair_fp64_unrounded_state']==b0['pair_fp64_unrounded_state']
            if cmp['same_text']:assert score['term']==row['baseline']['term']
        print(mode,n_tokens,n_text,n_words)
def all_checks():
    if not __debug__:raise RuntimeError('Run Python without -O')
    verify_files()
    rows,agg=s.cpu()
    assert agg==s.load('cpu_summary.json')
    rounding()
    from audit8 import audit
    audit()
    from projection_summary8 import readout
    from audit_projection8 import audit_projection
    assert readout()==s.load('projection_summary.json')
    audit_projection()
    current=s.gpu(rows)
    assert current==s.load('gpu_summary.json')
    ledger=s.load('jobs.json')
    assert ledger['code']==s.sha('job_audit8.py')
    runs=ledger['jobs']
    for key,script,report,calls in [('precision1','mechanism8.py','mechanism.json',current['calls']),
                             ('precision2','projection8.py','projection.json',len(rows)*4)]:
        job=runs[key]
        assert job['exit']==0 and job['calls']==calls
        assert job['program_sha256']==s.sha(script) and job['result_sha256']==s.sha(report)
        assert job['including_queue_s']>=job['process_s']>0
    assert (runs['precision1']['peak_allocated_MiB'],runs['precision2']['peak_allocated_MiB'])==(6099,7212)
    assert (runs['precision1']['process_s'],runs['precision2']['process_s'])==(125.09,73.46)
    print('CPU and GPU aggregate checks OK',len(rows),'cases',sum(t['calls'] for t in runs.values()),'GPU generation calls')
if __name__=='__main__':all_checks()
