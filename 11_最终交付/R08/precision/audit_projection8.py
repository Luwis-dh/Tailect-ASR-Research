"""Directly verify the selected cases and the reported signs, independently of the summary."""
from summarize8 import load,sha

def audit_projection():
    src=load('projection.json')
    assert src['head_copy_bytes']==1187*2**20
    new={z['code']:z for z in src['cases']}
    old={z['code']:z for z in load('mechanism.json')['cases']}
    assert len(new)==len(old)==16 and new.keys()==old.keys()
    def pair(a,b):return str(int(a['term']))+str(int(b['term']))
    expected=['10 10 00 00','10 11 11 11','10 10 10 10','10 10 00 00',
              '01 01 01 01','10 11 11 11','01 01 01 01','01 01 11 11']
    for k,r in new.items():
        side='R07' if k[1] in '578' else 'V51'
        assert r['primary']==old[k]['primary']==side
        low=old[k][side]
        observed=' '.join([pair(low['single'],low['batch']),pair(low['single'],r['bf_fixed']),
               pair(r['hi_one'],r['hi_batch']),pair(r['hi_one'],r['hi_fixed'])])
        truth=expected[int(k[1])-1] if k.startswith('D') else ('11 11 11 11' if side=='R07' else '00 00 00 00')
        assert observed==truth,(k,observed)
        if k.startswith('C'):
            assert r['hi_comparison']['same_text']==(k!='C8')
            assert r['hi_fixed_comparison']['same_text'] and r['bf_fixed']['matches_legacy_single']
        else:
            assert r['hi_comparison']['same_text']==r['hi_fixed_comparison']['same_text']==(k not in {'D3','D5','D7'})
        if k in {'D1','D4'}:assert r['hi_one']['matches_legacy_batch'] and r['hi_batch']['matches_legacy_batch']
        if k in {'D2','D6'}:assert r['hi_one']['matches_legacy_single'] and r['hi_batch']['matches_legacy_single']
    def first(k,step):
        f=new[k]['hi_fixed_comparison']['first']
        assert f['step']==step-1
        return f['traces']
    a,b=first('D3',16)
    assert a['pair_final']>0>b['pair_final']
    a,b=first('D5',2)
    assert a['route']['target_pointer']<.285<b['route']['target_pointer']
    a,b=first('D7',3)
    assert a['route']['target_margin']<.05<b['route']['target_margin']
    assert all(new['D8'][k]['target_steps']==[21] for k in ('hi_one','hi_batch','hi_fixed'))
    assert not old['D8']['R07']['single']['target_steps']
    assert new['C8']['hi_comparison']['first']['step']==2
    assert not new['C8']['hi_one']['matches_legacy_single']
    assert new['C8']['hi_batch']['matches_legacy_batch']
    assert not new['C8']['hi_fixed']['matches_legacy_single']
    assert len(new)*4==64
    print('Independent intervention checks OK, 16 matched cases, 64 calls')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run Python without -O')
    audit_projection()
