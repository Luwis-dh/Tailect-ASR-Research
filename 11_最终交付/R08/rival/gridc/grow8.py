"""Offline vocabulary growth viewer. Standard-library only. Published values from aggregate audits."""
from seal8 import *
EXPECTED='6f38049f593e844f48472676f0051c8db4d711a3c8cc0b6fd70f81c39a485160'
PAGE=HERE.parent/'词库增长实验.html'
def data():
    assert sha(SMALL)==EXPECTED
    t,s=read()
    n=t['scale8'];e=t['expand8'];w=t['exposure8']
    assert n['code']==s['scale8.py'] and e['code']==s['expand8.py']
    assert t['prefix8']['source']==s['expand8.py'] and t['prefix8']['code']==s['prefix8.py']
    assert t['tail8']['seal']==s['tail-rule.json'] and t['tail-rule']['script']==s['tail8.py']
    assert t['polarity-rule']['script']==s['polarity8.py'] and t['polarity8']['rule']==s['polarity-rule.json']
    assert w['polarity']==s['polarity8.json'] and w['source']==s['exposure8.py']
    assert w['historical']['labels']['cross']['matched']==37
    assert w['historical']['labels']['both_not_matched']['n']==0
    assert (e['original']['events'],e['original']['nested'],e['original']['partial'])==(34,27,2)
    result={}
    for name in ('gridB','gridC'):
        curves={}
        for k in ('proxy','cold'):
            spec=n['sets'][k]
            u=spec[name]['growth']
            assert spec['literal_rows']==0 and spec['controlled_rows']==53901
            assert (u['empty'],u['targets'])==((420,201) if k=='proxy' else (200,84))
            assert u['steps']['16']['keep16']==u['steps']['16']['rebuild']
            assert u['dicts']==4*spec['words']
            def point(size):
                a=u['steps'][str(size)]
                assert a['exposures']==size*4*u['targets']
                def row(d):return dict(hit=d['all_hits'],alarm=d['empty_rows'],joint=d['first_hits'])
                return dict(size=size,first=a['first'],keep=row(a['keep16']),fresh=row(a['rebuild']))
            curves[k]=[point(i) for i in sorted(map(int,u['steps']))]
            rr=t['tail8']['sets'][name][k]['raw']
            last=curves[k][-1]
            assert abs(last['fresh']['hit']-rr['all']['hit']/u['targets'])<.000001
            assert abs(last['fresh']['alarm']-rr['empty']/u['empty'])<.000001
            assert abs(last['first']-rr['all']['first']/u['targets'])<.000001
        ref=e['systems'][name]
        assert sum(r['choices'] for r in ref['steps'].values())==1024
        assert ref['scores']==n['sets']['cold'][name]['prediction']
        def step(k):
            z=ref['steps'][str(k)]
            events=z['fixed']['additional']['events']
            assert events==5*k
            ratio=lambda v:None if not events else round(v/events,7)
            def row(a):
                z=a['additional']
                return dict(hit=ratio(z['hit']),joint=ratio(z['first_hit']),alarm=round(a['all_empty']/200,7),
                            before=a['original']['fp'],after=z['fp'])
            return dict(size=64+k,choices=z['choices'],first=ratio(z['fixed']['additional']['first']),
                        keep=row(z['fixed']),fresh=row(z['rebuild']))
        curves['factory']=[step(k) for k in range(11)]
        assert curves['factory'][-1]['fresh']['alarm']==curves['cold'][-1]['fresh']['alarm']
        result[name]=curves
    return result
def render():
    blob=json.dumps(data(),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    body=(HERE/'grow8.template.html').read_text('utf8')
    assert body.count('__DATA__')==body.count('__SEAL__')==1
    return body.replace('__DATA__',blob.replace('<',r'\u003c')).replace('__SEAL__',EXPECTED).encode('utf8')
def main():
    if not __debug__:raise SystemExit('Run without -O')
    raw=render()
    if sys.argv[1:]==['--build'] and not PAGE.exists():
        with PAGE.open('xb') as f:f.write(raw)
    assert raw==PAGE.read_bytes()
    if '--browser' in sys.argv:
        prev=json.loads((HERE/'grow8.check.json').read_text('utf8'))
        assert prev['archive']==EXPECTED and prev['page']==sha(PAGE)
        assert [z['width'] for z in prev['checks']]==[1300,390,320]
        assert all(z['states']==50 and z['network']==z['errors']==0 and z['keyboard'] for z in prev['checks'])
        print('PASS',len(prev['checks']),'screen sizes, 50 states each',prev['browser'])
    print('PASS',PAGE.name,sha(PAGE),len(raw))
if __name__=='__main__':main()
