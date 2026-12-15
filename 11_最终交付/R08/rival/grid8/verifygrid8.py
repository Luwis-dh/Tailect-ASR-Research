"""Portable aggregate checks. No access to the host, the audio or the test split is required."""
from archive8 import *
if not __debug__:raise SystemExit('Run without -O.')
assert sha8(ARCHIVE)=='ef25cb1fb45a65e5120d19382c1a1ae7cdbca972cc5d2904501f051d60518bd5'
s,m=check()
def g(x):return s['grid8/'+x+'.json']
def p(x):return s['pitch8/'+x+'.json']
print('Summaries and recorded signatures',len(s),len(m))
assert len(s)==44 and len(m)==150
assert g('proxyproof8')['positive']['word_in_training']==0
assert g('proxyproof8')['positive']['same_group']==0
assert g('proxyproof8')['counts']['both_new']==10
for label in ('gridA','gridB'):
    for part in ('proxy','old','cold','dev'):
        key='report.'+label+'.'+part+('.rev' if part=='proxy' else '')
        d=g(key)
        assert d['model']==m['grid8/'+label+'.pt']
        assert d['scores']==m['grid8/scores.'+label+'.'+part+'.npz']
        assert d['base']['source']==m['grid8/gridnet8.py']
        assert d['base']['encoder']==m['models/hearB.pt']
        assert d['base']['script']==m['grid8/gridtrain8.py']
        assert d['eval_code']==m['grid8/gridscore8.py']
        assert d['step']==4000
        z=d['methods']
        assert g('jury.'+label+'.patchA.'+part)['metrics']['grid']['all']==z['grid_ad']['all']
        print(label,part,'adjusted AP, first',[(k,z[k]['all']['ap'],z[k]['all']['hit1']) for k in ('patchA_ad','grid_ad')])
        if part!='proxy':continue
        for a in z.values():
            assert a['form1']['event']==195 and a['form0']['event']==6
            assert a['form1']['hit1']+a['form0']['hit1']==a['all']['hit1']
        assert z['grid_ad']['all']['ap']>=z['patchA_ad']['all']['ap']+.03
        assert z['grid_ad']['all']['hit1']>=z['patchA_ad']['all']['hit1']
    q=g('local.'+label)['methods'][label+'_raw']
    assert q['strata']['query_new']['n']==43 and q['strata']['both_new']['n']==10
    assert g('growth.'+label)['methods'][label]['112']['correct_first']==q['strata']['all']['hit1']
    print(label,'raw first, first+weak alignment',q['strata']['all']['hit1'],q['strata']['all']['both'])
    print(label,'fixed thresholds',[(k,v['hit'],v['fp']) for k,v in q['operating'].items()])
occ=g('occlude.gridA-gridB')
assert occ['eligible']+sum(occ['excluded'].values())==201
for k,v in occ['methods'].items():
    assert v['n']==occ['eligible'] and v['model']==m['grid8/'+k+'.pt']
    print('Original, muted target, muted control',k,v['first'],v['above'])
assert g('timing.gridA.cuda')['api']==m['grid8/gridapi8.py']
print('Grid GPU p50/95/99 ms',g('timing.gridA.cuda')['times']['single325x128']['ms'])
assert len(g('traces8')['cases'])==8 and g('traces8')['model']==m['grid8/gridB.pt']
for key in ('signal8','data8','pair8','context8','fit8','proxy8'):
    assert p(key).get('source',p(key).get('script')) in [v for k,v in m.items() if k.startswith('pitch8/') and k.endswith('.py')]
assert p('pair8')['data']==m['pitch8/data8.json']
assert p('proxy8')['base']==m['grid8/scores.gridB.proxy.npz']
assert p('proxy8')['scores']['base']==g('report.gridB.proxy.rev')['methods']['grid']['all']
print('Pitch',p('pair8')['out']['买卖']['matched']['tests']['shape'])
print('Pitch adjustment',p('proxy8')['query_groups']['comparison']['pitch']['ap_vs_reference'])
subfile=BASE/'subsample8.json'
assert sha8(subfile)=='ca506e7d0639f3e582b00b8fca147c52ada21225f942ca2faab0a6729834d508'
sub=json.loads(subfile.read_bytes())
assert sub['input']==m['pitch8/context8.json'] and sub['records']==m['pitch8/records8.npz']
assert sub['code']==sha8(BASE/'subsample8.py') and sub['draws']==199
for name,v in sub['labels'].items():
    prior=p('context8')['items'][name]
    assert v['speakers']==prior['groups'] and v['pairs']==prior['matched']
    for key,rep in v['results'].items():
        assert rep['original']==prior['withheld'][key]['hit'] and rep['max_drift']<.025
        assert abs(rep['strict']-rep['random_mean']-rep['strict_minus_random'])<.000002
    q=v['results']['shape']
    print('Pitch count-matched control',name,q['full'],q['random_mean'],q['strict'])
print('PASS')
