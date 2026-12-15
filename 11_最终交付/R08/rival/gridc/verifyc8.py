"""Portable verifier. Uses only the local archive and scripts. --page also checks private HTML."""
from carchive8 import *
import os
if not __debug__:raise SystemExit('Run without -O.')
def check_rotations(name,d):
    q=d['pomelo'];base=d['primary']['绿豆']['positive'];se=d['same_person']['衬衫']['positive']
    assert base['n']==3 and base['reference']['first']==base['substitution']['first']==1
    assert se['n']==2 and se['substitution']['first']==1 and se['substitution']['accepted']==.75
    assert d['primary']['柚子']['positive']['substitution']['first_and_center']==.25
    assert d['primary']['柚子']['positive']['substitution']['accepted']==0
    expected={'gridB':{'auto':(3,3,4),'Pomelo':(4,4,3)},'gridC':{'auto':(4,3,4),'Pomelo':(6,5,3)}}
    for source in ('auto','Pomelo'):
        table=[]
        for t in range(1,5):
            row=q[source+str(t)]['cases'];oil=row['Oil1']
            assert oil['relation']=='transfer'
            for i in range(1,5):
                x=row['Pomelo'+str(i)]
                if x['relation']=='transfer':table.append((x,oil))
        assert len(table)==6 and not any(x['above'] for x,oil in table)
        first=sum(x['rank']==1 for x,oil in table)
        accurate=sum(x['rank']==1 and x['at_target'] for x,oil in table)
        reverse=sum(oil['logit']>x['logit'] for x,oil in table)
        nearby=sum(oil['logit']>x['logit'] and x['at_target'] and oil['at_target'] for x,oil in table)
        assert (first,accurate,reverse)==expected[name][source] and nearby==2
        print(name,source,'first, with location, oil outranks fruit',first,accurate,reverse)
    totals=d['joint']
    for k in ('first','hit','fp','rate','ap'):
        assert abs(totals['substitution'][k]['mean']-totals['reference'][k]['mean']-totals['change'][k]['mean'])<.000002
    assert totals['change']['hit']['mean']>0 and totals['change']['fp']['mean']<0 and totals['change']['ap']['mean']<0

def main():
    assert sha(ZIP)=='dab7760e98307d9c5ede3f503d2a156129779fd3dd146172adb1b0c3c653c885'
    z,s=verify()
    assert s['donors.pt']=='5074e3c0376ffcb925a744e86f550812753cadadc2a27df50206d0722b12b46e'
    from seal8 import read as read_cpu
    from grow8 import EXPECTED,SMALL,render,PAGE
    assert sha(SMALL)==EXPECTED and render()==PAGE.read_bytes()
    cpu,stage=read_cpu()
    for k,v in cpu.items():assert z[k+'.json']==v
    for k,v in stage.items():assert s[k]==v,k
    def get(k):return z[k+'.json']
    def panel(n,p,mode='raw'):return get('checks.'+n+'.'+p)['methods'][mode]
    def model(n):return s['grid8/gridB.pt' if n=='gridB' else 'gridC.pt']
    print('Checked summaries, recorded hashes, archive',len(z),len(s),sha(ZIP))
    design=get('design8');mining=get('cpre8');plan=get('donors.plan')
    assert design['step']==2000 and design['batch']==128 and design['seed']==8139
    assert mining['script']==s['cpre8.py'] and mining['cache_sha']==s['confusers.pt']
    assert mining['rows']==55801 and mining['edges']==4331 and mining['first']==86506
    assert get('sampling')['plan']==s['design8.json']
    sample=get('sampling')['totals']
    assert sample['full']+sample['crop']==design['step']*design['batch']
    assert plan['code']==s['revoice8.py'] and plan['automatic']==54 and plan['manual_count']==5
    assert sum(q['cross_available'] for q in plan['source'].values())==42
    assert sum(q['cross_available'] for w,q in plan['source'].items() if len(w)==2)==7
    assert get('dtw8')['source']==s['dtw8.py']
    judge=get('verdict8')
    assert judge['script']==s['cjudge8.py'] and not judge['passed'] and all(judge['criteria'][k] for k in ('guard','proxy'))
    print('Decision criteria',judge['criteria'])
    scale=get('scale8')
    assert scale['code']==s['scale8.py'] and scale['calibration']==s['ceval8.py']
    assert all(scale['groups'][k]['rows']==1024 for k in ('original','same_learn','same_augment'))
    tail=get('tail8');rule=get('tail-rule')
    assert rule['script']==s['tail8.py'] and rule['groups']==s['scale8.json']
    assert s['tail-rule.json']==tail['seal']=='1422dbd015a88beeeaab03ce0514a29e5086880c9d079f0d8c1a4a6459519044'
    expansion=get('expand8');probe=get('prefix8')
    assert expansion['code']==probe['source']==s['expand8.py'] and probe['code']==s['prefix8.py']
    split=expansion['original']
    assert [split[k] for k in ('events','nested','partial','outside')]==[34,27,2,5]
    assert probe['origins']['rows']==27 and probe['origins']['people']==16
    pol=get('polarity8');co=get('exposure8')
    assert s['polarity-rule.json']==pol['rule']=='b11e9255ec277ba5e799a0b781bf35107e0245a4a84528a5aa823ec8e2ea3c19'
    assert get('polarity-rule')['script']==s['polarity8.py'] and co['source']==s['exposure8.py']
    assert co['polarity']==s['polarity8.json']
    lab=co['historical']['labels']
    assert [lab[k]['matched'] for k in ('positive','double','doublemiss','cross','empty')]==[44,9,2,37,0]
    assert lab['both_not_matched']['n']==lab['all']['text80']==lab['all']['pcm']==0
    assert lab['empty']['known']==179 and lab['cross']['n']==42
    for name in NAMES:
        for p in PARTS:
            d=get('checks.'+name+'.'+p)
            assert d['model']==model(name) and d['design']==s['design8.json']
            assert d['script']==s['ceval8.py'] and d['background']==1024
            assert d['scores']==s[('grid8/' if name=='gridB' else '')+f'scores.{name}.{p}.npz']
            a=panel(name,p)
            assert a['all']['hit1']==a['time']['all']['first']
            assert a['at_cut']['n']<=10
            if p=='cold':
                assert a['legacy']['double']['first']==judge['values'][name]['first']
                assert a['legacy']['double']['miss_first']==judge['values'][name]['miss_first']
            print(name,p,a['all']['ap'],a['all']['hit1'],a['time']['all']['hit'],a['time']['all']['fp'])
        donor=get('donor.'+name)
        assert donor['code']==s['redonor8.py'] and donor['registered']==s['donors.plan.json']
        assert donor['input']==s['donors.pt'] and donor['model']==model(name)
        assert len(donor['pomelo'])==10 and donor['joint']['draws']==128
        assert donor['joint']['schedule']=='4ca76b8e0c9082ee744c4223f980a60a2805c817dc433e90fd6253d3047cb4f8'
        changes=[]
        for word,d in donor['primary'].items():
            expected=plan['source'][word]['cross_available']
            assert d['positive']['n']==expected
            if expected and len(word)==2:changes.append(d['positive']['change']['first'])
        assert len(changes)==2 and abs(sum(changes)/2-donor['mean_double'])<.000002
        assert bool(min(changes)>0 and sum(changes)/2>.10)==donor['passed']
        print(name,'word rotation',changes,donor['passed'])
        check_rotations(name,donor)
        wave=get('wave.'+name)
        assert wave['features']==s['demonstrations.pt'] and wave['code']==s['cwscore8.py']
        assert wave['speech']['script']==s['cwaves8.py'] and wave['model']==model(name)
        assert get('stress.'+name)['script']==s['cstress8.py']
        assert get('shortcut.'+name)['source']==s['ctccheck8.py']
        assert get('cohort.'+name)['script']==s['cohort8.py']
        for p in ('proxy','cold'):
            control=panel(name,p)
            record=wave['sets'][p]
            assert record['tests']['cached']['all']==control['all']
            assert record['tests']['original']['transition']['top_swaps']==0
            assert get('stress.'+name)['panels'][p]['tests']['core']['stats']==control['all']
            assert get('cohort.'+name)['results'][p]['versions']['raw']['all']==control['all']
            assert get('shortcut.'+name)['checks'][p]['grid']['events']==control['all']['event']
            table=scale['sets'][p]
            assert table['literal_rows']==0 and table['controlled_rows']==53901
            columns=table['words']
            assert table[name]['prediction']==get('checks.'+name+'.'+p)['scores']
            growth=table[name]['growth'];sweep=growth['steps']
            assert growth['targets']==control['all']['event'] and growth['dicts']==4*columns
            assert all(t['exposures']==4*int(k)*growth['targets'] for k,t in sweep.items())
            assert sweep['16']['keep16']==sweep['16']['rebuild']
            r=table[name]['recalibration']['original'];last=sweep[str(columns)]
            assert r['threshold']==control['at_cut']['threshold']
            assert r['hit']==control['time']['all']['hit'] and r['fp']==control['time']['all']['fp']
            assert r['empty']==control['time']['all']['fp_empty']
            assert abs(last['rebuild']['empty_rows']-r['empty']/growth['empty'])<.000001
            assert abs(last['rebuild']['all_hits']-r['hit']/growth['targets'])<.000001
            branch=tail['sets'][name][p];w=branch['raw']
            assert branch['joint']['growth']['permutations']==growth['permutations']
            assert w['empty']==r['empty'] and w['all']['hit']==r['hit']
            assert tail['verdict'][name]['passed']==all(tail['verdict'][name]['gates'].values())
            if p=='cold':
                sector=expansion['systems'][name]
                pair=probe['systems'][name]
                combined=pol['systems'][name]
                assert combined['all']['negative']['first']==pair['nested']['negative_first']
                assert combined['all']['balanced']==co['contrast'][name]['raw']['all']['balanced']
                assert combined['guard']['balanced']==co['contrast'][name]['raw']['guarded']['balanced']
                assert sector['scores']==pair['scores']==get('checks.'+name+'.cold')['scores']
                assert pair['collision']['count']==sector['new_wins_lost']
                assert sum(x['choices'] for x in sector['steps'].values())==1024
                full=sector['steps']['10']['rebuild']
                assert full['all_empty']==w['empty']
                for a,b in (('original','original64'),('additional','added10')):
                    for col in ('first','hit','fp','empty'):assert full[a][col]==w[b][col]
                for k in ('raw','duration','word','joint'):
                    u=branch[k]
                    assert u['eligible']['pos']==50 and u['double']['pos']==15
                    assert all(u['original64'][j]+u['added10'][j]==u['all'][j] for j in ('pos','first','hit','fp'))
            print(name,p,'wave',[(k,record['tests'][k]['all']['ap']) for k in ('original','core','natural120','zero120','zero1500')])
    if '--page' in sys.argv:
        doc=json.loads((HERE/'switch8.check.json').read_text('utf8'))
        private=Path(os.environ['LOCALAPPDATA'])/'Tailect/R08/实测原声/换示范实验.html'
        assert sha(private)==doc['hash']=='e39c54142d922589e68a8055ee8b68b8f5c5cfcf3d6c51b11f0f86de6a04686d'
        assert [z['width'] for z in doc['checks']]==[1300,390,320]
        for r in doc['checks']:
            assert r['cells']==100 and r['network']==0 and r['errors']==0 and r['dual']>=1 and r['escaped']
            assert r['triple']==3 and r['stop'] and r['teacher']==1 and r['manual']==1
        assert sum(r['dual'] for r in doc['checks'])==13
        print('Offline playback report checked',sha(private))
    print('PASS')
if __name__=='__main__':main()
