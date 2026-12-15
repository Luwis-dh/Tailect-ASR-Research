"""Pre-freeze quarantine of a shared-quarter-second distractor. Keep all original files in a versioned directory."""
from group8 import *
import shutil
def clean():
    linked=rows(ROOT8/'wave8.private.jsonl')
    assert len(linked)==1 and linked[0]['n']==1
    removed=linked[0]['a']
    preserve=ROOT8/'before_signal_audit'
    preserve.mkdir(exist_ok=True,mode=0o700)
    files=['cut.inputs.jsonl','cut.gold.jsonl','cut.json','panels.json']
    for name in files:
        src=ROOT8/name;dst=preserve/name
        if not dst.exists():shutil.copy2(src,dst)
    assert sha(preserve/'cut.inputs.jsonl')=='1c988ea3874ad78e9e1835ed8fdd0bbb2e68dec3c7b391374232490abcc0ca25'
    assert sha(preserve/'cut.gold.jsonl')=='4a86f24ee6d752e98c6dd81a79dcd58df12fc56d5424aee91e440b56dc238678'
    g=rows(preserve/'cut.gold.jsonl');a=rows(preserve/'cut.inputs.jsonl')
    flagged=[z for z in g if z['origin']==removed]
    assert len(flagged)==1 and flagged[0]['cohort']=='shared_character' and not flagged[0]['positive'] and not flagged[0]['factory']
    assert not flagged[0]['other_panel_words'] and flagged[0]['target']
    idx=flagged[0]['id']
    kept=[v for v in g if v['id']!=idx];inputs=[v for v in a if v['id']!=idx]
    assert len(kept)==len(inputs)==569 and [z['id'] for z in kept]==[z['id'] for z in inputs]
    summary=json.load(open(preserve/'panels.json'));z=summary['cut']
    def replace(name,blob):
        path=ROOT8/name
        if path.read_bytes()!=blob:
            assert sha(path)==sha(preserve/name)
            temp=ROOT8/(name+'.screened')
            with temp.open('xb') as f:f.write(blob)
            os.replace(temp,path)
        return sha(path)
    def jl8(values):return ''.join(json.dumps(v,sort_keys=True,allow_nan=False,ensure_ascii=False)+'\n' for v in values).encode()
    def jd8(values):return (json.dumps(values,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=1)+'\n').encode()
    z['files']={k:replace(k,jl8(values)) for k,values in [('cut.gold.jsonl',kept),('cut.inputs.jsonl',inputs)]}
    z.update(n=len(kept),chars=sum(len(r['ref']) for r in kept),minutes=round(sum(r['sec'] for r in kept)/60,4),
             max_seconds=max(r['sec'] for r in kept),sources=Counter(r['source'] for r in kept),cohorts=Counter(r['cohort'] for r in kept),
             signals=Counter('known' if r['known'] else 'block' for r in kept),groups=len({r['group'] for r in kept if r['known']}),blocks=len({r['group'] for r in kept if not r['known']}),
             seen=sum(r['seen_learn'] for r in kept),novel=sum(r['novel_voice'] for r in kept),targetN=sum(bool(r['target']) for r in kept),quarantined=1)
    assert len({w for r in kept for w in r['positive']})==96
    replace('cut.json',jd8(z));replace('panels.json',jd8(summary))
    assert not {v['origin'] for v in kept}&{r['a'] for r in linked}
    details=dict(original={name:sha(preserve/name) for name in files},final={name:sha(ROOT8/name) for name in files},removed=1,
                 preflight_targets=2231,final_targets=2230,shared_anchors_retained=0,audit_reason='One 240ms anchor. No full signal identity claimed.')
    json8('quarantine.json',details)
    print('[SANITIZED]',z)
if __name__=='__main__':clean()
