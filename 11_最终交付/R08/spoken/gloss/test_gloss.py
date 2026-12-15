"""Deterministic artificial transcripts. No predictions, model, audio or files of simulated ASR outputs."""
from score_gloss import *
assert sha(P/'score_gloss.py')=='5adf87e4505788a15d72fa81a301875485452d8d2f8dbeea173b0d2ae39034cc'
def textcontrol(mode,g):
    ref=g['ref'];t=ref
    v=dict(id=g['id'])
    if mode=='empty_text':t='';v['hits']=[]
    elif mode=='copy_all':t=''.join(TEACH.values());v['hits']=[]
    elif mode=='substitute':
        for w in sorted(TEACH,key=lambda w:(-len(w),w)):t=t.replace(w,TEACH[w])
    elif mode in ('oracle','shifted','wrong'):
        assert len(g['positives'])<=1
        v['hits']=[]
        for e in g['positives']:
            w=e['w'];a=e['a'];b=e['b']
            spoken=TEACH[PAIR[w]] if mode=='wrong' else TEACH[w]
            form='祖父祖母' if mode!='wrong' and w=='爷爷' and e['kind']=='form' else spoken
            t=ref[:a]+form+ref[b:]
            mark=dict(word=spoken,state='写入')
            if e['window']:
                mark.update(start=e['window'][0],end=e['window'][1])
                if mode=='shifted':mark.update(start=g['sec']+1.,end=g['sec']+2.)
            v['hits'].append(mark)
    else:assert mode=='reference'
    v.update(text=t);return v
def control():
    meta,g=prepare()
    names=['reference','empty_text','copy_all','substitute','oracle','shifted','wrong']
    artificial={k:[textcontrol(k,z) for z in g] for k in names}
    models={k:compute(g,v) for k,v in artificial.items()}
    arms={'empty':'reference','script':'copy_all','swap':'empty_text','salt':'empty_text','rival':'wrong','normal':'oracle'}
    samples={k:models[n] for k,n in arms.items()}
    first,_=final_report(meta,g,samples,{k:'artificial' for k in samples})
    assert first['contrast']['ready']
    v=first['contrast']['groups']['positives/core']
    assert v['normal_label']==12 and v['changed_style_only']==12 and v['kept_meaning_all_controls_absent']==0
    assert v['paired_wrong_label']==v['copied_both_mappings']==12
    assert first['contrast']['groups']['time/core']['unique_and_located']==8
    data,_=final_report(meta,g,models,{k:'artificial' for k in names})
    assert not data['contrast']['ready']
    brief={}
    for k,z in data['models'].items():
        groups=z['groups'];allq=z['zones']['all'];table=groups['positives/core']
        brief[k]=dict(core_12_exact_label=table['label_exact']['n'],core_12_meaning=table['meaning_exact']['n'],
                      core_12_any_label=table['label_any']['n'],positions_17=groups['time/all']['located_label']['n'],
                      invalid=allq['invalid_window'],foil_27=groups['negatives/all']['foil_ok']['n'],
                      conflicts_27=groups['negatives/all']['conflict']['n'],
                      unsupported_448=z['zones']['no_known_support']['unsupported_row'],
                      symptom_8=groups['screen/symptom']['label_exact']['n'],logging=allq['log_status'])
    assert brief['reference']['core_12_meaning']==12 and brief['reference']['foil_27']==27
    assert brief['reference']['core_12_exact_label']==brief['reference']['positions_17']==0
    assert brief['reference']['logging']=='missing' and brief['empty_text']['logging']=='empty_only'
    assert brief['copy_all']['core_12_exact_label']==0 and brief['copy_all']['unsupported_448']==448
    assert brief['empty_text']['foil_27']==0
    assert brief['oracle']['positions_17']==17 and brief['shifted']['positions_17']==0
    assert brief['shifted']['invalid']==17 and brief['wrong']['core_12_exact_label']==0
    assert brief['substitute']['core_12_exact_label']==11
    assert brief['substitute']['conflicts_27']==18
    bad=artificial['reference']
    rejected=0
    for invalid in (bad[:-1],bad+[bad[0]],bad[:-1]+[bad[0]],list(reversed(bad)),[dict(bad[0],hits=[dict(word='临时无效词',state='写入')])]+bad[1:]):
        try:compute(g,invalid)
        except (AssertionError,KeyError):rejected+=1;continue
        raise ValueError('invalid rows were accepted')
    assert rejected==5
    return dict(text_controls=brief,rejected=rejected,
                synthetic_contrast=first['contrast']['groups']['positives/core'],
                note='Artificial transcript controls only. No ASR model or predictions used.')
if __name__=='__main__':
    try:
        value=control()
        dump('controls.json',value)
        print(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False))
    except Exception as ex:fail(ex)

