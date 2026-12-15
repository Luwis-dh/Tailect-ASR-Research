"""Final readout. Additionally ask whether an apparent gain just copies the wrong mapping.
Works on two or more aligned transcripts. Six named arms enable the strict conjunction."""
from score_gloss import *
import argparse
def wrong_arm(w,mode):
    if mode=='rival':return PAIR[w]
    seq=sorted(REV)
    if mode=='salt':seq.sort(key=lambda t:h('R08-fixed-swap8|'+t))
    assert mode in ('swap','salt')
    return REV[seq[(seq.index(TEACH[w])+1)%len(seq)]]
def skeptical(meta,gold,models,texts):
    arms=['empty','script','swap','salt','rival','normal']
    if not set(arms)<=set(models):return dict(ready=False,required=arms)
    ops,_=groups(gold,meta);evidence={};detail=[]
    misplaced={k:Counter() for k in ('swap','salt','rival')}
    fields=('positives/core','core/new_teacher_audio','core/unmatched_query_group',
             'time/core','time/all','positives/marry','positives/gloss','positives/form',
             'positives/already','screen/symptom','screen/surface')
    for group in fields:
        count=Counter();typed=defaultdict(set)
        for key in ops[group]:
            j,k,tag,w=key;g=gold[j]
            e=next(t for t in g[k] if t['tag']==tag and t['w']==w)
            yes=models['normal'][1][key];ctrl=[models[a][1][key] for a in arms[:-1]]
            first=ctrl[0]
            only=bool(yes['label_exact'] and not any(z['label_any'] for z in ctrl))
            fresh=not any(z['meaning_exact'] or z['meaning_local'] for z in ctrl)
            role={}
            for mode in ('swap','salt','rival'):
                wrong=wrong_arm(w,mode)
                assert wrong!=w
                x=body(texts[mode][j]['text'])
                exact,edge=anchors(g['ref'],x,w,e['a'],e['b'],[TEACH[wrong]])
                role[mode]=bool((exact or edge) and spelled(wrong,x))
            suspect=any(role.values())
            stringent=only and fresh and not suspect
            timed=bool(e['window'])
            flags=dict(label_only_normal=only,all_controls_miss_semantic_proxy=fresh,
                       existing_meaning_changed_style=bool(yes['label_exact'] and (first['meaning_local'] or first['meaning_exact'])),
                       swap_wrong_at_slot=role['swap'],salt_wrong_at_slot=role['salt'],rival_wrong_at_slot=role['rival'],
                       possible_copy=bool(yes['label_exact'] and suspect),
                       strict_candidate=stringent,timed=timed,
                       strict_with_timed_write=bool(stringent and timed and yes['located_written'] and yes['located_label']))
            for field,flag in flags.items():
                count[field]+=int(flag)
                if flag:typed[field].add(w)
            if group in ('positives/core','positives/marry','positives/gloss','positives/form','positives/already'):
                detail.append(dict(id=g['id'],tag=tag,group=group,word=w,flags=flags))
        evidence[group]=dict(n=len(ops[group]),**count,types={key:len(typed[key]) for key in count})
    return dict(ready=True,groups=evidence),detail
def judge(meta,gold,files,digests,detail):
    models={label:compute(gold,v) for label,v in files.items()}
    out,private=final_report(meta,gold,models,digests,detail)
    extra=skeptical(meta,gold,models,files)
    if isinstance(extra,tuple):
        out['skeptical'],diag=extra
        if detail:private['comparison_six']=diag
    else:out['skeptical']=extra
    return out,private
def verify():
    from test_gloss import textcontrol,control
    assert control()==json.load(open(P/'controls.json'))
    meta,gold=prepare()
    for mode in ('swap','salt','rival'):
        assert {wrong_arm(w,mode) for w in TEACH}==set(TEACH)
        assert all(wrong_arm(w,mode)!=w for w in TEACH)
    def fake(kind):return [textcontrol(kind,g) for g in gold]
    data={a:fake('empty_text') for a in ('empty','script','swap','salt','rival')}
    data['normal']=fake('oracle')
    checks={}
    def probe(inputs):
        out,d=judge(meta,gold,inputs,{k:'artificial' for k in inputs},True)
        json.dumps(out,allow_nan=False)
        if len(inputs)<6:return int(out['skeptical']['ready'])
        assert len(d['comparison_six'])==25
        core=out['skeptical']['groups']['positives/core']
        return [core[k] for k in ('strict_candidate','strict_with_timed_write','possible_copy','existing_meaning_changed_style')]
    checks['oracle_vs_empty']=probe(data)
    assert checks['oracle_vs_empty']==[12,8,0,0]
    checks['copy_wrong']=probe(dict(data,rival=fake('wrong')))
    assert checks['copy_wrong']==[0,0,12,0]
    checks['already_right']=probe(dict(data,empty=fake('reference')))
    assert checks['already_right']==[0,0,0,12]
    checks['minimal_two_ready']=probe(dict(empty=fake('reference'),normal=fake('oracle')))
    assert checks['minimal_two_ready']==0
    out=dict(synthetic=True,ordered_fields=['strict_candidate','strict_with_timed_write','possible_copy','existing_meaning_changed_style'],checks=checks)
    dump('counterfactual.json',out)
    print(json.dumps(out,sort_keys=True))
def execute():
    p=argparse.ArgumentParser()
    p.add_argument('methods',nargs='+');p.add_argument('--out',type=Path);p.add_argument('--private',type=Path)
    args=p.parse_intermixed_args()
    if args.methods==['verify']:
        assert args.out is None and args.private is None
        return verify()
    assert len(args.methods)>=2 and args.out is not None and not args.out.exists()
    if args.private:assert not args.private.exists() and args.private.resolve()!=args.out.resolve()
    for line in S.read_text().splitlines():
        digest,path=line.split('  ',1)
        assert sha(Path(path))==digest
    meta,gold=prepare();files={};digests={}
    for req in args.methods:
        name,file=req.split('=',1)
        assert re.fullmatch(r'[a-zA-Z0-9_.-]+',name) and name not in files and name!='comparison_six'
        files[name]=rows(Path(file));digests[name]=sha(Path(file))
    report,private=judge(meta,gold,files,digests,args.private is not None)
    report['seal']=sha(S)
    os.umask(0o077)
    for path,obj in ((args.out,report),(args.private,private)):
        if path is None:continue
        with path.open('x') as f:json.dump(obj,f,ensure_ascii=False,separators=(',',':'),allow_nan=False,sort_keys=True)
        print('[SCORED]',len(files),sha(path))
if __name__=='__main__':
    try:execute()
    except Exception as ex:fail(ex)

