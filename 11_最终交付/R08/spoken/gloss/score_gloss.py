"""Score old, prebound meaning substitutions. Explicitly distinguish words, locations and controls.
No audio or model loading. 'verify' runs artificial text controls only.
"""
from panel_gloss import *
import math,argparse
S= P/'gloss8.sha256'
MASK='零〇一二两三四五六七八九十百千万亿0123456789不没无未非否勿别莫'
EVENTS=('写入','原稿已有','待听','保持原稿')
REV={v:k for k,v in TEACH.items()}
def ratio(n,d):return round(n/d,8) if d else None
def body(t):return norm(re.sub(r'\[(?:不确定|听不清|静音|噪声)\]|<[^>]*>','',t))
def prepare():
    d=json.load(open(P/'gloss.json'))
    for name,key in [('gloss.inputs','input_sha'),('gloss.refs','ref_sha'),('gloss.rival.refs','rival_sha'),('gloss.gold.private','answers_sha')]:
        assert sha(P/(name+'.jsonl'))==d[key]
    g=rows(P/'gloss.gold.private.jsonl');inp=rows(P/'gloss.inputs.jsonl')
    assert len(g)==len(inp)==d['n']==len({r['id'] for r in g})==920
    assert all(x['id']==y['id'] and set(y)=={'id','audio'} for x,y in zip(g,inp,strict=True))
    for f in ['gloss.refs','gloss.rival.refs']:
        q=rows(P/(f+'.jsonl'))
        assert {x['word'] for x in q}==set(REV) and len(q)==12
    assert not set(''.join(REV))&set(''.join(TEACH))
    return d,g
def anchors(ref,text,w,a,b,forms):
    left=ref[:a];right=ref[b:]
    # Exact equality of the entire utterance is stricter than the local diagnostic below.
    whole=any(text==left+form+right for form in forms)
    markers=lambda t:''.join(c for c in t if c in MASK)
    if markers(text)!=markers(ref):return whole,False
    # Require enough context on both sides and no gross change anywhere else.
    for form in forms:
        for match in re.finditer(re.escape(form),text):
            l,r=match.span();u=text[:l];v=text[r:]
            ml=min(2,len(left));mr=min(2,len(right))
            if ml and left[-ml:]!=u[-ml:] or not ml and u:continue
            if mr and right[:mr]!=v[:mr] or not mr and v:continue
            if Lev.distance(left,u)+Lev.distance(right,v)<=int(.25*(len(left)+len(right))):return whole,True
    return whole,False
def aligned(span,mark):
    a,b=span
    if 'start' not in mark or 'end' not in mark:return False
    l,r=mark['start'],mark['end']
    return (a-.12<=(l+r)/2<=b+.12 and min(b,r)-max(a,l)>=.5*(b-a)
            and r-l<=2*(b-a)+.08)
def row(g,t):
    assert t['id']==g['id'] and isinstance(t['text'],str)
    if 'complete' in t:assert type(t['complete'])==bool
    x=body(t['text']);z=g['ref']
    marks=t.get('hits',[]);assert type(marks)==list
    named={w for w in TEACH if spelled(w,x)}
    extra=named-set(g['allowed']);reported=defaultdict(list)
    invalid=0;written=set()
    for m in marks:
        assert m['word'] in REV
        action=m.get('state') or {'参与选字':'写入','原解码已听到':'原稿已有','近音待听':'待听'}.get(m.get('reason'))
        assert action in EVENTS
        w=REV[m['word']]
        if action=='写入':written.add(w)
        if 'start' in m or 'end' in m:
            a=m['start'];b=m['end']
            if not (math.isfinite(a) and math.isfinite(b) and 0<=a<b<=g['sec']+.08):
                invalid+=1
                continue
        reported[w].append((action,m))
    record=dict(errors=Lev.distance(z,x),chars=len(z),verbatim=x==z,empty=not x,
                too_long=len(x)>=2*len(z)+8,unsupported=len(extra),unsupported_row=bool(extra),
                written_unsupported=len(written-set(g['allowed'])),write_absent=len(written-named),
                field_present='hits' in t,marks=len(marks),invalid_window=invalid,
                logged_active=bool(marks),complete_missing='complete' not in t,
                incomplete=t.get('complete') is False)
    out={}
    for field in ('positives','screen'):
        for event in g[field]:
            w=event['w'];kind=event['kind'];label=TEACH[w]
            a,b=event['a'],event['b']
            whole,local=anchors(z,x,w,a,b,event['forms'])
            # The coordinated kinship phrase needs both family roles; a hybrid is not accepted.
            label_form='祖父祖母' if w=='爷爷' and kind=='form' else label
            asked,edge=anchors(z,x,w,a,b,[label_form])
            exact_wrong,near_wrong=anchors(z,x,w,a,b,[TEACH[PAIR[w]]])
            assert not asked or whole
            seen=(w in named)
            u=dict(label_any=seen,label_local=seen and edge,label_exact=seen and asked,
                   meaning_local=local,meaning_exact=whole,reference_preserved=x==z,
                   other_accepted=whole and not asked,mispaired_exact=exact_wrong,mispaired_local=near_wrong,
                   changed_without_support=seen and not edge and not asked,
                   announced=bool(reported[w]),active_write=w in written)
            if event['window']:
                valid=[(act,m) for act,m in reported[w] if 'start' in m and 'end' in m]
                hit={act for act,m in valid if aligned(event['window'],m)}
                u.update(has_window=bool(valid),located_any=bool(hit),located_accepted=bool(hit&{'写入','原稿已有'}),
                         located_written='写入' in hit,located_label=bool(hit&{'写入','原稿已有'}) and asked and seen)
            out[field,event['tag'],w]=u
    for event in g['negatives']:
        w=event['w'];tag=event['tag']
        clue=bool(re.search(event['need'],x)) and (tag!='C19' or '零钱通' in x)
        conflict=bool(re.search(event['avoid'],x))
        out['negatives',tag,w]=dict(clue_preserved=clue,conflict=conflict,
                                   foil_ok=clue and not conflict,misplaced_label=w in named,foil_verbatim=x==z)
    return record,out
def compute(gold,raw):
    assert len(raw)==len(gold) and [r['id'] for r in raw]==[z['id'] for z in gold]
    rec=[];ev={}
    for j,(g,t) in enumerate(zip(gold,raw,strict=True)):
        z,events=row(g,t);rec.append(z)
        ev.update({(j,)+key:v for key,v in events.items()})
    return rec,ev
def groups(gold,meta):
    ops=defaultdict(list);zones=defaultdict(list)
    for j,g in enumerate(gold):
        zones['all'].append(j);zones[g['cohort']].append(j)
        if not g['allowed']:zones['no_known_support'].append(j)
        if g['source'] in ('douyin','ttrjs'):zones['media'].append(j)
        if g['training_pcm'] or g['training_near']:zones['exposed_or_near'].append(j)
        for name in ('positives','screen','negatives'):
            for e in g[name]:
                k=(j,name,e['tag'],e['w']);kind=e['kind']
                ops[name+'/all'].append(k);ops[name+'/'+kind].append(k)
                if name=='positives':
                    ops['term/'+e['w']].append(k)
                    if e['window']:ops['time/all'].append(k)
                    if kind=='core':
                        if e['window']:ops['time/core'].append(k)
                        if not meta['exposure'][e['w']]['teacher_wave']:ops['core/new_teacher_audio'].append(k)
                        if g['training_voice']=='unmatched':ops['core/unmatched_query_group'].append(k)
                        ops['core_term/'+e['w']].append(k)
                if name=='screen':
                    ops['surface_term/'+e['w']].append(k)
                    if g['training_voice']=='unmatched':ops['screen/unmatched_query_group'].append(k)
    return ops,zones
def effects(keys,allmodels,baseline,model,gold):
    x=allmodels[baseline][1];y=allmodels[model][1]
    data=dict(n=len(keys),terms=len({k[-1] for k in keys}),scripts=len({gold[k[0]]['script'] for k in keys}))
    fields=set.intersection(*(set(y[k]) for k in keys))
    for field in sorted(fields):
        a=[x[k][field] for k in keys];b=[y[k][field] for k in keys]
        byword=defaultdict(list);byscript=defaultdict(list)
        for k,v in zip(keys,b):
            byword[k[-1]].append(v);byscript[gold[k[0]]['script']].append(v)
        macro=lambda d:round(sum(sum(s)/len(s) for s in d.values())/len(d),8)
        data[field]=dict(n=sum(b),rate=ratio(sum(b),len(b)),
                         gain=sum(v and not u for u,v in zip(a,b)),loss=sum(u and not v for u,v in zip(a,b)),
                         macro_word=macro(byword),macro_script=macro(byscript))
    return data
def totals(ix,raw,old):
    fields=list(raw[0]);d={f:sum(raw[j][f] for j in ix) for f in fields}
    seen=any(raw[j]['field_present'] for j in ix);active=any(raw[j]['logged_active'] for j in ix)
    d.update(rows=len(ix),cer=ratio(d['errors'],d['chars']),unsupported_rate=ratio(d['unsupported_row'],len(ix)),
             log_status='some_events' if active else 'empty_only' if seen else 'missing',
             better=sum(raw[j]['errors']<old[j]['errors'] for j in ix),
             worse=sum(raw[j]['errors']>old[j]['errors'] for j in ix))
    return d
def contrasts(ops,models):
    # This is a fixed conjunction. Never select a convenient comparison arm from those present.
    arms=['empty','script','swap','salt','rival','normal']
    if not set(arms)<=set(models):return dict(ready=False,required=arms)
    out=dict(ready=True,groups={})
    for key in ('positives/core','core/new_teacher_audio','core/unmatched_query_group','positives/already',
                'positives/form','positives/marry','positives/gloss','screen/all','screen/symptom','time/core','time/all','negatives/all'):
        keys=ops[key];stats=Counter()
        for k in keys:
            a=[models[arm][1][k] for arm in arms]
            cand=a[-1];base=a[0]
            if 'foil_ok' in cand:
                stats.update(kept=int(cand['foil_ok']),made_worse=int(base['foil_ok'] and not cand['foil_ok']),
                           fixed=int(cand['foil_ok'] and not base['foil_ok']),new_conflict=int(cand['conflict'] and not base['conflict']))
                continue
            unique=bool(cand['label_exact'] and not any(z['label_exact'] for z in a[:-1]))
            fresh=bool(cand['meaning_exact'] and not any(z['meaning_exact'] for z in a[:-1]))
            stats.update(normal_label=int(cand['label_exact']),normal_meaning=int(cand['meaning_exact']),
                baseline_meaning=int(base['meaning_exact']),changed_style_only=int(cand['label_exact'] and base['meaning_exact']),
                taught_label_all_controls_absent=int(unique),kept_meaning_all_controls_absent=int(fresh),
                label_and_meaning_all_controls_absent=int(unique and fresh),
                retained_meaning_without_label=int(cand['meaning_exact'] and not cand['label_exact']),
                new_local_all_controls_absent=int(cand['label_local'] and not any(z['label_local'] for z in a[:-1])),
                paired_wrong_label=int(a[-2]['mispaired_exact']),
                copied_both_mappings=int(cand['label_exact'] and a[-2]['mispaired_exact']),
                lost_baseline_meaning=int(base['meaning_exact'] and not cand['meaning_exact']))
            if key.startswith('time/'):
                stats.update(located_label=int(cand['located_label']),unique_and_located=int(unique and cand['located_label']))
            for label,c in zip(arms[:-1],a[:-1]):
                stats[label+'_also_exact']+=int(cand['label_exact'] and c['label_exact'])
        out['groups'][key]=dict(n=len(keys),**stats)
    return out
def final_report(meta,gold,models,digests,detail=False):
    baseline=next(iter(models));ops,zones=groups(gold,meta)
    d=dict(n=len(gold),input_sha=meta['input_sha'],first=baseline,models={},contrast=contrasts(ops,models))
    private={}
    for model,(raw,ev) in models.items():
        assert len(ev)==sum(len(ops[k]) for k in ('positives/all','screen/all','negatives/all'))
        allz={k:totals(ii,raw,models[baseline][0]) for k,ii in zones.items()}
        allq={k:effects(keys,models,baseline,model,gold) for k,keys in ops.items() if keys}
        d['models'][model]=dict(sha256=digests[model],zones=allz,groups=allq)
        if detail:
            private[model]=[dict(id=gold[j]['id'],kind=part,tag=tag,word=w,values=flags)
                      for (j,part,tag,w),flags in ev.items() if part!='screen']
    return d,private
def main():
    p=argparse.ArgumentParser()
    p.add_argument('methods',nargs='+');p.add_argument('--out',type=Path,required=True);p.add_argument('--private',type=Path)
    args=p.parse_intermixed_args()
    assert len(args.methods)>=2 and not args.out.exists()
    if args.private:assert not args.private.exists() and args.private.resolve()!=args.out.resolve()
    for line in S.read_text().splitlines():
        digest,path=line.split('  ',1)
        assert sha(Path(path))==digest
    meta,gold=prepare()
    models={};digests={}
    for req in args.methods:
        name,file=req.split('=',1)
        assert re.fullmatch(r'[a-zA-Z0-9_.-]+',name) and name not in models
        models[name]=compute(gold,rows(Path(file)));digests[name]=sha(Path(file))
    d,v=final_report(meta,gold,models,digests,args.private is not None)
    d['seal']=sha(S)
    os.umask(0o077)
    for path,obj in ((args.out,d),(args.private,v)):
        if path is None:continue
        with path.open('x') as f:json.dump(obj,f,ensure_ascii=False,separators=(',',':'),allow_nan=False,sort_keys=True)
        print('[SCORED]',len(models),sha(path))
if __name__=='__main__':
    try:main()
    except Exception as ex:fail(ex)

