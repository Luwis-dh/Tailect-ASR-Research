"""Score frozen, one-recording-at-a-time predictions without any access to model internals.
ID and transcript fields required. The hits field is optional, never imputed from the ASR transcript.
Always run on the authorized instance. For calls only export the summary without text or identifiers."""
from rules8 import *
from group8 import ROOT8,rows,h,sha
from general import DIG,NEG
from pathlib import Path
import numpy as np
import argparse,traceback,os
SCOPE=('core','general','cut','reserve','phone','playback')
TAGS=('写入','原稿已有','待听','保持原稿')
LAYERS=('write','accept','review','all_states')
REASON={'参与选字':'写入','原解码已听到':'原稿已有','近音待听':'待听'}
def pop(x):return int(len(x))
def q8(a,b):return round(float(a/b),8) if b else None
def avg(values):
    v=[float(z) for z in values if z is not None]
    return round(float(np.mean(v)),8) if v else None
def seal8(path):
    lines=path.read_text().splitlines()
    assert len(lines)>10 and len(lines)==len(set(lines))
    for line in lines:
        fingerprint,f=line.split('  ',1)
        assert sha(Path(f))==fingerprint,'panel integrity error'
def bankname(part):return 'core' if part in ('general','phone','playback') else part
def mappings(part):
    name=bankname(part)
    refs=rows(ROOT8/(name+'.evidence.jsonl'))
    seeds={z['word']:z for z in refs}
    assert len(seeds)==len(refs)
    if part=='playback':
        gold=[dict(id=z['id'],ref=z['word'],source=z['source'],group=z['group'],known=z['known'],seen_learn=z['seen_learn'],novel_voice=False,cohort='playback',positive=[z['word']],factory=[],target=None,lure=None,sec=z['signal']['seconds'],relations={z['word']:dict(relation='playback',seed_type=z['kind'])}) for z in refs]
    else:
        info=json.loads((ROOT8/(part+'.json')).read_text())
        for name,d in info['files'].items():assert sha(ROOT8/name)==d
        gold=rows(ROOT8/(part+'.gold.jsonl'))
    ids=[z['id'] for z in rows(ROOT8/(part+'.inputs.jsonl'))]
    assert ids==[z['id'] for z in gold] and len(ids)==len(set(ids))
    return seeds,gold
def contexts(part,seeds,gold):
    contacts=json.loads((ROOT8/(bankname(part)+'.contacts.private.json')).read_text())
    forms=json.loads((ROOT8/(bankname(part)+'.aliases.private.json')).read_text())
    assert set(contacts)==set(forms)==set(seeds)
    bank_sp={z['group'] for z in seeds.values() if z['known']}
    all_sp={z['group'] for k in ('core','cut') for z in rows(ROOT8/(k+'.evidence.jsonl')) if z['known']}
    events=defaultdict(list)
    for j,z in enumerate(gold):
        for w in z['positive']:
            r=z['relations'][w]
            assert w in seeds and w in z['ref']
            a=contacts[w]
            is_different=r['relation']=='different'
            withheld=bool(z.get('novel_voice')) and is_different
            tags=['all','relation/'+r['relation'],'kind/'+r['seed_type'],'length/'+str(len(w)),'source/'+z['source']]
            if not a['exposed_to_previous_panels']:tags+=['no_historical_panel']
            if not a['earlier_r08']:tags+=['no_prior_R08']
            if not a['validation']:tags+=['no_old_validation']
            if forms[w]['no_history']:tags+=['no_history']
            if forms[w]['no_fixed_contact']:tags+=['no_fixed_contact']
            if forms[w]['documented_without_found']:tags+=['listed_alternates_not_observed']
            if is_different and z['seen_learn']:tags+=['changed_seen_voice']
            if withheld:
                tags+=['different_held','different_held_type/'+r['seed_type']]
                if len(w)==2:tags+=['different_held_double']
                if not a['earlier_r08']:tags+=['different_held_no_prior_R08']
                if not a['exposed_to_previous_panels']:tags+=['different_held_no_history']
                if forms[w]['no_fixed_contact']:tags+=['different_held_no_fixed_contact']
                if z['group'] not in bank_sp:
                    tags+=['bank_unseen','bank_unseen_type/'+r['seed_type']]
                    if not a['exposed_to_previous_panels']:tags+=['bank_unseen_no_history']
                    if forms[w]['no_fixed_contact']:tags+=['bank_unseen_no_fixed_contact']
                if z['group'] not in all_sp:tags+=['all_banks_unseen']
            if z['source']!='magic':tags+=['nonmagic']
            for tag in tags:events[tag].append((j,w,z['group']))
    return events
def corpus(part,gold,words):
    universe=words|SOLO
    frame=[];subsets=defaultdict(list)
    for j,z in enumerate(gold):
        t=z['ref'];v=set(z['positive']);f=set(z['factory'])
        assert v==literal8(t,words) and f==literal8(t,SOLO)
        raw=v|f;allowed=allowed8(t,universe)
        target={z['target']} if z.get('target') else set()
        assert raw<=allowed and target<=universe-allowed
        frame.append(dict(raw=raw,allowed=allowed,target=target,sec=z['sec'],chars=len(t),digits=subset(t,DIG),neg=subset(t,NEG),group=z['group']))
        labels=['all','cohort/'+z['cohort'],'source/'+z['source']]
        if target:labels+=['target_absent']
        if v:labels+=['positive']
        else:labels+=['new_absent']
        if not allowed:labels+=['bank_absent']
        if not z['known']:labels+=['unknown_voice']
        elif z['seen_learn']:labels+=['seen_voice']
        elif z.get('novel_voice'):labels+=['held_voice']
        if z['source']!='magic':labels+=['nonmagic']
        if z['sec']>=10:labels+=['at_least_10s']
        if z['sec']>=25:labels+=['at_least_25s']
        if z['sec']>=30:labels+=['at_least_30s']
        if part=='phone':
            labels+=['phone/'+z['split']]
            if z['actor_seen']:labels+=['actor_label_seen']
            if z['seen_learn']:labels+=['source_block_seen']
            if not z['actor_seen'] and not z['seen_learn']:labels+=['no_linked_source_found']
            if z['restored']:labels+=['full_restored']
            if z['sparse']:labels+=['sparse']
            if z['split']=='long_train' and not z['sparse'] and not z['near_authorized'] and not z['near_learn']:
                labels+=['long_qualified']
                if not z['actor_seen'] and not z['seen_learn']:labels+=['long_qualified_unlinked']
        for k in labels:subsets[k].append(j)
    return frame,subsets
def pred8(gold,raw,frame,universe):
    by={z['id']:z for z in raw}
    assert len(by)==len(raw)==len(gold) and set(by)=={z['id'] for z in gold}
    flags={'hits' in z for z in raw}
    assert len(flags)==1,'hits omitted for some rows'
    tracked=all(flags);records=[]
    for z,r in zip(gold,frame,strict=True):
        p=by[z['id']]
        assert isinstance(p['text'],str)
        if 'complete' in p:assert isinstance(p['complete'],bool)
        t=norm(p['text']);ref=z['ref'];letters=literal8(t,universe)
        expanded=assign8(t,r['raw'])
        # Literal scoring remains literal even when spans overlap. Expanded alias matches never borrow occupied positions.
        expanded.update(letters&r['raw'])
        err=L.distance(ref,t)
        e=dict(text=t,chars=len(ref),err=err,digits=int(subset(t,DIG)!=r['digits']),neg=int(subset(t,NEG)!=r['neg']),
               complete=None if 'complete' not in p else bool(p['complete']),blank=int(not t),spike=int(len(t)>=2*len(ref)+8),
               mentions=dict(literal=letters,expanded=(letters-r['allowed'])|expanded),state=Counter(),
               rep=sum(max(0,t.count(w)-ref.count(w)) for w in letters),exact=int(t==ref),
               preserved=int(bool(z.get('lure')) and z['lure'] in t),window_errors=0,windows=0,invalid_write=0)
        if tracked:
            assert isinstance(p['hits'],list)
            seen=defaultdict(set)
            for mark in p['hits']:
                w=mark['word'];tag=mark.get('state') or REASON.get(mark.get('reason'))
                assert tag in TAGS,'unregistered event category'
                assert w in universe,'event word outside predeclared scoring vocabulary'
                if 'start' in mark or 'end' in mark:
                    a=float(mark['start']);b=float(mark['end'])
                    e['windows']+=1;e['window_errors']+=int(not (0<=a<b<=r['sec']+.08))
                e['state'][tag]+=1;seen[tag].add(w)
            e['invalid_write']=len(seen[TAGS[0]]-letters)
            v=set()
            for k,tags in zip(LAYERS,TAGS):
                v.update(seen[tags]);e['mentions'][k]=set(v)
        records.append(e)
    return records
def counts(n,hit,fp):
    return dict(n=int(n),hit=int(hit),miss=int(n-hit),fp=int(fp),predicted=int(hit+fp),
        recall=q8(hit,n),precision=q8(hit,hit+fp),f1=q8(2*hit,n+hit+fp))
def stats(frame,base,cur,ix,subset_words,mode,per=False):
    aggregate=Counter();secs=0;by=defaultdict(Counter)
    for j in ix:
        r=frame[j];a=base[j];b=cur[j]
        secs+=r['sec']
        expected=r['raw']&subset_words
        pred=b['mentions'][mode]&subset_words
        hit=pred&expected
        bad=pred-expected
        unsupported=pred-r['allowed']
        target=r['target']&subset_words
        aggregate.update(n=len(expected),hit=len(hit),fp=len(bad),fp_rows=int(bool(bad)),
                         unsupported=len(unsupported),unsupported_rows=int(bool(unsupported)),
                         target=len(target),target_hit=len(target&pred))
        if mode in a['mentions']:
            prev=a['mentions'][mode]&subset_words
            aggregate.update(won=len(hit-prev),lost=len((prev&expected)-pred),fp_added=len(bad-prev),fp_removed=len((prev-expected)-pred),
                             unsupported_added=len(unsupported-prev),unsupported_removed=len((prev-r['allowed'])-pred),
                             newly_bad_rows=int(bool(bad) and not(prev-expected)),target_added=len((pred&target)-prev),target_removed=len((prev&target)-pred))
        if per:
            for w in expected|pred:
                by[w].update(n=int(w in expected),hit=int(w in hit),fp=int(w in bad),unsupported=int(w in unsupported))
                if mode in a['mentions']:
                    by[w].update(won=int(w in hit-prev),lost=int(w in (prev&expected)-pred))
    agg=counts(aggregate['n'],aggregate['hit'],aggregate['fp'])
    agg.update(aggregate)
    if mode in base[0]['mentions']:
        agg.update(net=aggregate['won']-aggregate['lost'],delta_recall=q8(aggregate['won']-aggregate['lost'],aggregate['n']))
    agg.update(fp_hour=q8(aggregate['fp']*3600,secs),fp_per_row=q8(aggregate['fp'],len(ix)),
               fp_row_rate=q8(aggregate['fp_rows'],len(ix)),unsupported_hour=q8(aggregate['unsupported']*3600,secs),
               target_rate=q8(aggregate['target_hit'],aggregate['target']))
    if per:
        detail={}
        for w in sorted(subset_words):
            v=by[w]
            row=counts(v['n'],v['hit'],v['fp'])
            row.update(v);detail[w]=row
        active=[v for v in detail.values() if v['n']]
        agg['macro']=dict(words=len(active),precision_defined=sum(z['precision'] is not None for z in active),
                         recall=avg(z['recall'] for z in active),precision=avg(z['precision'] for z in active),f1=avg(z['f1'] for z in active))
        return agg,detail
    return agg
def rowstats(frame,base,cur,ii):
    totals=Counter(rows=len(ii));secs=0;states=Counter()
    for i in ii:
        x=base[i];z=cur[i]
        secs+=frame[i]['sec'];delta=z['err']-x['err']
        states.update(z['state'])
        totals.update(chars=frame[i]['chars'],err=z['err'],exact=z['exact'],better=int(delta<0),worse=int(delta>0),added_errors=max(0,delta),removed_errors=max(0,-delta),changed=int(x['text']!=z['text']),
                      blank=z['blank'],spike=z['spike'],repetition=z['rep'],preserved_lure=z['preserved'],windows=z['windows'],invalid_windows=z['window_errors'],
                      write_missing_from_text=z['invalid_write'],complete_missing=int(z['complete'] is None),incomplete=int(z['complete'] is False))
        for mode in ('neg','digits'):
            totals.update({mode:z[mode],mode+'_won':int(x[mode]>z[mode]),mode+'_lost':int(x[mode]<z[mode])})
    return dict(**totals,seconds=round(secs,6),cer=q8(totals['err'],totals['chars']),state_events=states)
def levels(events,base,cur):
    out={}
    for name,keys in events.items():
        table=dict(n=len(keys),word_count=len({w for j,w,g in keys}),speaker_blocks=len({g for j,w,g in keys}))
        for mode in cur[0]['mentions']:
            ys=[int(w in cur[j]['mentions'][mode]) for j,w,g in keys]
            words=[w for j,w,g in keys];groups=[g for j,w,g in keys]
            wc=Counter(words);hits=Counter(w for w,v in zip(words,ys) if v)
            r=dict(n=len(keys),hit=sum(ys),recall=q8(sum(ys),len(ys)),macro=avg(hits[w]/wc[w] for w in wc))
            if mode in base[0]['mentions']:
                xs=[int(w in base[j]['mentions'][mode]) for j,w,g in keys]
                gain=sum(x<y for x,y in zip(xs,ys));loss=sum(x>y for x,y in zip(xs,ys))
                r.update(gain=gain,loss=loss,net=gain-loss,delta=q8(gain-loss,len(ys)))
                if name in ('all','different_held','bank_unseen','no_historical_panel','all_banks_unseen','no_history','no_fixed_contact','different_held_no_fixed_contact') and len(keys)>=12:
                    for tag,blocks in [('word',words),('speaker_or_block',groups)]:
                        r['paired_'+tag]=bootstrap(blocks,xs,ys,np.ones(len(ys),int),'micro recall',k=5000)
            table[mode]=r
        out[name]=table
    return out
def summary(part,methods,keep_private=False):
    seeds,gold=mappings(part)
    words=set(seeds);universe=words|SOLO
    keys=contexts(part,seeds,gold)
    frame,subsets=corpus(part,gold,words)
    if part=='phone':
        # Retain only aggregate cells spanning at least five separate recordings.
        keys={k:xs for k,xs in keys.items() if len({j for j,w,g in xs})>=5}
        subsets={k:xs for k,xs in subsets.items() if len(xs)>=5}
    out=dict(part=part,bank=bankname(part),positive_terms=len(words),factory_terms=len(SOLO),new_pairs=len(keys.get('all',[])),
             models={},n=len(gold),private_data_redacted=part=='phone',input_sha=sha(ROOT8/(part+'.inputs.jsonl')))
    detail={}
    for method in methods:
        key,fn=method.split('=',1);path=Path(fn)
        assert key and key not in out['models'] and re.fullmatch('[A-Za-z0-9_.+-]+',key)
        now=pred8(gold,rows(path),frame,universe)
        if not out['models']:
            base=now;out['base']=key
        current=dict(sha256=sha(path),events=levels(keys,base,now),areas={})
        paired={};worddetail={}
        for area,ix in subsets.items():
            table=rowstats(frame,base,now,ix)
            for category,wordbag in (('new',words),('factory',SOLO),('bank',universe)):
                table[category]={}
                for mode in now[0]['mentions']:
                    if area=='all':
                        metric,terms=stats(frame,base,now,ix,wordbag,mode,True)
                        if category!='bank':worddetail.setdefault(category,{})[mode]=terms
                    else:metric=stats(frame,base,now,ix,wordbag,mode)
                    table[category][mode]=metric
            current['areas'][area]=table
            if area in ('all','nonmagic','held_voice','phone/long_train','long_qualified','long_qualified_unlinked','new_absent','bank_absent'):
                paired[area]=bootstrap([frame[i]['group'] for i in ix],[base[i]['err'] for i in ix],[now[i]['err'] for i in ix],[frame[i]['chars'] for i in ix],'CER',k=5000)
        current['paired_cer']=paired
        if keep_private and part!='phone':
            changes=[]
            for j,z in enumerate(now):
                delta={}
                for mode in z['mentions']:
                    b=base[j]['mentions'].get(mode,set());a=z['mentions'][mode]
                    if a!=b:delta[mode]=dict(added=sorted(a-b),removed=sorted(b-a))
                if delta or z['text']!=base[j]['text']:changes.append(dict(id=gold[j]['id'],char_delta=z['err']-base[j]['err'],events=delta))
            detail[key]=dict(words=worddetail,changes=changes)
        out['models'][key]=current
        tab=current['areas']['all'];l=tab['new']['literal'];g=tab['bank']['literal']
        print('[SCORE]',part,key,'target',l['hit'],l['n'],'unsupported',g['unsupported'],'fp',g['fp'],'chars',tab['err'],tab['chars'],'incomplete',tab['incomplete'],flush=True)
    return out,detail
def main():
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=SCOPE);p.add_argument('methods',nargs='+')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--private',type=Path)
    a=p.parse_intermixed_args()
    if a.part=='phone' and a.private:raise ValueError('aggregate only')
    seal8(ROOT8/'seal8.sha256')
    out,detail=summary(a.part,a.methods,a.private is not None)
    out['seal']=sha(ROOT8/'seal8.sha256')
    for target,result in [(a.out,out),(a.private,detail)]:
        if target is not None:
            with target.open('x') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=1)
            print('[DONE]',sha(target))
if __name__=='__main__':
    try:main()
    except Exception as err:
        print('[ERROR]',type(err).__name__,[v.lineno for v in traceback.extract_tb(err.__traceback__)])
        raise SystemExit(1)
