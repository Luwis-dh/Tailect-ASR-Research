"""Supplemental fixed near-silent sensitivity analysis. Original score8 denominator is never changed."""
from score8 import *
from group8 import commit,json8
from qc8 import sound,audit
from pathlib import Path
import io,zipfile
MAIN='55c25bbf584e8268876d0b409f34c012946f88a68e90399342330a7e86e3da02'
def checkseal():
    assert sha(ROOT8/'seal8.sha256')==MAIN
    seal8(ROOT8/'seal8.sha256')
def include(keys,active,part):
    mask=set(active)
    arr={k:[(j,w,g) for j,w,g in a if j in mask] for k,a in keys.items()}
    return {k:a for k,a in arr.items() if a and (part!='phone' or len({j for j,w,g in a})>=5)}
def describe(keys):
    return {name:dict(pairs=len(a),terms=len({w for j,w,g in a}),rows=len({j for j,w,g in a})) for name,a in keys.items()}
def split8(part,ix):
    seeds,gold=mappings(part);words=set(seeds);universe=words|SOLO
    frame,areas=corpus(part,gold,words)
    keys=contexts(part,seeds,gold)
    assert len(ix)==len(set(ix)) and set(ix)<=set(areas['all'])
    active=[j for j in areas['all'] if j not in set(ix)]
    return gold,words,universe,frame,active,include(keys,active,part)
def active_summary(part,words,universe,frame,indices,ix,keys,base,now):
    active=rowstats(frame,base,now,indices)
    for tag,bag in (('new',words),('factory',SOLO),('bank',universe)):
        active[tag]={k:stats(frame,base,now,indices,bag,k,True)[0] for k in now[0]['mentions']}
    events=levels(keys,base,now)
    paired=bootstrap([frame[i]['group'] for i in indices],[base[i]['err'] for i in indices],
                     [now[i]['err'] for i in indices],[frame[i]['chars'] for i in indices],'CER',k=5000)
    quiet={}
    if ix and part!='phone':
        quiet=dict(rows=len(ix),reference_chars=sum(frame[i]['chars'] for i in ix),
                   nonempty=sum(not now[i]['blank'] for i in ix),output_chars=sum(len(now[i]['text']) for i in ix),
                   bank_mentions={k:sum(len(now[i]['mentions'][k]) for i in ix) for k in now[0]['mentions']})
    return dict(active=active,events=events,paired_cer=paired,near_silent=quiet)
def inspect():
    checkseal();public={};private={}
    for part in SCOPE:
        seeds,gold=mappings(part)
        raw=rows(ROOT8/(part+'.inputs.jsonl'))
        ix=[];weak=span0=0
        for j,(a,z) in enumerate(zip(raw,gold,strict=True)):
            assert a['id']==z['id']
            expected=seeds[z['ref']]['pcm'] if part=='playback' else z['pcm']
            y=sound(a['audio'],expected)
            assert len(y)>0
            peak=float(np.max(np.abs(y)));std=float(np.std(y));span=audit(y)['span']
            if peak<=4/32768. and std<.0001 and span==0:ix.append(j)
            weak+=int(std<.001);span0+=int(span==0)
        private[part]=ix
        gold,words,universe,frame,active,keys=split8(part,ix)
        tab=dict(rows=len(gold),std_under_001=weak,no_span=span0,near_silent=len(ix),active=len(active),
            active_characters=sum(frame[i]['chars'] for i in active),active_seconds=round(sum(frame[i]['sec'] for i in active),6),
            active_factory=sum(len(frame[i]['raw']&SOLO) for i in active),active_events=describe(keys))
        if part!='phone':
            tab.update(quiet_cohorts=Counter(gold[i]['cohort'] for i in ix),quiet_new=sum(len(gold[i]['positive']) for i in ix),
                       quiet_factory=sum(len(gold[i]['factory']) for i in ix),quiet_targets=sum(bool(frame[i]['target']) for i in ix))
        else:assert not ix
        public[part]=tab
        blank=[dict(id=r['id'],text='',hits=[]) for r in gold]
        oracle=[dict(id=r['id'],text=r['ref'],hits=[dict(word=w,state=TAGS[1]) for w in sorted(f['raw'])]) for r,f in zip(gold,frame)]
        base=pred8(gold,blank,frame,universe);real=pred8(gold,oracle[::-1],frame,universe)
        result=active_summary(part,words,universe,frame,active,ix,keys,base,real)
        assert rowstats(frame,base,base,active)['cer']==1
        assert result['active']['cer']==0 and result['active']['rows']==len(active)
        assert result['active']['bank']['accept']['fp']==0
        assert result['active']['bank']['accept']['hit']==sum(len(frame[i]['raw']) for i in active)
        if 'all' in keys:assert result['events']['all']['literal']['hit']==len(keys['all'])
        assert '"id":' not in json.dumps(result,allow_nan=False)
        print('[CHECK]',part,len(active),len(ix),weak,span0,tab['active_characters'],
              [len(keys.get(q,[])) for q in ('all','different_held','bank_unseen','all_banks_unseen','no_history','no_fixed_contact','different_held_no_fixed_contact')],flush=True)
    print('[MASK]',json8('quality8.private.json',private))
    print('[AUDIT]',json8('quality8.json',public))
def freeze():
    checkseal()
    files=[ROOT8/k for k in ('seal8.sha256 quality8.py quality8.json quality8.private.json protocol_quality8.md qc8.py '
                             'score8.py group8.py pool8.py rules8.py wave8.py fuzzy8.py fuzzy8.json resolve8.py resolve8.json resolve8.freq.json '
                             'replay8.py replay8.json replay8.guard.json trace8.py trace8.json').split()]
    pub=['quality8.json','fuzzy8.json','resolve8.json','resolve8.freq.json','replay8.json','replay8.guard.json','trace8.json']
    lock=''.join(sha(p)+'  '+str(p)+'\n' for p in sorted(files)).encode()
    print('[LOCKED]',len(files),commit('seal_quality8.sha256',lock))
    seal8(ROOT8/'seal_quality8.sha256')
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w') as archive:
        for k in sorted(pub+['seal_quality8.sha256']):
            data=(ROOT8/k).read_bytes()
            if k in pub:
                assert not re.search(r'[\u4e00-\u9fff]|\.wav|/root/|"(id|audio|word|text|ref|actor|pcm|path)"\s*:\s*"',data.decode())
            archive.writestr(zipfile.ZipInfo(k,date_time=(2026,12,15,0,0,0)),data,compress_type=zipfile.ZIP_DEFLATED)
    print('[BUNDLE]',len(mem.getvalue()),commit('panel8-quality.zip',mem.getvalue()))
def score():
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=[q for q in SCOPE if q!='phone']);p.add_argument('methods',nargs='+')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_intermixed_args()
    checkseal();seal8(ROOT8/'seal_quality8.sha256')
    part=a.part;ix=json.loads((ROOT8/'quality8.private.json').read_text())[part]
    gold,words,universe,frame,active,keys=split8(part,ix)
    out=dict(part=part,all_rows=len(gold),near_silent=len(ix),seal=sha(ROOT8/'seal_quality8.sha256'),primary=MAIN,models={})
    for method in a.methods:
        k,fn=method.split('=',1);path=Path(fn)
        assert k and k not in out['models'] and re.fullmatch('[A-Za-z0-9_.+-]+',k)
        now=pred8(gold,rows(path),frame,universe)
        if not out['models']:base=now;out['base']=k
        result=active_summary(part,words,universe,frame,active,ix,keys,base,now)
        result['sha256']=sha(path);out['models'][k]=result
        print('[SCORE]',part,k,'active',len(active),'n',result['active']['new']['literal']['n'],'excluded',len(ix),flush=True)
    with a.out.open('x') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    print('[DONE]',sha(a.out))
if __name__=='__main__':
    try:
        if sys.argv[1:]==['--audit']:inspect()
        elif sys.argv[1:]==['--lock']:freeze()
        else:score()
    except Exception as e:
        print('[ERROR]',type(e).__name__,[v.lineno for v in traceback.extract_tb(e.__traceback__)])
        raise SystemExit(1)
