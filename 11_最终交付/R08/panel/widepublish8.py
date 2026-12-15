"""Publish only private cutting sources and anonymized one-file acoustic inputs. No predictions."""
from widepool8 import *
from plan8 import rawid
import secrets,hmac,hashlib,io,shutil,soundfile as sf
def private8():
    seed=ROOT8/'wide.private.bin'
    if not seed.exists():
        with seed.open('xb') as f:f.write(secrets.token_bytes(32))
    assert seed.stat().st_mode&0o077==0
    key=seed.read_bytes();assert len(key)==32
    def encode(role,i):
        return hmac.new(key,('r8w|'+role+'|'+str(i)).encode(),hashlib.sha256).hexdigest()[:24]
    return encode
def plain8(fid,x,i):
    data=sound(x['audio'][i],x['m'][i][3])
    subtype='PCM_16' if sf.info(x['audio'][i]).subtype=='PCM_16' else 'FLOAT'
    v=io.BytesIO();sf.write(v,data,16000,format='WAV',subtype=subtype)
    name='wideAudio/'+fid+'.wav'
    path=ROOT8/name
    sha0=commit(name,v.getvalue())
    assert np.array_equal(data,sound(str(path),x['m'][i][3]))
    return str(path.absolute()),sha0
def publish():
    check=json.load(open(ROOT8/'widesignal8.json'))
    assert check['plan_sha']==sha(ROOT8/'wideplan.private.json')
    plan=json.load(open(ROOT8/'wideplan.private.json'))
    bad=set(json.load(open(ROOT8/'wideflags.private.json')))
    assert len(bad)==check['flagged']
    x=prep(True);m=x['m'];g=x['g'];code=private8()
    folder=ROOT8/'wideAudio';folder.mkdir(exist_ok=True,mode=0o700)
    assert shutil.disk_usage(folder).free>=2*2**30
    audio={};used=set()
    def emit(part,role,i):
        assert i not in used and i not in bad
        used.add(i)
        idx=code(part+'|'+role,i)
        file,digest=plain8(idx,x,i)
        audio[idx]=digest
        return dict(id=idx,audio=file)
    allstats={}
    for p in FOLDS:
        src=[];labels=[];entries=[];qrows=[];counter=Counter()
        stats=Counter();distribution=Counter();pos=set();neg=set()
        for z in plan['terms']:
            if z['part']!=p:continue
            i=z['origin'];w=z['word'];t=m[i][4];qneg=dict(z['negative'])
            ok=[j for j in z['positive'] if i not in bad and j not in bad and j in qneg and qneg[j] not in bad]
            if not ok:continue
            a=t.index(w);b=a+len(w)
            src_item=emit(p,'demo',i)
            src.append(dict(**src_item,ref=t,a=a,b=b,word=w))
            rid=src_item['id']
            entries.append(dict(id=rid,origin=i,group=gid(g,i),word=w,cohort=z['cohort'],broad=z['simplified_label'],positive_count=len(ok),pcm=m[i][3],oov=z['target_oov'],source_oov=z['support_oov']))
            stats.update(terms=1,whole=int(t==w),broad=z['simplified_label'],target_oov=z['target_oov']>0,source_oov=z['support_oov']>0)
            distribution[len(w)]+=1
            for order,j in enumerate(ok):
                k=qneg[j];A=emit(p,'query',j);B=emit(p,'query',k)
                assert g[j]==g[k]!=g[i] and m[j][4].count(w)==1 and w not in m[k][4]
                pos.add(j);neg.add(k)
                for row,idx,pair,other in ((A,j,rid,B),(B,k,None,A)):
                    qrows.append(row)
                    labels.append(dict(id=row['id'],pair=other['id'],origin=idx,group=gid(g,idx),
                        target=pair,first=order==0,adjacent=adjacent(t,m[j][4],w),
                        pcm=m[idx][3],sec=m[idx][2],chars=len(m[idx][4])))
                stats.update(pairs=1,no_shared_neighbour=not adjacent(t,m[j][4],w),
                             matched_person_id=rawid(x['audio'][j])==rawid(x['audio'][k]))
        src.sort(key=lambda z:z['id']);qrows.sort(key=lambda z:z['id']);entries.sort(key=lambda z:z['id']);labels.sort(key=lambda z:z['id'])
        assert len(src)==len(entries)==stats['terms']
        assert len(pos)==len(neg)==stats['pairs']
        assert len({z['id'] for z in src+qrows})==len(src)+len(qrows)
        assert [z['id'] for z in src]==[z['id'] for z in entries]
        assert [z['id'] for z in qrows]==[z['id'] for z in labels]
        support={z['group'] for z in entries};probes={z['group'] for z in labels}
        assert len(support)==len(probes)==15 and support.isdisjoint(probes)
        digests={p+'.source.jsonl':lines8(p+'.source.jsonl',src),p+'.inputs.jsonl':lines8(p+'.inputs.jsonl',qrows),
                 p+'.evidence.private.jsonl':lines8(p+'.evidence.private.jsonl',entries),p+'.gold.private.jsonl':lines8(p+'.gold.private.jsonl',labels)}
        lengths=lambda ids:round(sum(m[j][2] for j in ids),4)
        info=dict(terms=len(src),queries=len(qrows),positive=len(pos),negative=len(neg),measures=stats,lengths=distribution,
                  enrollment_groups=len(support),query_groups=len(probes),positive_seconds=lengths(pos),negative_seconds=lengths(neg),digests=digests)
        allstats[p]=info
        print('[WIDE-PUBLISHED]',p,info,flush=True)
    assert len(audio)==len(used)
    manifest='\n'.join(audio[i]+'  R08/panel/wideAudio/'+i+'.wav' for i in sorted(audio))+'\n'
    receipt=commit('wideaudio.sha256',manifest.encode('ascii'))
    print('[AUDIO]',len(used),receipt,flush=True)
    print('[DONE]',json8('wide8.json',allstats),flush=True)
if __name__=='__main__':
    try:publish()
    except Exception as ex:failed8(ex);raise SystemExit(1)
