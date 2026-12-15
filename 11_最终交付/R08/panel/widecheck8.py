"""Verify the exact blinded acoustic enrollment files against their source PCM, IDs and CTC windows."""
from widemetrics8 import *
from group8 import json8
from qc8 import sound,audit
import soundfile as sf
def cuts8():
    core=ROOT8.parent/'core'
    state=ROOT8.parent/'models'/'hearA.pt'
    model_digest=sha(state)
    info={};seen=set();clips=set()
    for part in FOLDS:
        a=rows(ROOT8/(part+'.source.jsonl'))
        b=rows(ROOT8/(part+'.evidence.private.jsonl'))
        raw=rows(core/(part+'.refs.jsonl'))
        post=rows(core/(part+'.audit.jsonl'))
        assert len(a)==len(raw)==len(post)==len(b)
        n=Counter();d=[];maxdiff=0.
        for z,v,r,q in zip(a,b,raw,post,strict=True):
            assert set(r)=={'id','audio'}
            assert r['id']==v['id']==z['id']==q['id']
            assert r['id'] not in seen;seen.add(r['id'])
            c=Path(r['audio'])
            assert c.absolute().parent==(ROOT8.parent/'wide').absolute() and not c.is_symlink()
            assert c.name==hashlib.sha256(r['id'].encode()).hexdigest()[:24]+'.wav'
            assert q['source_sha']==sha(Path(z['audio'])) and q['sha256']==sha(c)
            assert q['base']==model_digest
            assert q['sha256'] not in clips;clips.add(q['sha256'])
            x=sound(z['audio'],v['pcm']);y,sr=sf.read(c,dtype='float32')
            assert np.isfinite(y).all() and sr==16000 and y.ndim==1 and 3200<=len(y)<=160000
            a0,b0=q['samples'];assert b0-a0==len(y) and 0<=a0<b0<=len(x)
            assert q['axes']==[z['a'],z['b']] and z['ref'][z['a']:z['b']]==z['word']
            assert len(q['pos'])==len(z['ref']) and 0<=min(q['pos'])<=max(q['pos'])<q['frames']
            assert all(l<r for l,r in zip(q['pos'],q['pos'][1:]))
            assert q['unseen']==v['source_oov']
            if z['ref']==z['word']:assert a0==0 and b0==len(x)
            diff=float(np.max(np.abs(x[a0:b0]-y)))
            assert diff<=1/32768;maxdiff=max(maxdiff,diff)
            qc=audit(y)
            assert qc['span']>=.08 and qc['peak']>=.001 and not qc['stationary']
            assert abs(qc['seconds']-q['sec'])<1.e-6
            d.append(qc['seconds'])
            n.update(shorter_400ms=int(qc['seconds']<.4),signal_ok=int(qc['eligible']),
                     left_boundary=int(a0==0),right_boundary=int(b0==len(x)),
                     original=int(z['ref']==z['word']),source_oov=int(q['unseen']>0),target_oov=int(v['oov']>0))
        probes=rows(ROOT8/(part+'.inputs.jsonl'))
        truth=rows(ROOT8/(part+'.gold.private.jsonl'))
        for q,t in zip(probes,truth,strict=True):
            assert set(q)=={'id','audio'} and q['id']==t['id'] and q['id'] not in seen
            seen.add(q['id'])
            y=sound(q['audio'],t['pcm']);qc=audit(y)
            assert qc['peak']>=.01 and qc['span']>=.08 and not qc['stationary']
            assert abs(qc['seconds']-t['sec'])<.003
        info[part]=dict(sources=len(a),queries=len(probes),cut_seconds=np.round(np.percentile(d,[0,25,50,75,100]),6).tolist(),
                        max_pcm_diff=maxdiff,quality=n,refs_sha=sha(core/(part+'.refs.jsonl')),audit_sha=sha(core/(part+'.audit.jsonl')))
        print('[CHECK]',part,info[part],flush=True)
    assert len(seen)==1085 and len(clips)==361
    print('[DONE]',json8('widecheck8.json',dict(sets=info,model_sha=model_digest)),flush=True)
if __name__=='__main__':
    try:cuts8()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
