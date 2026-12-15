"""Publish audio-only teaching records. Never supply a target word alongside a query."""
from plan8 import *
def sid(part,i):return 'r'+ranksha('R'+part,i)[:20]
def aid(part,i):return 'a'+ranksha('I'+part,i)[:20]
def share(plan):
    manifest={}
    for part,d in plan.seeds.items():
        src=[];proof=[]
        for w,v in sorted(d.items(),key=lambda z:ranksha('teach',z[0])):
            i,a=v['i'],v['a']; t=plan.t(i)
            assert t[a:a+len(w)]==w and plan.approved(i)
            base=dict(id=sid(part,i),word=w,audio=plan.audio[i])
            if part!='core':base.update(ref=t,a=a,b=a+len(w))
            else:assert t==w
            src.append(base)
            proof.append(dict(id=base['id'],word=w,source=plan.m[i][1],pcm=plan.m[i][3],group=gid(plan.g,i),known=i in plan.sp,seen_learn=plan.g[i] in plan.voice,origin=i,kind=v['cohort'],signal=plan.qc[i],previous=sum(w in plan.t(j) for j in plan.x['block']),ctc_oov=sum(c not in plan.chars for c in t)))
        name=part+('.refs.jsonl' if part=='core' else '.source.jsonl')
        manifest[name]=lines8(name,src)
        manifest[part+'.evidence.jsonl']=lines8(part+'.evidence.jsonl',proof)
        print('[TEACH]',name,len(src),manifest[name],'CTC unknown rows',sum(bool(z['ctc_oov']) for z in proof))
        if part=='core':
            manifest['playback.inputs.jsonl']=lines8('playback.inputs.jsonl',[dict(id=z['id'],audio=z['audio']) for z in src])
    return manifest
if __name__=='__main__':share(prepare())
