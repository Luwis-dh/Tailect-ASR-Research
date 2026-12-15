"""CPU audit of E5 label lengths. No text or waveform exported."""
import os,json,sys,hashlib
from collections import Counter
import r3_balance2 as z
from r3_balance2 import P,a,cv,rp,need,stamp
from qwen_asr import Qwen3ASRModel
from transformers import Qwen2TokenizerFast,AutoProcessor
OUT=P('runs/R03_length')
def describe(t):
    b=t.backend_tokenizer
    return dict(cls=type(t).__name__,fast=t.is_fast,pre=stamp(json.loads(b.to_str())['pre_tokenizer']),pad=bool(b.padding),trunc=bool(b.truncation))
def audit(rows,tok,order,w,lengths,censor,meta):
    t0=Qwen2TokenizerFast.from_pretrained(str(a.BASE),local_files_only=True)
    stats=Counter()
    index={k:i//z.BS+1 for i,k in enumerate(order)}
    scores={}
    with open('runs/R03_signal/scores.jsonl') as f:
        for line in f:
            data=json.loads(line)
            scores[data[0]]=data[6]
    deltas=[]; actual={}; digest=hashlib.sha256()
    for j in range(0,len(rows),512):
        batch=rows[j:j+512]
        y=[r[3] for r in batch]
        l0=t0.backend_tokenizer.encode_batch(y,add_special_tokens=False)
        l1=tok.backend_tokenizer.encode_batch(y,add_special_tokens=False)
        for (slot,kind,unit,s),u,v in zip(batch,l0,l1,strict=True):
            orig=u.ids
            ref=tok.encode(s,add_special_tokens=False)
            need(len(ref)>0 and max(ref)<151643 and len(orig)+1==lengths[slot],'train_target')
            actual[slot]=len(ref)+1
            digest.update(json.dumps([slot,ref]).encode())
            if len(unit[1])==1:
                stats['single']+=1
                stats['score_len_diff']+=len(ref)!=scores[unit[1][0]]
            stats['old_api_diff']+=orig!=t0.encode(s,add_special_tokens=False)
            stats['real_api_diff']+=v.ids!=ref
            if orig!=ref:
                k='A' if kind==z.A else 'B' if kind==z.B else 'other'
                step=index[slot];changed=(len(orig)!=len(ref))
                stats['different_'+k]+=1;stats['length_'+k]+=changed
                stats['weight_nonunit']+=w[slot]!=1.
                stats['mask']+=unit[1][-1] in censor
                stats['len_through_897']+=changed and step<=897
                stats['id_through_800']+=step<=800
                deltas.append((step,slot,k,len(orig),len(ref)))
    events=[]
    for slot in order:
        _,kind,unit,s=rows[-slot-1]
        raw=meta[unit[1][0]-1];d=a.DUR[slot];call=kind in (z.A,z.B)
        events.append(z.Item(slot,'A' if kind==z.A else 'B' if kind==z.B else 'other',raw[2] if call else d,
           d,d+sum(cv.edges(slot,d))/16000,len(raw[4]) if call else 0,actual[slot],unit[1][-1] in censor))
    ww,report=z.design(events)
    changed=[index[i] for i in w if w[i]!=ww[i]]
    d=sorted(i for i,k,g,m,n in deltas if m!=n)
    summary=dict(old=describe(t0),real=describe(tok),rows=len(rows),counts=dict(stats),checksum=stamp(sorted(deltas)),
        ids=digest.hexdigest(),length_sha=stamp(sorted(actual.items())),first_steps=d[:10],
        first_weight_step=min(changed,default=None),weight_diffs=len(changed),schedule=z.ORDER_SHA,
        old_balance=a.sha(z.CHECK/'summary.json'),new_all=report['summary']['all'],checks=report['checks'],
        call_redesign_equal=all(report['summary'][k]==a.read_obj(z.CHECK/'summary.json')['summary'][k] for k in ['A','B','calls','b_share']),
        code=a.sha(__file__))
    return summary,actual,report
def main():
    os.umask(0o077)
    need(P.cwd()==z.ROOT and not os.environ.get('CUDA_VISIBLE_DEVICES') and __debug__,'cpu')
    ref=z.verify_inputs();byid=z.read_authorized()
    meta=a.read_obj(P('runs/R02_audit/train_private.json'))
    plan,counts=cv.cover(byid,meta,z.STEPS*z.BS,z.SEED)
    rows=[];a.DUR={}
    for j,t in enumerate(plan):
        ids=t[1];kind=byid[ids[0]][1] if len(ids)==1 else t[0]
        rows.append((-j-1,kind,t,rp.assemble(t,byid)))
        a.DUR[-j-1]=rp.duration(t,meta)
    censor={i for i,r in byid.items() if r[1]=='luyin' and len(r[3].strip())==20 and not cv.end(r[3].strip())}
    w,lengths,order,pre=z.compile_plan(rows,meta,plan,censor,ref)
    need(pre==a.read_obj(z.CHECK/'summary.json'),'original')
    tok=AutoProcessor.from_pretrained(str(a.BASE),fix_mistral_regex=True,local_files_only=True).tokenizer
    result,_,report=audit(rows,tok,order,w,lengths,censor,meta)
    OUT.mkdir(mode=0o700,exist_ok=True)
    z.bind(OUT/'redesign.json',report);z.bind(OUT/'summary.json',result)
    print(a.encode(result))
if __name__=='__main__': main()
