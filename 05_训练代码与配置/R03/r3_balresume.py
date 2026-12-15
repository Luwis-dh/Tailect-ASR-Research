"""E5 correction confined to two precomputed length entries for unit-weight unmasked rows."""
import os,sys,hashlib,json
import r3_balance2 as z
from r3_balance2 import P,a,need
import r3_length as aud
TRAIN=P('runs/R03_E5')
AUDIT='480b313fa8c25bda03d55badc8177345255e0f804ed9ee91e88bf6b76c196f27'
NEW='b87a779b30f5d0cd47d8c6ea9799da7ee819a4020b939675f28d67d11b4ca070'
CK='b74afb2602b2f4824ac28efdd3539263d98016c57afeb6435f8966538c819203'
def check():
    need(__debug__ and z.ROOT==P.cwd(),'env')
    need(a.sha(aud.OUT/'summary.json')==AUDIT and a.sha(aud.OUT/'redesign.json')==NEW,'audit')
    fix=a.read_obj(aud.OUT/'summary.json')
    need(fix['code']==a.sha(aud.__file__) and fix['old_balance']==a.sha(z.CHECK/'summary.json') and
         fix['weight_diffs']==0 and fix['call_redesign_equal'] and all(fix['checks'].values()) and
         fix['first_steps']==[898,2342] and fix['counts']['id_through_800']==0,'proof')
    need(a.sha('logs/R03_E5train.log')=='468af52d8acb83ebcd206b20a7090936df8ad400d24f3b3c68c384b2c609e50e','failure_evidence')
    state=a.read_obj(TRAIN/'latest.json')
    need(state['step']>=800 and state['verified_reload'] and
         state['signature']=='1bc24d7d89c43a13ebd3eacb378ca9f30f201b13e953cf0a2ff71ec34c076025','checkpoint')
    if state['step']==800:
        ck=TRAIN/'checkpoints/step-00000800'
        need(a.sha(ck/'checksums.json')==CK and all(a.sha(ck/k)==v for k,v in state['hashes'].items()),'integrity')
    return fix
class Guard(z.Balanced):
    def make_data(self,args):
        need(args.resume=='latest','continuation')
        data,meta=super().make_data(args)
        self.raw_rows=data['train']
        return data,meta
    def attach(self,w,rank,layers):
        p=super().attach(w,rank,layers)
        fix=check()
        tok=w.processor.tokenizer
        need(aud.describe(tok)['pre']==fix['real']['pre'],'processor')
        rng=a.rng_state(False)
        try:
            actual={};digest=hashlib.sha256(); mismatch=[]
            for slot,kind,unit,s in self.raw_rows:
                ref=tok.encode(s,add_special_tokens=False)
                actual[slot]=len(ref)+1
                digest.update(json.dumps([slot,ref]).encode())
                if self.lengths[slot]!=actual[slot]:
                    need(kind not in (z.A,z.B) and self.weight[slot]==1 and unit[1][-1] not in self.censored,'correction_scope')
                    mismatch.append(self.order.index(slot)//z.BS+1)
            need(digest.hexdigest()==fix['ids'] and z.stamp(sorted(actual.items()))==fix['length_sha']
                    and sorted(mismatch)==fix['first_steps'],'runtime_actual')
            self.lengths=actual
            z.bind(TRAIN/'correction.json',dict(audit=AUDIT,redesign=NEW,ck800=CK,ids=fix['ids'],steps=sorted(mismatch),
                    wrapper=a.sha(__file__),launcher=a.sha('r3_balresume.sh'),base_code=a.sha(z.__file__)))
        finally:
            a.restore_rng(rng)
        print('[E5 FIX] all actual token IDs verified, weights and masks unchanged',flush=True)
        return p
if __name__=='__main__':
    os.umask(0o077)
    check()
    if sys.argv[1:]==['--checkonly']:
        print('[PASS] previous state and length proof')
    else:
        raise SystemExit(Guard('ce','R02_C1',z.SEED).run())
