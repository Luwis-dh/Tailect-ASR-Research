"""Conditional replay on already-used R07 recordings, disentangling four sources of drift.

No old file or weight is mutated. All patches are scoped to this process. Use flock R06/gpu.lock.
"""
from drift8 import *
sys.path.insert(0,str(A))
from autoword import Engine
from isolate8 import waves
import engine
import torch.nn.functional as F
import types,math

def displacement(a,b):
    assert a.shape==b.shape
    a=a.float();b=b.float()
    q=(a!=b)
    return dict(neq=int(q.sum()),rows=int(q.any(-1).sum()),
       rel=round(float((a-b).norm()/a.norm().clamp_min(1e-8)),8),
       cosine=round(float(F.cosine_similarity(a,b).mean()),8),
       peak=round(float((a-b).abs().max()),7))
def diff(a,b):
    out={}
    for layer,l,r in [('L8',0,1024),('L12',1024,2048),('L16',2048,3072),('L22',3072,4096),('out',4096,6144)]:
        out[layer]=displacement(a[:,l:r],b[:,l:r])
    return out
class Run:
    def __init__(self):
        self.e=Engine()
        self.r=r=self.e.router
        self.t=r.t
        self.oldwords=r.words
        self.orig=self.t.get_audio_features
        self.fe=self.e.w.processor.feature_extractor
    def encode(self,mel):
        lens=[a.size(1) for a in mel]
        mask=torch.arange(max(lens))[None,:]<torch.tensor(lens)[:,None]
        x=torch.nn.utils.rnn.pad_sequence([a.T for a in mel],batch_first=True).transpose(1,2).contiguous()
        z=[]
        hooks=[self.t.audio_tower.layers[i].register_forward_hook(lambda _,args,out:z.append(out[0])) for i in (7,11,15,21)]
        try:y=self.r.fn(x.cuda().bfloat16(),feature_attention_mask=mask.int().cuda())
        finally:
            for hook in hooks:hook.remove()
        t=torch.cat(z+[y],dim=-1)
        assert t.dtype==torch.bfloat16 and t.shape[1]==6144
        return t.split([count(v) for v in lens])
    def decode(self,xs,index,kind,fixed=None,whole=False,router_full=False):
        """If fixed=None, run the original engine. Otherwise inject a specific encoder result."""
        r=self.r
        r.words=self.oldwords if kind=='R07' else []
        r.last=[]
        if fixed is not None:
            def replay(t,input_features,feature_attention_mask=None,audio_feature_lengths=None):
                lens=[count(v) for v in feature_attention_mask.sum(-1).long().tolist()]
                assert lens==[len(fixed[index])] and len(xs)>=1 and not whole
                if r.words:
                    if router_full:
                        r.listen(torch.cat([f[:,2048:] for f in fixed]),list(map(len,fixed)))
                        for key in ('mask','loc_key','local','at','ct','audio','progress','cache'):
                            v=getattr(r,key)
                            assert len(v)==len(xs)
                            setattr(r,key,v[index:index+1].contiguous())
                        r.sizes=lens
                    else:r.listen(fixed[index][:,2048:].contiguous(),lens)
                return fixed[index][:,4096:].contiguous()
            self.t.get_audio_features=types.MethodType(replay,self.t)
        try:
            a=self.e.batch(xs if whole else [xs[index]],diagnostic=True)
            row=a[index] if whole else a[0]
            assert row['status']=='ok',row['status']
            seq=row['token_ids']
            m=dict(text=h(norm(row['hyp']).encode()),tokens=seq,confidence=[round(x,6) for x in row['prob']])
            if r.words:
                hits=r.events(a,True)[index if whole else 0]
                m['changed']=[(x['step'],x['word']) for x in hits if x['used']]
            return m
        finally:
            self.t.get_audio_features=self.orig
            r.words=self.oldwords
    def demo(self):
        clips=dict(waves());xs=list(clips.values())
        ms=[feat(self.fe,[x])[0] for x in xs]
        mb=feat(self.fe,xs)
        ss=[self.encode([z])[0] for z in ms]
        sb=self.encode(ms)
        bs=[self.encode([z])[0] for z in mb]
        bb=self.encode(mb)
        demo={}
        for i,k in enumerate(clips):
            flipped=feat(self.fe,[x if j==i else x[::-1].copy() for j,x in enumerate(xs)])
            same=self.encode(flipped)[i]
            demo[k]={'mel':details(ms[i],mb[i]),'flip_inputs_identical':bool(torch.equal(flipped[i],mb[i])),
                     'reversed_others':diff(bb[i],same),'solo_vs_batch':diff(ss[i],bb[i]),
                     'mel_only':diff(ss[i],bs[i]),'pack_only':diff(ss[i],sb[i]),
                     'repeat':diff(ss[i],self.encode([ms[i]])[0])}
        return demo
    def do(self,e):
        xs=[engine.read_audio(z['audio']) for z in e['ls']]
        assert not any(engine.silence_or_noise(x) for x in xs)
        i=e['ix']
        mb=feat(self.fe,xs);ms=feat(self.fe,[xs[i]])[0]
        d=details(ms,mb[i])
        assert d['tokens_s']==d['tokens_b']
        bb=self.encode(mb)
        same_mel=bool(torch.equal(ms.bfloat16(),mb[i].bfloat16()))
        ss=self.encode([ms])[0]
        bs=self.encode([mb[i]])[0] if not same_mel else ss
        sb=self.encode([ms if j==i else l for j,l in enumerate(mb)])[i] if not same_mel else bb[i]
        efx={'mel':d,'combined':diff(ss,bb[i]),'mel_only':diff(ss,bs),'pack_only':diff(ss,sb)}
        def patch(x):
            z=list(bb);z[i]=x;return z
        for name in ('V51','R07'):
            z={}
            z['SSSS']=self.decode(xs,i,name,patch(ss))
            z['BSSS']=self.decode(xs,i,name,patch(bs)) if not same_mel else z['SSSS']
            z['SBSS']=self.decode(xs,i,name,patch(sb))
            z['BBSS']=self.decode(xs,i,name,bb) if not same_mel else z['SBSS']
            z['BBBS']=self.decode(xs,i,name,bb,router_full=True) if name=='R07' else z['BBSS']
            z['BBBB']=self.decode(xs,i,name,None,whole=True)
            for key,s in [('SSSS','old_s'),('BBBB','old_b')]:
                z[key]['reproduced']=z[key]['text']==h(norm(e[s][name]).encode())
            efx[name]=z
        efx.update(id=e['id'],legacy_changed=e['changed'],part=e['part'],index=i,batch=e['group'])
        return efx
@torch.inference_mode()
def go(start,stop):
    t=time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.27)
    selected=select()
    print('[START]',start,stop,len(selected),torch.cuda.mem_get_info())
    run=Run()
    if start==0:
        d=run.demo()
        print('[DEMO]',write8('driftdemo8.json',d))
    for j,e in enumerate(selected):
        if not start<=j<stop:continue
        name=f'factor8_{j:02d}.json'
        if (HERE/name).exists():
            prior=json.loads((HERE/name).read_text('utf8'))
            assert prior['id']==e['id'] and prior['source']==h(Path(__file__).read_bytes())
            print('[RESUME]',j);continue
        d=run.do(e);d['source']=h(Path(__file__).read_bytes())
        write8(name,d)
        print('[PROGRESS]',j,'reproduced',[
          ''.join('Y' if d[k][p]['reproduced'] else 'N' for p in ['SSSS','BBBB']) for k in ['V51','R07']],
          'elapsed',round(time.perf_counter()-t,2),'peak MiB',torch.cuda.max_memory_allocated()//2**20)
        if time.perf_counter()-t>128:
            print('[BOUND] resume at',j+1)
            break
    print('[DONE]',start,stop,round(time.perf_counter()-t,2))
if __name__=='__main__':go(*map(int,sys.argv[1:3]))
