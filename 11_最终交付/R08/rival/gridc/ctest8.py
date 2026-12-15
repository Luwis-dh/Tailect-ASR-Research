"""Tiny CPU shape, gradient and exclusion checks before GPU training. No audio is used."""
from ctrain8 import *
def main():
    torch.set_num_threads(2);torch.manual_seed(911)
    assert __debug__
    net=Grid().train()
    net.load_state_dict(check()['net'])
    s=Contrast.__new__(Contrast)
    s.device='cpu';s.whole=48
    s.refs=torch.randn(96,16,384)
    s.x=torch.randn(1500,384).half()
    s.edges=torch.tensor([[i,i+3,i+8,i+15] for i in range(48)])
    s.loc=torch.tensor([(i%96,40+i*8,25+i*8,55+i*8) for i in range(128)])
    s.one=list(map(chr,range(0x4e00,0x4e00+24)))
    s.duo=[q*2 for q in s.one];s.long=[q*3 for q in s.one]
    s.clips=[chr(0x4f00+i)*2 for i in range(56)]
    s.peers={q[0]:[q] for q in s.clips}
    s.closest={q:[] for q in s.clips+s.one+s.duo+s.long}
    s.real={q:[(48+i%48,[i])] for i,q in enumerate(s.one+s.duo+s.long)}
    s.crop={q:[(i%48,[72+i])] for i,q in enumerate(s.clips)}
    s.text=s.one+s.duo+s.long+s.clips
    for t in (27,45):
        data=s.batch(8158+t,48,t)
        assert data[2].shape==(48,t) and data[4].shape==(48,48)
        assert data[2][torch.arange(48),data[3]].all()
        loss,stats=step(net,data)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        assert torch.isfinite(stats).all() and norm>0
        note('[SMOKE]',t,stats.tolist())
    note('[PASS]')
if __name__=='__main__':main()
