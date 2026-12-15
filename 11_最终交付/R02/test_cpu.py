import numpy as np, time
from engine import bounds,SR,render,combine
from transcribe import supervise

def fake(c,path):
    c.send(('loaded',)); c.send(('begin',0,2,0.,2.)); c.send(('result',dict(hyp='三点……不对，四点左右。',status='ok')))
    c.send(('begin',1,2,2.,4.));time.sleep(10)
def check():
    class Token:
        def decode(self,x,**kwargs):return ''.join(x)
    t=Token();cfg=dict(weak=.12,critical=.28)
    a=render(t,list('   三点，四点'),[1,1,1,.03,1,1,1,1],'ok',cfg)[0]
    assert a=='[不确定]三点，四点',a
    b=render(t,list('1'*12),[1]*12,'repeat',cfg)[0]
    assert b=='[不确定]'+'1'*12+'[听不清]',b
    for n in (1,320,32000,400000,400001,480000,480333,1767607,5200012):
        for x in [np.zeros(n,dtype='float32'),np.random.default_rng(n).normal(size=n).astype('float32')]:
            b=list(bounds(x))
            assert b[0][0]==0 and b[-1][1]==n and all(j[1]==k[0] for j,k in zip(b,b[1:]))
            assert all(0<q-p<=25*SR for p,q,_ in b)
    fake_out=supervise('fake',fake,load_limit=15,segment_limit=.5)
    assert not fake_out['complete'] and fake_out['error']=='timeout' and '不对，四点左右' in fake_out['text']
    print('PASS',fake_out['elapsed'])
if __name__=='__main__':check()
