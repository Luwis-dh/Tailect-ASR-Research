"""Audit a cross-recording anchor without exposing records."""
from seeds8 import *
from wave8 import norm_wave
def inspect():
    x=prep(True);m,g,audio,learn,block=map(x.get,('m','g','audio','learn','block'))
    augment=set(map(int,open(ROOT8/'augment.ids')))
    roles={z['origin']:k for k in ('core','cut','general','reserve') for z in rows(ROOT8/(k+'.gold.jsonl'))}
    tags={z['origin']:z['cohort'] for k in ('core','cut','general','reserve') for z in rows(ROOT8/(k+'.gold.jsonl'))}
    roles.update({z['origin']:k+'-seed' for k in ('core','cut','reserve') for z in rows(ROOT8/(k+'.evidence.jsonl'))})
    details=[]
    for item in rows(ROOT8/'wave8.private.jsonl'):
        i,j,d=item['a'],item['b'],item['shift']
        a=sound(audio[i],m[i][3]);b=sound(audio[j],m[j][3])
        y=a[max(0,-d):min(len(a),len(b)-d)]
        z=b[max(0,d):min(len(b),len(a)+d)]
        assert len(y)==len(z)
        n=len(y)//800
        y1=y[:n*800].reshape(n,800);z1=z[:n*800].reshape(n,800)
        y1=y1-y1.mean(1,keepdims=True);z1=z1-z1.mean(1,keepdims=True)
        corr=(y1*z1).sum(1)/np.maximum(np.linalg.norm(y1,axis=1)*np.linalg.norm(z1,axis=1),1.e-9)
        power=np.minimum(y1.std(1),z1.std(1))
        data=dict(panel=roles[i],cohort=tags.get(i),source=m[i][1],against=m[j][1],same_group=g[i]==g[j],history=j in block,learn=j in learn,new_augment=j in augment,entire_corr=round(compare(a,b),5),alignment_corr=round(float(norm_wave(y)@norm_wave(z)),5),max_corr=round(float(max(corr)),5),secs_99=round(float(np.sum((corr>=.99)&(power>=.003))*.05),3),secs_90=round(float(np.sum((corr>=.9)&(power>=.003))*.05),3))
        details.append(data);print('[DETAIL]',data)
    json8('wave.detail.json',details)
if __name__=='__main__':inspect()
