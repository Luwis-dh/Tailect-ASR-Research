from evaluate import *
from rival import *
bank=original_bank()
scores=[];refs=[]
for part in DEV:
    a=data(part)
    assert np.allclose(a["keys"],bank["gram"],atol=.001)
    scores.append(aggregate(a,bank))
    refs.append(truth(part,a))
    print(part)
    compare(scores[-1],refs[-1])
sc,ref=combine(scores,refs)
print("combined")
compare(sc,ref)
print("raw 0.60",actions(sc["raw"],ref,.60))
y,take,other,foil,natural=ref
for k in ("raw","cut","mix"):
    s=sc[k]
    for name,p in (("heard",y&take),("missed",y&~take),("near",other&foil),("absent",other)):
        if p.any():print(k,name,np.percentile(s[p],[0,10,25,50,75,90,95,99,99.9,100]).round(3))
