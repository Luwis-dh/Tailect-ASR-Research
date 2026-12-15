"""All-pairs Levenshtein at 80% similarity + exact excerpt overlap."""
from build import *
from rapidfuzz.distance import Levenshtein
import rapidfuzz
from rapidfuzz import process
import numpy as np
def main():
    os.umask(0o077)
    allow=ids(AUD/'train.ids')
    g=load(ROOT/'gold.jsonl')
    t=[x for x in json.loads((AUD/'train_private.json').read_text()) if x[0] in allow]
    refs=[norm(x['ref']) for x in g]
    train=[x[4] for x in t]
    # No candidate pruning. Distinct excerpts found by exhaustive k-gram lookup.
    sims=process.cdist(refs,train,scorer=Levenshtein.normalized_similarity,workers=2,dtype=np.float64)
    index=defaultdict(set)
    for i,r in enumerate(refs):
        for k in (6,12):
            for j in range(len(r)-k+1):index[r[j:j+k]].add(i)
    overlap=[{} for _ in refs]
    for p,r in enumerate(train):
        for k in (6,12):
            for j in range(len(r)-k+1):
                for i in index.get(r[j:j+k],()):
                    if k==12 or len(refs[i])>=6 and refs[i] in r:
                        overlap[i][p]=k
    out=[]
    for i,x in enumerate(g):
        p=int(sims[i].argmax())
        strength=float(sims[i,p]);tags=[]
        if strength==1:tags.append('exact')
        elif strength>=.8:tags.append('near80')
        if overlap[i]:tags.append('excerpt')
        out.append(dict(id=x['id'],stratum=tags[0] if tags else 'distinct',tags=tags,similarity=strength,nearest=t[p][0],nearest_src=t[p][1],excerpt_ids=sorted(t[j][0] for j in overlap[i]),short=len(refs[i])<6))
    save(ROOT/'near.jsonl',out)
    report=dict(inputs=fsha(ROOT/'inputs.jsonl'),gold=fsha(ROOT/'gold.jsonl'),allow=fsha(AUD/'train.ids'),code=fsha(P(__file__)),rapidfuzz=rapidfuzz.__version__,result=fsha(ROOT/'near.jsonl'),n_train=len(train))
    for s in ('validation','long_train'):
        z=[x for x in out if x['id'].startswith(s)]
        report[s]=dict(strata=Counter(x['stratum'] for x in z),tags=Counter(a for x in z for a in x['tags']),short=sum(x['short'] for x in z))
    (ROOT/'near_summary.json').write_text(line(report));print(line(report))
if __name__=='__main__':main()
