import hashlib,json
from pathlib import Path as P
folder=P(__file__).resolve().parents[2]/'06_实验记录'/'R03'/'blind_words'
def digest(f):return hashlib.sha256((folder/f).read_bytes()).hexdigest()
def main():
    notes={};files={}
    draw=json.loads((folder/'draw.json').read_bytes())
    for h in 'ABC':
        f=h+'.json'
        rec=json.loads((folder/f).read_bytes())
        assert len(rec)==17
        files[f]=digest(f)
        for k,v in rec.items():
            assert isinstance(v,str) and v.strip()
            notes.setdefault(k,{})[h]=v
    assert set(notes)=={x['alias'] for x in draw['cards']} and len(notes)==42
    assert sum(len(r)>1 for r in notes.values())==9
    sha=lambda data:hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    proof=dict(files=files,draw=digest('draw.json'),records={k:sha(v)for k,v in notes.items()})
    assert not (folder/'panel.json').exists()
    f='R03_words_observation.json'
    with (folder/f).open('x',encoding='utf8') as g:json.dump(proof,g,sort_keys=True)
    print(files,digest(f))
if __name__=='__main__':main()
