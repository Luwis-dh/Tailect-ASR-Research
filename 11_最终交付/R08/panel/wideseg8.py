"""Lexical sensitivity only. Character runs, Jieba 0.42.1 frequency dynamic programming, no HMM."""
from pathlib import Path
import re,hashlib,math,struct,json
DICT=Path(__file__).parent/'widelex8.bin'
def token8(w):
    return hashlib.sha256(('wide8 word hash|'+w).encode()).digest()[:10]
def make_local():
    import jieba
    src=Path(jieba.__file__).parent/'dict.txt'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='7197c3211ddd98962b036cdf40324d1ea2bfaa12bd028e68faa70111a88e12a8'
    words=[(w,int(f)) for w,f,k in map(str.split,src.read_text('utf8').splitlines())]
    freq={token8(w):f for w,f in words if re.fullmatch(r'[\u4e00-\u9fff]+',w)}
    assert len(freq)==len({w for w,f in words if re.fullmatch(r'[\u4e00-\u9fff]+',w)})
    payload=struct.pack('<II',sum(v for w,v in words),max(len(w) for w,v in words))
    data=payload+b''.join(w+struct.pack('<I',freq[w]) for w in sorted(freq))
    if DICT.exists():assert DICT.read_bytes()==data
    else:
        with DICT.open('xb') as f:f.write(data)
    # Validate segmentation against the actual local package without creating its cache.
    segment=segmenter()
    actual=jieba.Tokenizer()
    actual.FREQ,actual.total=actual.gen_pfdict(src.open('rb'))
    actual.initialized=True
    cases=['天空飘过一朵云','我要去图书馆了','学一种新语言','一二三四五','今年的天气真好']
    cases+=[''.join(w for w,v in words[j:j+5]) for j in range(100,len(words)-10,3000)]
    checked=0
    for text in cases:
        if not re.fullmatch(r'[\u4e00-\u9fff]+',text):continue
        d=actual.get_DAG(text);route={};actual.calc(text,d,route)
        i=0;wanted=[]
        while i<len(text):
            j=route[i][1]+1;wanted.append((i,j));i=j
        assert segment(text)==wanted
        checked+=1
    print('[DICTIONARY]',len(freq),len(data),'validation',checked,'sha',hashlib.sha256(data).hexdigest())
def segmenter():
    p=DICT.read_bytes();den,maxwidth=struct.unpack('<II',p[:8]);assert den==60101967 and maxwidth==16
    rates={p[i:i+10]:struct.unpack('<I',p[i+10:i+14])[0] for i in range(8,len(p),14)}
    penalty=math.log(den)
    def split(text):
        n=len(text);tail=[(0.,n)]*(n+1)
        for i in range(n-1,-1,-1):
            choices=[]
            for j in range(i+1,min(n,i+maxwidth)+1):
                f=rates.get(token8(text[i:j]))
                if f:choices.append((math.log(f)-penalty+tail[j][0],j))
            tail[i]=max(choices) if choices else (-penalty+tail[i+1][0],i+1)
        out=[];i=0
        while i<n:
            j=tail[i][1];out.append((i,j));i=j
        return out
    return split
def boundaries(raw,word,segment):
    assert raw.count(word)==1
    run=next(a.group() for a in re.finditer(r'[\u4e00-\u9fff]+',raw) if word in a.group())
    i=run.index(word);j=i+len(word)
    spans=segment(run)
    if (i,j) in spans:return 'one'
    if any(a==i for a,b in spans) and any(b==j for a,b in spans):return 'multi'
    return 'partial'
if __name__=='__main__':make_local()
