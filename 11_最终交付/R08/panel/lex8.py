"""Offline non-name dictionary membership only. The corpus never leaves the authorized host."""
import hashlib,json,re,sys,struct
from pathlib import Path
import importlib.util,importlib.metadata
def key8(word):
    return hashlib.sha256(('R08 vocab v1 '+word).encode('utf8')).digest()[:10]
def build(broad=False):
    root=Path(__file__).resolve().parent
    data=Path(importlib.util.find_spec('jieba').origin).parent/'dict.txt'
    lex={}
    for l in data.read_text(encoding='utf8').splitlines():
        w,f,t=l.split()
        if t not in ('n v a vn an i l d z ad s t b j idiom'.split()+('nz nrt nt ns nrfg eng ag ng vg dg u vd vi vq vz vn vshi vyou idiom y o r t'.split() if broad else [])):continue
        if not 2<=len(w)<=5 or not re.fullmatch(r'[\u4e00-\u9fff]+',w) or int(f)<(1 if broad else 10):continue
        if broad and t in {'ns','nrfg','nrt','nt','nz'}:continue
        h=key8(w);v=min(255,int(f).bit_length())
        assert h not in lex
        lex[h]=v
    a=b''.join(k+bytes([lex[k]]) for k in sorted(lex))
    out=root/('broad8.bin' if broad else 'lex8.bin')
    if out.exists():assert out.read_bytes()==a
    else:out.write_bytes(a)
    print('jieba',importlib.metadata.version('jieba'),'hash',hashlib.sha256(data.read_bytes()).hexdigest(),'size',len(lex),hashlib.sha256(a).hexdigest())
def lookup(broad=False):
    b=(Path(__file__).resolve().parent/('broad8.bin' if broad else 'lex8.bin')).read_bytes()
    assert len(b)%11==0
    l={b[i:i+10]:b[i+10] for i in range(0,len(b),11)}
    return lambda word:l.get(key8(word),0)
if __name__=='__main__':build('--broad' in sys.argv)
