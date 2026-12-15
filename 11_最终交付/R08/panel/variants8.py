"""Independent script variants, lexical contact bounds and demonstration controls.
Read reference metadata only. ICU tables are computed for the fixed CJK block with no corpus strings as input.
This does not identify Tiantai pronunciation, dialect synonyms or speech content.
"""
from reread8 import *
from aliases8 import lookup
import subprocess,random
ICU_PROGRAM=r'''
class Transliterate:
    def __init__(self,variant):
        import ctypes as c,ctypes.util
        name=c.util.find_library('icui18n');self.name=name
        lib=c.CDLL(name);ver=name.rsplit('.',1)[-1]
        def call(fn,ret,*args):
            fn=getattr(lib,fn+'_'+ver);fn.argtypes=args;fn.restype=ret;return fn
        i=c.c_int32;pi=c.POINTER(i);v=c.c_void_p
        self.c=c
        cr=call('utrans_openU',v,v,i,i,v,i,v,pi)
        self.run=call('utrans_transUChars',None,v,v,pi,i,i,pi,pi)
        self.close=call('utrans_close',None,v)
        s=i(0);t=variant.encode('utf-16-le')
        self.obj=cr(t,len(t)//2,0,None,0,None,c.byref(s));assert self.obj and s.value<=0
    def __call__(self,x):
        c=self.c
        x=x.encode('utf-16-le');n=c.c_int32(len(x)//2);l=c.c_int32(n.value)
        st=c.c_int32(0);out=c.create_string_buffer(x,160+len(x)*10)
        self.run(self.obj,out,c.byref(n),len(out)//2,0,c.byref(l),c.byref(st))
        assert st.value<=0
        return out.raw[:2*n.value].decode('utf-16-le')
    def done(self):self.close(self.obj)

import json
out={}
for mode in ['Traditional-Simplified','Simplified-Traditional','Han-Latin']:
    f=Transliterate(mode);d={}
    for j in range(0x4e00,0xa000,96):
        s=''.join(chr(c) for c in range(j,min(0xa000,j+96)))
        t=f('|'.join(s)).lower().split('|')
        assert len(t)==len(s)
        d.update(zip(s,t))
    out[mode]=d
    f.done()
print(json.dumps(out,ensure_ascii=False))
'''
def chars8():
    env=dict(os.environ)
    # The instance's Conda C++ runtime predates the host ICU library.
    # Only this small isolated helper needs the licensed host runtime, and it reads no project files.
    env['LD_PRELOAD']='/usr/lib/x86_64-linux-gnu/libstdc++.so.6'
    data=subprocess.check_output([sys.executable,'-IB','-c',ICU_PROGRAM],env=env,stderr=subprocess.DEVNULL)
    modes=json.loads(data)
    d=modes.pop('Han-Latin')
    def strip(s):
        return ''.join(ch for ch in unicodedata.normalize('NFD',s) if 'a'<=ch<='z')
    for name,a in [('single_tonal',d),('single_bare',{k:strip(v) or k for k,v in d.items()})]:
        symbols={v:chr(0xf0000+j) for j,v in enumerate(sorted(set(a.values())))}
        modes[name]={c:symbols[v] for c,v in a.items()}
    return {k:str.maketrans(v) for k,v in modes.items()}
def synonyms8(txt,sets):
    aliases=defaultdict(set)
    for k,t in lookup().items():
        for w,seq in t.items():
            f={w}
            for x in seq:
                if x==w:continue
                if CJK.fullmatch(x):f.add(x)
                else:aliases[w].add(x)
            for member in f:aliases[member]|=f-{member}
    def group(words):
        a=Counter(n=len(words))
        for w in words:
            choices=aliases[w];a['listed']+=bool(choices)
            a['possibly_seen']+=any(re.search(rx,txt) for rx in choices)
            a['multi_only_seen']+=any(re.search(rx,txt) for rx in choices if len(rx)>=2)
        return dict(a)
    return {k:group(v) for k,v in sets.items()}
def combinations8(words,recs):
    allwords=set.union(*words.values());t='\n'.join(recs)
    units=set.union(*map(set,allwords))
    cnt=Counter()
    for s in recs:cnt.update(set(s)&units)
    bigrams={w[j:j+2] for w in allwords for j in range(len(w)-1)}
    observed={w for w in bigrams if w in t}
    def group(wset):
        a=Counter(n=len(wset))
        chars=sorted(set.union(*map(set,wset)))
        samples=sorted(cnt[c] for c in chars)
        a.update(chars=len(chars),min_char_rows=min(samples),median_char_rows=samples[len(samples)//2],
                 absent_chars=sum(i==0 for i in samples),frequent_100=sum(i>=100 for i in samples))
        for w in wset:
            a['all_chars']+=all(cnt[c]>0 for c in w)
            a['each_at_least_20']+=all(cnt[c]>=20 for c in w)
            a['each_at_least_100']+=all(cnt[c]>=100 for c in w)
            if len(w)>2:
                a['longer']+=1
                a['all_bigrams']+=all(w[j:j+2] in observed for j in range(len(w)-1))
                a['any_bigram']+=any(w[j:j+2] in observed for j in range(len(w)-1))
                a['long_substring']+=int(w[:-1] in t or w[1:] in t)
        return a
    return {k:group(q) for k,q in words.items()}
def permutations8(sets):
    out={}
    for part in ('core','cut','reserve'):
        w=sets[part]
        bank=sorted(w|SOLO)
        def counts(a):
            a=list(a)
            score=Counter()
            for i,b in enumerate(a):
                c=a[i-1]
                if b not in w:continue
                score.update(n=1,same_first=b[0]==c[0],same_last=b[-1]==c[-1],shared=bool(set(b)&set(c)),same_length=len(b)==len(c),other_factory=c in SOLO)
            return score
        out[part]=dict(alphabetical=counts(bank),hashed=counts(sorted(bank,key=lambda c:h('R08-fixed-swap8|'+c))))
    return out
def main8():
    expected,learned,aug,dev,act,val,raw,words=parse8()
    src=[raw_norm(row[3]) for row in act]
    refs=[expected[i]['ref'] for i,k,p,t in act]
    assert src==refs
    titles=dict(words)
    for key in ('core','cut'):
        ev=rows(ROOT8/(key+'.evidence.jsonl'))
        for q in sorted({z['kind'] for z in ev}):titles[key+'_'+q]={z['word'] for z in ev if z['kind']==q}
        flags=json.load(open(ROOT8/(key+'.aliases.private.json')))
        titles[key+'_strict']={w for w,z in flags.items() if z['no_fixed_contact']}
    body='\n'.join(src)
    out=dict(contact={},synonyms=synonyms8(body,titles),particles=combinations8(titles,src),swap=permutations8(words))
    for k,table in chars8().items():
        txt=body.translate(table)
        def cases(bag):
            n={w:txt.count(w.translate(table)) for w in bag}
            return dict(n=len(n),terms=sum(v>0 for v in n.values()),total=sum(n.values()),max=max(n.values()))
        out['contact'][k]={key:cases(v) for key,v in titles.items()}
    print('[SENSITIVITY]',json.dumps(out,sort_keys=True))
if __name__=='__main__':
    try:main8()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
