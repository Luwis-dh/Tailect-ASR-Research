"""Generate a coarse Mandarin fallback for *proposals*. This never labels Tiantai pronunciations.
ICU Han-Latin on the host. No network, no third-party service, no per-user text.
"""
from pathlib import Path
import ctypes as ct,ctypes.util,sys,re,json,unicodedata,hashlib
R=Path(__file__).resolve().parents[1]
def make():
 name=ct.util.find_library('icui18n')
 if name is None:raise RuntimeError('ICU required only at table creation')
 lib=ct.CDLL(name);suf='_'+name.split('.')[-1]
 def bind(fn,ret,params):
  f=getattr(lib,fn+suf,None) or getattr(lib,fn);f.restype=ret;f.argtypes=params;return f
 P=ct.c_void_p;I=ct.c_int32;ip=ct.POINTER(I)
 initiate=bind('utrans_openU',P,[P,I,I,P,I,P,ip])
 work=bind('utrans_transUChars',None,[P,P,ip,I,I,ip,ip])
 close=bind('utrans_close',None,[P])
 code=I();form='Han-Latin'
 tok=initiate(form.encode('utf-16-le'),len(form),0,None,0,None,ct.byref(code))
 if code.value>0 or not tok:raise RuntimeError(('init',code.value))
 mapping={}
 try:
  for j in range(0x4e00,0xa000,128):
   cs=[chr(i) for i in range(j,min(j+128,0xa000))];s='|'.join(cs)
   buf=ct.create_string_buffer(s.encode('utf-16-le'),32768)
   n,end=I(len(s)),I(len(s));code=I()
   work(tok,buf,ct.byref(n),16384,0,ct.byref(end),ct.byref(code))
   if code.value>0:raise RuntimeError(('transliteration',code.value))
   out=buf.raw[:n.value*2].decode('utf-16-le')
   for c,a in zip(cs,out.split('|'),strict=True):
    syl=''.join(x for x in unicodedata.normalize('NFD',a.lower()) if 'a'<=x<='z')
    if syl:mapping[c]=syl
 finally:close(tok)
 print('[ICU]',name,len(mapping),[mapping.get(c) for c in '柚油妈马'])
 assert mapping['柚']==mapping['油']=='you'
 return mapping
if __name__=='__main__':
 x=make();p=R/'models/outline8.json'
 b=json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
 if not p.exists():p.write_bytes(b)
 assert p.read_bytes()==b
 print('[OUTPUT]',len(b),hashlib.sha256(b).hexdigest())

