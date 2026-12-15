"""If a future cache is empty, recover the two small, pinned JSON files without touching another download."""
import hashlib,uuid
from urllib.request import Request,urlopen
from resume import HERECACHE,BASE,PIN,REV,REPO,publish

def obtain(name):
    if name not in {'config.json','preprocessor_config.json'}:
        raise ValueError(name)
    n,h=PIN['FILES'][name]
    for p in (BASE/name,HERECACHE/name):
        if PIN['check'](p):
            print('[REUSE]',name,h)
            return
    dest=HERECACHE/name
    if dest.exists():
        raise FileExistsError(name+' exists, leaving this unverified file untouched')
    for host in ('huggingface.co','hf-mirror.com'):
        try:
            url='https://'+host+'/'+REPO+'/resolve/'+REV+'/'+name
            with urlopen(Request(url,headers={'Accept-Encoding':'identity'}),timeout=25) as r:
                data=r.read(n+1)
                if r.status!=200 or len(data)!=n or hashlib.sha256(data).hexdigest()!=h:
                    raise ValueError('Invalid metadata response')
        except Exception as exc:
            print('[RETRY]',host,type(exc).__name__)
            continue
        tmp=HERECACHE/('metadata_'+uuid.uuid4().hex)
        with tmp.open('xb') as f:
            f.write(data)
        publish(tmp,dest)
        if not PIN['check'](dest):
            raise ValueError(name+' SHA-256 mismatch')
        print('[VERIFIED]',name,h)
        return
    raise RuntimeError(name+' unavailable, rerun to retry')

if __name__=='__main__':
    HERECACHE.mkdir(exist_ok=True,parents=True)
    for s in ('config.json','preprocessor_config.json'):
        obtain(s)
