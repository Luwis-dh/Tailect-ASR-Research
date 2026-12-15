"""Reject accidental label collisions EVEN across a synthetic replacement boundary."""
import hashlib,unicodedata
from native8 import R, MASK,getpart,digest
def key(w):return hashlib.sha256(w.encode('utf8')).hexdigest()
def blocklist():
 p=R/'panel/block197.sha256'
 assert digest(p)=='2b422361730c379078e82f290e0befc5d629826fb8cde47daa2c31af252d624b'
 a=set(p.read_text().split());assert len(a)==197
 a|={key(w) for w in MASK}
 for part in ('coldref','coldoldref'):
  a|={key(r['word']) for r in getpart(part)}
 extra=R/'panel/blockwide361.sha256'
 assert digest(extra)=='dc92c653d2f9ff4b75ca08a421e1ddf21d42417a304c09b45cae1f677c991712'
 a|=set(extra.read_text().split())
 assert len(a)==636
 return a
def safe(s,blocked):
 a=''.join(t for t in unicodedata.normalize('NFKC',s).casefold() if t.isalnum())
 return not any(key(a[j:j+k]) in blocked for j in range(len(a)) for k in range(1,min(8,len(a)-j)+1))
def fingerprint(b):return key('\n'.join(sorted(b)))
