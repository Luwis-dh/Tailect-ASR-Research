"""Additive localhost rounds. Existing cards, SQLite schema and vote receipts stay compatible."""
import os,secrets,re,json,sqlite3
from urllib.parse import urlsplit,parse_qs
import server2 as v
from server2 import HERE
class Sets(v.Store):
 def __init__(self,db):
  raw=v.load()
  super().__init__(db,raw.copy())
  self.initial=raw
  self.by={'initial':raw}
  self.names={'initial':'第一阶段 · V5.1 和 R02'}
  self.reload()
 def reload(self):
  with self.lock:
   known={x['pcm']:x for x in self.initial.values()}
   for f in sorted((HERE/'sets').glob('*.json')):
    if f.stem in self.by:continue
    q=json.loads(f.read_bytes())
    key=q['key']
    assert re.fullmatch('[a-z][a-z0-9_]{1,39}',key) and f.stem==key
    assert isinstance(q['name'],str) and 0<len(q['name'])<=48
    items={}
    for z in q['rows']:
     a=known[z['pcm']]
     assert all(a[t]==z[t] for t in ('local','ref','source','index','seconds'))
     assert re.fullmatch('[a-f0-9]{24}',z['id']) and z['id'] not in self.items and z['id'] not in items
     assert all(isinstance(z[t],str) and len(z[t])<=125 for t in ('a','b','model_a','model_b'))
     items[z['id']]=z
    assert 1<=len(items)<=len(known)
    self.by[key]=items;self.names[key]=q['name']
    self.items.update(items)
 def status(self):
  self.reload()
  with self.lock:
   ids={r[0] for r in self.db.execute('select id from votes')}
   keys=sorted(self.by,key=lambda s:(s=='initial',s),reverse=True)
   sets=[dict(key=k,name=self.names[k],done=len(set(self.by[k])&ids),total=len(self.by[k])) for k in keys]
   # No forced switch to a new comparison on restart.
   return dict(sets=sets,default='initial')
 def next(self,key,focus,skip):
  with self.lock:
   items=self.by.get(key)
   if not items:return None
   done={r[0] for r in self.db.execute('select id from votes') if r[0] in items}
   state=dict(done=len(done),total=len(items),set=key,csrf=self.key)
   ids=[k for k in items if k not in done]
   if not ids:return dict(state,finished=True)
   i=focus if focus in ids else next((k for k in ids if k!=skip),ids[0])
   q=items[i]
   opened={r[0] for r in self.db.execute('select id from opened')}
   prior=any(self.items[k]['pcm']==q['pcm'] for k in opened if k in self.items)
   return dict(state,source=v.SOURCE[q['source']],revealed=prior,**{t:q[t] for t in ('id','seconds','a','b')})
 def apply(self,path,d):
  if type(d)!=dict:return None
  key=d.pop('set','initial');i=d.get('id')
  if not isinstance(key,str) or not isinstance(i,str):return None
  with self.lock:
   if i not in self.by.get(key,{}):return None
   if path=='/api/reveal':return self.reveal(d)
   if d.get('choice') not in ('skip','undo') and isinstance(d.get('tags'),list):
    # Seeing the same reference in a previous round means it is no longer blind.
    seen={z[0] for z in self.db.execute('select id from opened')}
    pcm=self.items[i]['pcm']
    if any(self.items[k]['pcm']==pcm for k in seen if k in self.items) and '已看参考' not in d['tags']:
     d['tags'].append('已看参考')
   return self.post(d)
class Handler(v.Handler):
 def do_GET(self):
  if not self.ready():return self.answer(403)
  p=urlsplit(self.path)
  if p.path=='/listen':return self.answer(200,(HERE/'listen3.html').read_bytes(),'text/html; charset=utf-8')
  if p.path=='/api/sets':return self.obj(self.server.store.status())
  if p.path=='/api/next':
   fields=parse_qs(p.query)
   d=self.server.store.next(fields.get('set',['initial'])[0],fields.get('focus',[''])[0],fields.get('skip',[''])[0])
   if d is None:return self.answer(404)
   return self.obj(d)
  return super().do_GET()
 def do_POST(self):
  if not self.ready() or not secrets.compare_digest(self.headers.get('X-CSRF','').encode(),self.server.store.key.encode()):return self.answer(403)
  if self.path not in ('/api/vote','/api/reveal') or self.headers.get_content_type()!='application/json' or self.headers.get('Transfer-Encoding'):return self.answer(400)
  n=self.headers.get('Content-Length','')
  if not re.fullmatch('[0-9]{1,4}',n) or int(n)>4096:return self.answer(413)
  try:result=self.server.store.apply(self.path,json.loads(self.rfile.read(int(n))))
  except v.Conflict:return self.answer(409)
  except (ValueError,TypeError,UnicodeError):result=None
  if not result:return self.answer(422)
  self.obj(result)
def serve(port=6016,db=HERE/'feedback.sqlite3'):
 s=v.Loopback(('127.0.0.1',port),Handler);s.store=Sets(db)
 return s
sound=v.sound
pack=v.pack
load=v.load
if __name__=='__main__':
 s=serve()
 (HERE/'listener.pid').write_text(str(os.getpid()))
 print('[READY]',s.server_port,len(s.store.items),flush=True)
 s.serve_forever()
