"""Protocol checks without a UI, no real votes."""
import json,threading,http.client,hashlib,io,wave,sys,os
import server3 as server
def check(port,temp):
 base='http://127.0.0.1:'+str(port)
 def req(path,expect=200,headers=None,body=None,verb=None):
  c=http.client.HTTPConnection('127.0.0.1',port,timeout=8)
  c.request(verb or ('POST' if body is not None else 'GET'),path,body=server.pack(body) if body is not None else None,headers=headers or {})
  r=c.getresponse();b=r.read();c.close()
  assert r.status==expect,(r.status,expect)
  assert r.getheader('Cache-Control')=='no-store, private'
  return b
 assert b'/listen' in req('/')
 assert b'/api/next' in req('/listen')
 for site in ('cross-site','same-site'):
  nav={'Sec-Fetch-Site':site,'Sec-Fetch-Mode':'navigate','Sec-Fetch-Dest':'document'}
  req('/',200,nav);req('/listen',200,nav)
  req('/listen',403,dict(nav,Origin="https://external.invalid"))
  req('/api/next',403,nav)
  req('/listen',403,{**nav,'Sec-Fetch-Dest':'iframe'})
 req('/api/next',403,{'Host':'invalid'})
 req('/api/next',403,{'Origin':'http://127.0.0.1:6006'})
 req('/api/next',403,{'Sec-Fetch-Site':'cross-site'})
 req('/audio/../../x.wav',404)
 req('/feedback.sqlite3',404);req('/cards.json',404)
 cfg=json.loads(req('/api/sets'))
 assert cfg['default']=='initial' and cfg['sets']
 req('/api/sets',403,nav)
 req('/api/next?set=void_01',404)
 for z in cfg['sets']:
  w=json.loads(req('/api/next?set='+z['key']))
  assert w['set']==z['key'] and w['total']==z['total']
  if not w.get('finished'):
   assert 'ref' not in w and 'model_a' not in w
   req('/audio/'+w['id']+'.wav',206,{'Range':'bytes=0-40'})
 a=json.loads(req('/api/next'))
 if a.get('finished'):
  assert not temp and a['total']==a['done']
  print('OK live complete',a['total'])
  return
 assert set(a)=={'id','seconds','source','a','b','revealed','set','csrf','done','total'}
 path='/audio/'+a['id']+'.wav';raw=req(path)
 req(path,403,nav)
 assert req(path,206,{'Range':'bytes=0-43'})==raw[:44]
 assert req(path,206,{'Range':'bytes=1-'})==raw[1:]
 req(path,416,{'Range':'bytes=555555555-'})
 with wave.open(io.BytesIO(raw)) as audio:assert abs(audio.getnframes()/audio.getframerate()-a['seconds'])<0.001
 if temp:
  hdr={'Content-Type':'application/json','Origin':base,'Sec-Fetch-Site':'same-origin','X-CSRF':a['csrf']}
  vote={'id':a['id'],'choice':'a','tags':['土话','已看参考'],'note':'模拟反馈'}
  k={'id':a['id'],'set':a['set']}
  req('/api/reveal',422,hdr,dict(k,set='invalid'))
  req('/api/vote',422,hdr,dict(vote,set='invalid'))
  assert not a['revealed']
  req('/api/reveal',403,{},k)
  req('/api/reveal',403,dict(hdr,Origin='https://invalid'),k)
  req('/api/reveal',422,hdr,vote)
  assert set(json.loads(req('/api/reveal',200,hdr,k)))=={'model_a','model_b','ref'}
  assert json.loads(req('/api/next'))['revealed']
  rc=json.loads(req('/api/vote',200,hdr,dict(vote,tags=[])))['receipt']
  assert '已看参考' in json.loads(s.store.db.execute('SELECT tags FROM votes WHERE id=?',(a['id'],)).fetchone()[0])
  req('/api/vote',403,{},vote)
  req('/api/vote',403,dict(hdr,Origin='https://invalid'),vote)
  req('/api/vote',422,hdr,dict(vote,note='x'*201))
  req('/api/vote',422,hdr,dict(vote,tags=['bad']))
  req('/api/vote',409,hdr,vote)
  req('/api/vote',409,hdr,dict(vote,choice='undo'))
  req('/api/vote',409,hdr,dict(vote,choice='undo',receipt='0'*48))
  req('/api/vote',200,hdr,dict(vote,choice='undo',receipt=rc))
  for choice in ('a','b','neither','both','unsure','skip'):
   ack=json.loads(req('/api/vote',200,hdr,dict(vote,choice=choice)))
   assert ack['ok'] and len(ack['receipt'])==48
   req('/api/vote',409,hdr,dict(vote,choice='undo',receipt=rc))
   req('/api/vote',200,hdr,dict(vote,choice='undo',receipt=ack['receipt']))
  assert json.loads(req('/api/next?focus='+a['id']))['id']==a['id']
  assert json.loads(req('/api/next'))['done']==0
  for q in s.store.items.values():
   with wave.open(io.BytesIO(server.sound(q))) as f:assert abs(f.getnframes()/f.getframerate()-q['seconds'])<.001
 print('OK','temporary' if temp else 'live',a['total'],'cards',len(raw),'bytes')
if __name__=='__main__':
 if '--live' in sys.argv:check(6016,False)
 else:
  s=server.serve(0,':memory:');t=threading.Thread(target=s.serve_forever,daemon=True);t.start()
  try:check(s.server_port,True)
  finally:s.shutdown();s.server_close();t.join()
