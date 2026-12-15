"""Protocol checks without a UI, no real votes."""
import json,threading,http.client,hashlib,io,wave,sys,os
import server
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
 req('/api/next',403,{'Host':'invalid'})
 req('/api/next',403,{'Origin':'http://127.0.0.1:6006'})
 req('/api/next',403,{'Sec-Fetch-Site':'cross-site'})
 req('/audio/../../x.wav',404)
 req('/feedback.sqlite3',404);req('/cards.json',404)
 a=json.loads(req('/api/next'))
 assert set(a)=={'id','seconds','source','a','b','model_a','model_b','ref','csrf','done','total'}
 path='/audio/'+a['id']+'.wav';raw=req(path)
 assert req(path,206,{'Range':'bytes=0-43'})==raw[:44]
 assert req(path,206,{'Range':'bytes=1-'})==raw[1:]
 req(path,416,{'Range':'bytes=555555555-'})
 with wave.open(io.BytesIO(raw)) as audio:assert abs(audio.getnframes()/audio.getframerate()-a['seconds'])<0.001
 if temp:
  hdr={'Content-Type':'application/json','Origin':base,'Sec-Fetch-Site':'same-origin','X-CSRF':a['csrf']}
  vote={'id':a['id'],'choice':'a','tags':['土话','已看参考'],'note':'模拟反馈'}
  req('/api/vote',403,{},vote)
  req('/api/vote',403,dict(hdr,Origin='https://invalid'),vote)
  req('/api/vote',422,hdr,dict(vote,note='x'*201))
  req('/api/vote',422,hdr,dict(vote,tags=['bad']))
  for choice in ('a','b','neither','both','unsure','skip','undo'):
   assert json.loads(req('/api/vote',200,hdr,dict(vote,choice=choice)))['ok']
  assert json.loads(req('/api/next?focus='+a['id']))['id']==a['id']
  assert json.loads(req('/api/next'))['done']==0
  for q in server.load().values():
   with wave.open(io.BytesIO(server.sound(q))) as f:assert abs(f.getnframes()/f.getframerate()-q['seconds'])<.001
 print('OK','temporary' if temp else 'live',a['total'],'cards',len(raw),'bytes')
if __name__=='__main__':
 if '--live' in sys.argv:check(6016,False)
 else:
  s=server.serve(0,':memory:');t=threading.Thread(target=s.serve_forever,daemon=True);t.start()
  try:check(s.server_port,True)
  finally:s.shutdown();s.server_close();t.join()
