"""Annotate only the listening examples with the actual active term, if any. No audio or transcripts in the exported file."""
from review7 import *
def run(part):
 g,plan,hy,state,layout,source=readset(part)
 files=json.load(open(D/('review7.'+part+'.json')))['files']
 assert all(files[k]==sha(p) for k,p in layout.items())
 by={r['id']:r['hits'] for r in source['R07']}
 clips=[r for r in rows(D/'blind7.key.jsonl') if r['part']==part]
 clips+=rows(D/('post7.'+part+'.key.jsonl'))
 if part=='fresh':clips+=rows(D/'post7.extra.key.jsonl')
 s={}
 for x in clips:
  q=by[x['id']]
  s[x['number']]=dict(word=x['word'],used=[r['word'] for r in q if r['used']],raw=[r['word'] for r in q],notes=[r['reason'] for r in q])
 assert len(s)==len(clips)
 name='trace7.'+part+'.json'
 json7(name,s)
 print('chips',[(k,v['word'],v['used']) for k,v in s.items() if not k.startswith('H')])
 print(name,sha(D/name))
if __name__=='__main__':run(sys.argv[1])
