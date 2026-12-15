from base import *
from safe import Safe
def oldrun(split):
 r=Safe()
 target=D/('old_'+split)
 target.mkdir(exist_ok=True)
 rows=loadrows(P/(split+'.inputs.jsonl'))
 import soundfile as sf
 rows.sort(key=lambda z:sf.info(z['audio']).frames)
 start=time.time();cost=np.zeros(3)
 for j in range(0,len(rows),24):
  g=[z for z in rows[j:j+24] if not (target/(str(z['id'])+'.json')).exists()]
  if not g:continue
  waves=[read(z['audio']) for z in g]
  res,c=r.infer(waves);cost+=c
  for z,v in zip(g,res):
   path=target/(str(z['id'])+'.json')
   tmp=path.with_suffix('.tmp')
   tmp.write_text(json.dumps(dict(id=z['id'],**v),ensure_ascii=False))
   os.replace(tmp,path)
  if j%120==0:print('[PROGRESS]',split,j,round(time.time()-start,1),cost.round(2))
 for key,name in [('old_hyp','V51'),('f1_hyp','F1'),('hyp','R04B')]:
  with open(D/(split+'.'+name+'.jsonl'),'w') as f:
   for z in loadrows(P/(split+'.inputs.jsonl')):
    row=json.loads((target/(str(z['id'])+'.json')).read_text())
    print(json.dumps(dict(id=row['id'],text=row[key]),ensure_ascii=False),file=f)
 print('[DONE]',split,len(rows),cost.round(2))
if __name__=='__main__':oldrun(sys.argv[1])
