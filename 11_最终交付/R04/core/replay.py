from listen import *
from bench import tasks
from rapidfuzz.distance import Levenshtein as L
def main():
 torch.set_num_threads(1)
 r=Reader.__new__(Reader)
 r.db=pack(torch.load(D/'sounds.pt',weights_only=True))
 r.bank=torch.load(D/'reference.pt',weights_only=True)
 v=items('validation')
 for g in ['dev','stress']:
  out=D/('replay.results' if g=='dev' else 'restress.results')
  out.mkdir(exist_ok=True)
  zlist=[]
  for i,x in tasks(g):
   z=json.load(open(D/(g+'.results')/(i+'.json')))
   for j,s in enumerate(z['segments']):
    if s['status']=='silent':continue
    a,b=s['start'],s['end']
    w=x[round(a*16000):round(b*16000)]
    t=r.combine(s['old_hyp'],s['f1_hyp'],s['ctc'],s['seq'],s['hits'],s['top'],b-a,s['complete'],w)
    z['segments'][j]=dict(**t,start=a,end=b)
   z=dict(id=i,**assemble(z['segments']))
   (out/(i+'.json')).write_text(json.dumps(z,ensure_ascii=False))
   uid=int(i.split('-')[-1])
   ref=v[uid][1]
   s=z['segments'][0]
   zlist.append((i,ref,*[norm(''.join(y[k] for y in z['segments'])) for k in ('old_hyp','f1_hyp')],norm(z['text']),[q['target'] for y in z['segments'] for q in y['notes']],v[uid][2]))
  for group in (['yubao','other'] if g=='dev' else ['trim','noise','embed','rate','silence','noiseonly']):
   a=[z for z in zlist if (('yubao' in z[-1])==(group=='yubao') if g=='dev' else z[0].split('-')[0]==group)]
   print(g,group,len(a),[(sum(z[1]==z[k] for z in a),sum(L.distance(z[1],z[k]) for z in a)) for k in [2,3,4]],sum(z[1] in z[5] for z in a))
   print('diffs',[(z[0],L.distance(z[1],z[2])-L.distance(z[1],z[4])) for z in a if z[2]!=z[4]])
 print('[DONE]')
if __name__=='__main__':main()
