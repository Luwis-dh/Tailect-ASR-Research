from combine import *
import scorefreq
y,g=truth('lock')
words=[z['word'] for z in score.load(D/'panel/lock.queries.jsonl')]
ids=[z['id'] for z in score.load(D/'mine/inputs.jsonl')]
rows=[z for z in score.load(D/'mine/gold.jsonl') if z['q']=='q01' and not z['ambiguous'] and z['id'] not in ('M055','M086')]
out={}
for folder in [D,D/'noalias',D/'placebo',D/'axis']:
 if not (folder/'mine.speech.npy').exists():continue
 r=score.ranks(y,np.load(folder/'lock.speech.npy'))
 report=dict(lock=r['mAP'],wife=r['per_word_AP'][words.index('妻子')])
 for method in ['speech','direct1e1400','many2200','port_avg_direct']:
  path=(D/'alt' if method.startswith('port') else folder)/('mine.'+method+'.npy')
  data=np.load(path)[:,0].astype(float)
  stats={}
  for key,cond in [('all',lambda z:True),('new',lambda z:z['seen_sp']==False),('unknown',lambda z:z['seen_sp']==None)]:
   group=[z for z in rows if cond(z)]
   truth0=np.array([z['form'] for z in group])
   values=data[[ids.index(z['id']) for z in group]]
   seq=np.argsort(-values)
   stats[key]={'ap':scorefreq.ranks(np.tile(truth0[:,None],(1,5)),np.tile(values[:,None],(1,5)))['microAP'],'n':len(seq),'hits':int(truth0.sum()),'first10':int(truth0[seq[:10]].sum()),'first':[group[j]['id'] for j in seq[:5]]}
  report[method]=stats
 print(folder.name,round(report['lock'],4),[(k,round(report[k]['all']['ap'],4),round(report[k]['new']['ap'],4)) for k in ['speech','direct1e1400','many2200','port_avg_direct']])
 out[folder.name]=report
(D/'ablation.json').write_text(json.dumps(out,indent=2))
