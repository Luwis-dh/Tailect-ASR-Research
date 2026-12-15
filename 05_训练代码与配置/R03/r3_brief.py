"""Read anonymized summaries without returning per-record hypotheses."""
from pathlib import Path as P
import json,sys
def retention(d):
 keys='ref.solo_support ref.end_to_end.mid ref.hit.twice ref.hit.zero self.hit.mid self.hit.pause self.hit.edge self.hit.twice self.hit.zero self.count_correct event.neg.mid event.number.mid event.number.twice pair.numeric_both'.split()
 print({k:d.get(k) for k in ('n','pairs','jobs','strata','crosses_actual')})
 print('metric',*d['models'])
 for k in keys:
  s=[q['metrics'].get(k) for q in d['models'].values()]
  if all(x is None for x in s):continue
  print(k,*('-' if not x else str(x['sum'])+'/'+str(x['n']) for x in s))
 print('status',{t:z['status'] for t,z in d['models'].items()})
def development(d):
 keys='errors delete insert drop6 sentence_miss clause_miss half neg_miss neg_extra correction_miss approx_miss number_miss number_extra fact_miss echo blank failed uncertain'.split()
 print('counts',*d['models'])
 for k in keys:
  print(k,*(z['overall']['counts'][k] for z in d['models'].values()))
 print('CER (%)')
 for k in ['overall']+[k for k in d['models']['new']['subsets'] if ('/' in k or 'source' in k or 'seen' in k) and 'without' not in k]:
  print(k,*('%.2f'%(100*(z['overall'] if k=='overall' else z['subsets'][k])['rates']['cer']) for z in d['models'].values()))
def main():
 d=json.loads(P(sys.argv[1]).read_bytes())
 if 'triples' in d:raise ValueError('private inputs not allowed')
 if 'strata' in d and 'models' in d:retention(d)
 elif 'models' in d and 'new' in d['models']:development(d)
 else:print(list(d))
if __name__=='__main__':main()
