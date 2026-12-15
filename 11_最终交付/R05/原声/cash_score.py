"""Transfer scores and only short, non-sensitive sample ASR for the offline cash deck."""
from draw import *
def main():
 input_path=D.parent/'cashcheck.json'
 pred=json.loads(input_path.read_text())
 g=load(D/'cashgold.v2.jsonl')
 assert sha((D/'cashgold.v2.jsonl').read_bytes())=='f29c2e5d84680e4e843bf7b50aaf920f6141ce2a347adc77e638c86e4e50df93'
 assert [z['id'] for z in pred[:27]]==[z['id'] for z in g]
 m={z['id']:z['record'].split('-')[-1] for z in load(D/'gold.jsonl') if z['q']=='q04'}
 names={'E'+m['M038']:'M038','E'+m['M074']:'M074'}
 out=[]
 for z in pred:
  if z['id'] in names:z['sample']=names[z['id']]
  if z['id'] not in ('C07','C22','C26','C14','C06','C17','C09','C21'):
   for key in ['old_hyp','f1_hyp','hyp']:z.pop(key,None)
  for t in ['old_hyp','f1_hyp','hyp']:
   if t in z and re.search('([0-9]{4,}|电话|地址|住址|证件号|密码|身份证|微信号)',z[t]):z[t]='隐私筛查已略去'
  out.append(z)
 save(D/'cashscores.jsonl',out);print(sha((D/'cashscores.jsonl').read_bytes()),len(out))
 print([z for z in out if z['id'] in ['C14','C21']])
if __name__=='__main__':main()
