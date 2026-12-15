from common7 import *
sys.path.insert(0,str(R/'auto'))
from lexicon7 import entry7
@torch.inference_mode()
def build():
 torch.set_num_threads(2)
 e=orig();t=q.bare();g=learnset();ws=bank()['words']
 output=[];index=[]
 for w in ws:
  v=next(z for z in g if z['kind']=='word' and z['ref']==w)
  entry=entry7(e,t,w,engine.read_audio(v['audio']))
  output.append(entry);index.append(dict(word=w,id=v['id'],sha=v['sha'],digest=entry['digest'],span=entry['span']))
 assert len(output)==64
 (R/'factory7.json').write_text(json.dumps(output,ensure_ascii=False))
 (R/'enrolled7.json').write_text(json.dumps(index,ensure_ascii=False,indent=1))
 print('enrolled',len(ws))
if __name__=='__main__':build()
