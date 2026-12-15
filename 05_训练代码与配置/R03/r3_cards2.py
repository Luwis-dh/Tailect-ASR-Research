"""Return one candidate per previously whitelisted non-call dev recording. No audio or reference exported."""
import re,hashlib,sys,json,os
from pathlib import Path as P
def digest(p):
 with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(f.read_bytes())
def main(tag,step):
 assert __debug__ and re.fullmatch(r'(?:EC|[EFG])[0-9]+',tag) and (step=='best' or re.fullmatch('[0-9]+',step))
 base=P('runs/R03_panel')
 src=base/'cards.json'
 assert digest(src)=='cd8ff5e7178145daef156389aaa4eecf469d5aaa37145802e8fe25aa70893e2b'
 root=P('runs')/('R03_'+tag+'_dev_'+step)
 f=root/'new.jsonl'
 if not f.exists():f=P('runs')/('R03_c_dev1_R03_'+tag+'_'+step)/'pred.jsonl'
 expected=read(root/'summary.json')['hashes']['new']
 assert digest(f)==expected
 if (root/'binding.json').exists():binding=read(root/'binding.json')['model']
 else:binding=read(f.parent/'binding.json')['model']['model']['adapter']
 assert binding['tag']=='R03_'+tag and binding['step']>0
 ids=P('runs/R03_partition/dev1.ids')
 assert digest(ids)=='16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
 rows={int(x['id'].split('-')[1]):x for x in map(json.loads,f.open())}
 assert set(rows)==set(map(int,ids.read_text().split())) and len(rows)==487
 out={}
 for c in read(src):
  assert c['source'] in ('magic','luyin','scene','yubao_sentence','ttrjs','douyin')
  z=rows[c['index']]
  assert z['group']==c['source'] and c['ref']==z['ref'] and '110_audio' not in z['a']
  s=z['hyp']
  if len(s)>125 or re.search(r'\d{3,}|[县镇村市弄局警报路住院号楼区]|街道|公司|联系方式|地址|电话|身份证|手机号|报警|微信|派出所|转账|密码|救命|诈骗|公安|接警|银行卡|[一二三四五六七八九零幺]{6}',s):continue
  out[c['pcm']]=s
 doc=dict(tag=tag,step=binding['step'],weights=binding['sha256'],prediction=expected,items=out)
 file=base/('output_'+tag+'_'+step+'.json')
 if file.exists():assert read(file)==doc
 else:
  with file.open('x') as h:json.dump(doc,h,ensure_ascii=False,separators=(',',':'))
 print('[CARDS]',tag,step,len(out),digest(file))
if __name__=='__main__':main(*sys.argv[1:])
