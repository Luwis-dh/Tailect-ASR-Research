"""R05 independent auditory diagnostic. Keyed by audio alias. Never used for candidate selection."""
from draw import *
from extra import Q
# Broad phonetic matches from blinded crops. Spans in original seconds; not IPA or forced alignment.
# Map to report only after the transcript-free notebook was written.
POS={
'q01':{7:(1.64,2.15),15:(2.68,3.34),18:(4.20,4.89),20:(1.24,1.96),29:(0,.42),33:(.56,.98),36:(.46,.98),62:(.63,1.04),68:(.62,1.05),71:(.48,.92),77:(.43,.96),81:(.82,1.55)},
'q02':{17:(1.48,1.95),19:(1.15,1.78)},
'q03':{8:(7.25,7.86),13:(1.86,2.38),67:(3.51,4.10),80:(.15,.67)},
'q05':{48:(.27,.61)}}
# Match the survey title in its ordinary reading, not literal substrings. Primary compatible-form subset is intersection.
SEM={'q01':[7,9,15,18,20,22,29,33,36,62,68,71,77,81],
     'q02':[],'q03':[21,28,67],'q04':[16,69],
     'q05':[17,19,24,48,82,84],'q06':[23,24,27,41,51,57,60,70,80],
     'q07':[18,33,36],'q08':[],'q09':[13,32,42,63,65,85],'q10':[]}
# Not enough evidence for form; omit these only for that query. Whole-utterance labels are sparse. 
AMB={'q01':[3,22],'q02':[24,39,82],'q03':[21,28],'q04':[47],'q05':[24,39,55,82],'q06':[27,57],'q07':[3],'q08':[],'q09':[8,42,65,85],'q10':[42]}
HARD={'q01':[9,25,30,35,45,58],'q02':[5,26,31,76,84],'q03':[30,31,35,58,83,86],'q04':[1,4,14,16,37,38,40,45,50,61,69,74,75,78],'q05':[5,17,19,76,84],'q06':[13,23,41,60,70,80],'q07':[15,18,20,33,36,62,68,77,81],'q08':[13,67,80],'q09':[63,83,86],'q10':[76]}
# Notes on meaning, pronoun relationship and the limits of the reference.
EX={1:'微信余额用法，耳近灵一。',3:'开头被切，无法判是否全称。',7:'节目名，非当场指认。',8:'老娘为自称，回到全段才听到，非婆婆。',9:'近普通话妻子。',13:'你老娘指母亲，非婆婆。',16:'零散钱语境，近灵笛。',17:'题稿为爷爷，非公公。',18:'回听整段另有近娘卡，讨与娘卡不相连。',19:'题稿爷爷，非公公。',21:'近宝宝，婆婆身份未校。',22:'后音像特，不能确认娘卡。',24:'称呼连在一起，难切分。',26:'山阳公，公侯伯子男，跨句假命中。',28:'婆婆或人物称呼，声证不足。',29:'起音近切，低置信。',30:'近小娘，稿为小姑姑。',31:'阿婆后面另有老年人。',33:'谈娶媳妇，动作与对象顺序不同，不能打成完整讨娘卡。',36:'有音高抬升，媳妇娶不来，否定不可丢。',38:'近ze钞票，稿为赚钱。',39:'毛爷爷为称呼。',40:'近si-gi钞票，稿为自己挣钱。',45:'亲属卡末尾极似娘卡，但不能译成妻子。零钱通也不是散钱。',47:'末段疑钞票。',48:'爷爷奶奶连说。',50:'零钱余额，近灵笛。',55:'毛爷爷后接故居，不能因两个gu反推姑姑。',61:'稿为当老师不赚钱。',67:'回听完整声团，近老娘，题为婆婆。',69:'备零钱，近灵日。',74:'近查钞票，稿为挣钱。',76:'普通话式的老姨，语义不同。',77:'彩礼语境做媳妇。',78:'近杀钞票，稿为省钱。',80:'奶奶带孙，近老娘。',83:'老母猪，非人类亲属。',86:'老母猪，非人类亲属。'}
def main():
 rows=load(D/'strata.jsonl')
 keys={z['id'] for z in load(D/'inputs.jsonl')}
 train=set(map(int,(D.parent/'train.ids').read_text().split()))
 assert sha((D/'pre.txt').read_bytes())=='1b85bcb706df401450d5cce9c903c05602380439afa052fef08c6201ac243f2d'
 assert sha((D/'m0.jsonl').read_bytes())=='4e719698e40efe4b031eaf3101c157416ac84da3895017cc6af1ff9721662cd2'
 phon=['娘卡','老易','老娘','细钞票','易','娘','讨娘卡','老基娘','鼻音m','爸']
 out=[]
 for j,(k,s,i) in enumerate(Q):
  t=json.load(open('runs/R02_audit/'+s+'_private.json'))[i-1][4]
  print(k,t,phon[j])
  for n,z in enumerate(rows,1):
   if z['blind'] not in keys:continue
   a=POS.get(k,{}).get(n)
   if a:assert a[1]<=z['sec']
   out.append(dict(q=k,qtitle=t,qform=phon[j],qseen=s=='train' and i in train,id=z['blind'],record=z['id'],mode=z['mode'],src=z['src'],sp=z['sp'],seen_sp=z['seen_sp'],form=a!=None,semantic=n in SEM[k],joint=a!=None and n in SEM[k],ambiguous=n in AMB[k],hard=n in HARD[k],span=a,note=EX.get(n,'')))
 print('pairs',len(out),'form',sum(z['form'] for z in out),'joint',sum(z['joint'] for z in out))
 assert len(out)==700
 save(D/'gold.jsonl',out)
 print(sha((D/'gold.jsonl').read_bytes()))
if __name__=='__main__':main()
