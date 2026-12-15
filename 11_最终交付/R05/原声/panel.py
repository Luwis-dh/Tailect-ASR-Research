from draw import *
# Rows outside the independent set overlap lock, and remain for audit only.
def main():
 a=load(D/'extra.jsonl')
 f=load(D/'m0.jsonl')[9]
 f.update(blind=f['blind'],id=int(f['id'][6:]),words=['妻子'])
 a.append(f)
 raw=[r.split() for r in (D/'lockpre.txt').read_text().splitlines()+[(D/'pre.txt').read_text().splitlines()[9]]]
 typ=['part','full','other','part','part','full','boundary','other','part','part','full','other','part','other','part','full','unclear','part','part','full','part','part','part','full']
 alt=['full','full','other','other','other','other','boundary','other','full','other','part','other','other','other','other','part','unclear','full','other','full','other','full','full','full']
 # Refined timestamps for audibly ambiguous segments after contextual listening.
 update={4:(4.78,5.24,'老易'),5:(9.00,9.7,'老易'),7:(.54,1.02,'父母'),8:(6.50,7.12,'母亲'),10:(2.76,3.5,'老易'),11:(1.48,1.88,'爸'),13:(.8,1.26,'老易'),14:(5.12,5.88,'母亲'),15:(3.44,3.88,'易易'),17:(2.97,3.44,'瓦或爸'),19:(4.39,4.81,'易易')}
 notes={4:'前面阿公阿婆与此处分开。',7:'稿含父母亲，音近父母，不单独算母亲。',8:'第一处预听近父亲，尾部可听母亲。仅给尾部位置。',10:'听到老娘老易两组，单个爷爷不覆盖全义。',13:'截窗偏到后文，回到原录重听开头。',14:'截窗偏到后文，回到原录重听前半。',17:'我听爸讲或近音，未确认。',19:'毛爷爷称呼，不是亲属关系。',22:'小爸爸疑为作品名。'}
 out=[]
 for j,(z,r,t,b) in enumerate(zip(a,raw,typ,alt,strict=True),1):
  k=next(w for w in z['words'] if w in ('妻子','爸爸','爷爷','母亲'))
  x,y,form=update.get(j,(z['start']+float(r[1]),z['start']+float(r[2]),r[3]))
  out.append(dict(id=z['id'],word=k,alias=z['blind'],form=form,onset=round(x,3),end=round(y,3),type=t,alternate=b,strict=t not in ('unclear','boundary') and j not in (8,10,17,19,22),note=notes.get(j,'')))
 save(D/'panel.phones.jsonl',out)
 print('N',len(out),collections.Counter((z['word'],z['type']) for z in out))
 print(sha((D/'panel.phones.jsonl').read_bytes()))
if __name__=='__main__':main()
