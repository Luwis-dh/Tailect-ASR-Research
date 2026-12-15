"""Build a human-facing audit sheet only from fixed prior listening annotations.
No audio loading or prediction file is needed."""
from pathlib import Path
import csv,json,io,hashlib,ast
from rules_gloss import PRE,NEGATIVES,TEACH,CHANGE
H=Path(__file__).resolve().parent
M=H.parents[1]/'meaning'
def main():
    path=M/'catalog.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='80d2e3b516ccf3161fb8d8e04d43f3d1fdc062ec23fc402806b03fb4ab8d7fb4'
    checks={q['tag']:q for z in map(json.loads,path.read_text(encoding='utf8').splitlines()) for q in z['checks']}
    # Parse the approved local player list as data. No audio files are opened.
    tree=ast.parse((H/'hear_gloss.py').read_text(encoding='utf8'))
    items=next(ast.literal_eval(z.value) for z in tree.body if isinstance(z,ast.Assign) and getattr(z.targets[0],'id','')=='ITEMS')
    cat={'core':'主对照','already':'原稿已写新说法','form':'语域和结构','gloss':'短释义','marry':'娶妻动作','unknown':'暂不判断'}
    why={'core':'只改目标位置，避免把原本就会写计为学会。','already':'旧参考稿已有登记说法，单列。',
         'form':'书面与口语、搭配、词义范围或情绪强度有别，保义与改写分列。','gloss':'现金面额与账户余额分开。保留准备、随身带药的语境。',
         'marry':'须保留娶的动作和否定。“媳妇”不能在所有地方换成“老婆”。','unknown':'语义不定，不计正误。'}
    contrast={'account':'账户余额和产品名都不直接改成手里的现金。','earn':'须保留赚钱动作及否定。','save':'节省与小额现金不是一回事。','body':'太阳穴是身体部位。','sport':'队名不能换成天体。','relative':'姑姑不指配偶。','card':'卡的名称不指妻子。','elder':'核对阿姨、祖母的称谓关系。','title':'人物泛称不能据此推出亲属关系。'}
    caveats={'M062.q01':'单凭媳妇不能确定这里是配偶还是儿媳。','E48':'废弃物是否可直接替换，须先听清具体语境。','M008.q03':'自称和真正的妈妈同句，不能整句禁写母亲。','L016':'同句涉及父亲和母亲。若同时改对两处，单处严格项仍可能漏计。','E20':'整体替换女孩子，不接受姑娘子。','M048.q05':'保留爷爷奶奶或完整改为祖父祖母。','T34':'须保留不能，恼火的强度可能与原说法不同。','M036.q01':'娶不来这一否定语义必须保留。'}
    out=io.StringIO(newline='')
    writer=csv.writer(out,lineterminator='\r\n')
    writer.writerow(['旧听记号','判据组','需核对的词义','教给模型的新说法','旧窗起点秒','旧窗终点秒','参加定位计数','本机复听','歧义处理'])
    count=0;window=0
    for tag in [*PRE,*NEGATIVES,*CHANGE]:
        q=checks[tag]
        if tag in PRE:
            kind=PRE[tag];w=q['word'];label=cat[kind];rule=why[kind]
        elif tag in NEGATIVES:
            w,_,_,role=NEGATIVES[tag];kind='negative'
            label='暂不判断' if role=='self' else '反例'
            rule=contrast.get(role,'待核')
        else:
            label='暂不判断';w='零钱';rule='找零是动作，不能一律禁止出现现金。';kind='unknown'
        span=q['span'];use=bool(tag in PRE and kind!='unknown' and span)
        count+=1;window+=use
        writer.writerow([tag,label,w,TEACH[w],*(span or ['','']),'是' if use else '否',
                         '有' if tag in items else '',caveats.get(tag,rule)])
    assert count==59 and window==17
    p=H/'定位与歧义复核.csv'
    body=out.getvalue().encode('utf-8-sig')
    if p.exists():assert p.read_bytes()==body
    else:
        with p.open('xb') as f:f.write(body)
    print('old events',count,'timed positives',window)
if __name__=='__main__':main()

