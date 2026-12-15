"""Exercise scoring contracts with fabricated minimal pairs, never model predictions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import score as s
p=s.p

def run():
    cat=list(p.rows(p.HERE/"catalog.jsonl"))
    bank=list(p.rows(p.HERE/"bank.jsonl"))
    old=list(p.rows(p.HERE/"meaning.overlap.jsonl"))
    lookup={r["record"]:r for r in old if not r["word"]}
    info={r["word"]:r for r in old if r["word"]}
    checks={c["tag"]:c for r in cat for c in r["checks"]}
    tests=[
        ("H01","上学期","我要上学"),
        ("H11","给大家讲故事","给姐姐讲故事"),
        ("H20","今年太阳队很好","今天太阳很好"),
        ("F04","在暑假工认识","在水果工认识"),
        ("F09","小女孩去上学","小孩去上学"),
        ("F10","没你认识的","就你认识的"),
        ("N04","今年暑假明年","今年水果明年"),
        ("N02","比今天冷多了","被今天冷到了"),
        ("N08","苹果手机","苹果很好吃"),
        ("M045.q01","亲属卡","妻子"),
        ("M038.q04","我挣钱了","我有零钱"),
        ("M061.q04","当老师不赚钱","当老师赚钱"),
        ("M036.q07","媳妇娶不来","娶媳妇了"),
        ("M017.q02","爷爷","公公"),
        ("M013.q03","你老娘","婆婆"),
        ("C14","备零钱和药品","微信零钱通"),
        ("C19","零钱通","细钞票"),
        ("C21","收银员找零","收银员零钱"),
        ("A05","老婆婆","我老婆"),
        ("W01","柚子好吃","油好吃"),
        ("Y01","帽子","毛头"),
        ("U241","没干啥","大学也没啥用"),
        ("U273","邻居姐姐","亲姐姐"),
    ]
    for t,good,bad in tests:
        c=checks[t]
        _,x,y=s.evaluate(c,good)
        assert x and not y,(t,good)
        _,x,y=s.evaluate(c,bad)
        assert not x or y,(t,bad)
    for t in ["N05","N07"]:
        assert checks[t]["kind"]=="review"
    allids={r["id"] for r in cat}
    empty=dict(text="",hits=[],complete=True)
    fake={r["id"]:empty for r in cat}
    for r in cat:
        obj=lookup.get(r["record"],dict(speaker=None,speaker_seen=None,script=r["id"],
                   id_seen=False,pcm_seen=[],script_seen=[],similar=[],embedded=[]))
        r.update(sec=20,overlap=obj,duplicate_pcm=False)
    base={k:"" for k in allids}
    systems=s.controls(cat,base,bank)
    r=next(r for r in cat if any(c["tag"]=="C14" for c in r["checks"]))
    y=dict(text="要备零钱",complete=True,hits=[
        dict(word="零钱",start=.4,end=.9,state="写入",score=.8,used=True),
        dict(word="零钱",start=1.9,end=2.6,state="待听",score=.5)])
    fake[r["id"]]=y
    systems["toy"]=fake
    test=s.test_all(cat,base,bank,systems)
    result=s.summarize(test,info)
    case=next(d for d in test["toy"][1] if d["tag"]=="C14")
    assert case["candidate"] and case["written"] and case["passed"] and case["center_any"]
    assert not case["joint_top"] and not case["center_top"] and not case["center_written"]
    assert not s.measure(r,checks["C14"],dict(y,complete=False),s.hits(y,20),True)["passed"]
    assert not s.hits(dict(hits=[dict(word="零钱",start=3,end=2,state="写入")]),20)[0]["ok"]
    assert not s.measure(r,checks["C14"],dict(y,text="[零钱]"),s.hits(y,20),True)["passed"]
    assert len(test["toy"][1])==440 and len(test["empty"][1])==440
    assert not any(d["passed"] for d in test["empty"][1])
    assert result["systems"]["toy"]["bins"]["pre_disjoint/add_no_exact/near/support"]["n"]==1
    assert result["systems"]["toy"]["bins"]["pre_disjoint/add_no_exact/near/other_label/support"]["n"]==0
    assert "要备零钱" not in s.records_file(test)
    with TemporaryDirectory(dir=p.HERE) as d:
        fn=Path(d)/"fake.jsonl"
        body="".join(p.dump(dict(id=k,**z))+"\n" for k,z in sorted(fake.items()))
        fn.write_text(body,encoding="utf-8")
        assert set(s.index_preds(fn,allids))==allids
        for wrong in [body.partition("\n")[2],body+body.partition("\n")[0],body.replace("true","null",1)]:
            fn.write_text(wrong,encoding="utf-8")
            try:s.index_preds(fn,allids)
            except ValueError:pass
            else:raise AssertionError("bad input accepted")
    toy=result["systems"]["all_registered_words"]["bins"]
    print(p.dump({k:{j:v[j] for j in ("n_checked","literal","passed","clash")}
                  for k,v in toy.items() if k in ("support","foil","shared")}))
    print("synthetic scoring checks OK",len(tests))

if __name__=="__main__":run()

