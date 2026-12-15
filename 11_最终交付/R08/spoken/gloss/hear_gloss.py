"""A local 16-item guided re-listen. No recording is copied, transmitted or sent to a model."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from array import array
import importlib.util, hashlib, secrets, json, time, webbrowser, argparse
ROOT=Path(__file__).resolve().parent
M=ROOT.parents[1]/'meaning'
def require(value,why):
    if not value:raise ValueError(why)
def digest(b):return hashlib.sha256(b).hexdigest()
def pcm(w):
    # Match the original audit's float32 mono PCM hash from the private PCM16 copy.
    a=array('h',legacy.decode_wav(w))
    if sys.byteorder!='little':a.byteswap()
    y=array('f',(v/32768. for v in a))
    if sys.byteorder!='little':y.byteswap()
    return digest(str((16000,(len(a),1))).encode()+y.tobytes())
def legacy_module():
    for path,expected in {
        'hear.py':'6fccc0702fb2e1f6c5a8093af12f28e2a5c4c07a2c15aa7fbbf5b271d3fecc66',
        'catalog.jsonl':'80d2e3b516ccf3161fb8d8e04d43f3d1fdc062ec23fc402806b03fb4ab8d7fb4',
        'listening.tsv':'f7e1f5913e8f0ccaa9bb73868bde66598833c2c70df7402722bf2705e7e31220',
        'bank.jsonl':'3dc13235e7767b9ae15ff2284aa8840ad08d6abb855ab845137556c7fa9ca673'}.items():
        require(digest((M/path).read_bytes())==expected,'原听记校验不符')
    spec=importlib.util.spec_from_file_location('historical_player',M/'hear.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
legacy=legacy_module()
CHOICES={'爸爸':'父亲','太阳':'日头','妻子':'老婆','零钱':'小面额现金'}
ITEMS={
'H16':('核心对照','留意这个称谓用在什么人身上，连着的两声是否构成一个词。'),
'L002':('核心对照','整句保留了妻子的关系，换成老婆可能仍指同一个人。'),
'M068.q01':('旧稿同写','旧稿已经用了老婆。再次写出这个词，单凭这句无法证明刚刚学会。'),
'M020.q01':('旧稿同写','词义可能成立，但这张只放历史片段，不按整句秒数定位。'),
'M045.q01':('反例','辨认这是支付或亲属卡的说法，还是在谈配偶。听到相似的两个音还不够。'),
'Y08':('事后选例','这是结果揭示后的历史补查，旧有标签不能单独证明新能力。'),
'C14':('短释义','这里说准备能带在身边的零钱。留意后面药品一类的线索。'),
'C22':('同稿异读','与 C14 的旧稿相同，句中实际读法可能不同。不要拿同稿当成一次全新的换句。'),
'C26':('反例','账户余额与能拿在手里的现金需要区分。'),
'C21':('待核','找零指一个动作。末尾的说法是否与示范同读仍有争议。'),
'C09':('语境对照','翻找的动作和要找的现金都要保留，不能只看有没有钱这个字。'),
'M038.q04':('反例','挣钱说的是获得收入，不能只凭钱的读音补进面额。'),
'M040.q04':('反例','自己挣钱与准备小面额现金是不同意思。'),
'M074.q04':('反例','要听清挣或赚一类动作。'),
'H20':('反例','体育队名不能直接解释成天上的日头。'),
'F08':('事后选例','这次是在谈天体的温度，和球队名不同。')}
def cards(shuffle=True):
    bank={z['word']:z['pcm'] for z in map(json.loads,(M/'bank.jsonl').read_text(encoding='utf8').splitlines())}
    clues={z['tag']:z for r in map(json.loads,(M/'catalog.jsonl').read_text(encoding='utf8').splitlines()) for z in r['checks']}
    archive={v['answer']['tag']:v for v in legacy.create_cards(shuffle=False)}
    data=[];whole=[]
    for k,(kind,note) in ITEMS.items():
        r=archive[k];w=r['concept'];ans=r['answer']
        require(w in CHOICES and pcm(r['sounds'][1])==bank[w],'示范原声不对应')
        if ans['clip']=='历史整句':whole.append((k,pcm(r['sounds'][0])))
        span=clues[k]['span'] if k in ('C14','L002','M068.q01') else None
        seq=[r['sounds'][0],r['sounds'][1]]
        if span:
            require(0<=span[0]<span[1]<=r['graphs'][0]['sec']+.001,'旧时窗越界')
            seq.append(legacy.clip(seq[0],*span))
        data.append(dict(sounds=seq,graphs=[legacy.graph(s) for s in seq],concept=CHOICES[w],answer=dict(
            tag=k,kind=kind,note=note,word=w,clip=ans['clip'],span=span,tier=ans['tier'],old=ans['note'])))
    expected='f55519346f201af682f049798c0e4272b56a14cdc54f42c1dacbf61676547b42'
    require(len(whole)==9 and digest(json.dumps(sorted(whole)).encode())==expected,'旧整句与原始测评不一致')
    if shuffle:secrets.SystemRandom().shuffle(data)
    return data
def server(data):
    # Local, isolated import. The original module on disk and any running service are unchanged.
    old=legacy.HERE
    try:
        legacy.HERE=ROOT
        return legacy.make_server(data)
    finally:legacy.HERE=old
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true');p.add_argument('--no-open',action='store_true')
    args=p.parse_args();data=cards()
    if args.check:
        print('已核对 16 组旧录音，9 条整句、7 条专题节选、4 种示范、3 个整句时间窗。');return
    s,url=server(data)
    try:
        print('仅在这台电脑播放。退出页面前可保存不含音频的听记。')
        print(url,flush=True)
        if not args.no_open:webbrowser.open(url)
        while not s.closing and time.monotonic()-s.touched<360:s.handle_request()
    except KeyboardInterrupt:pass
    finally:s.server_close()
if __name__=='__main__':main()

