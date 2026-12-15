"""Build the local private three-utterance example. Run on Windows."""
from pathlib import Path
import os,json,html,hashlib,wave
from playwright.sync_api import sync_playwright
d=Path(os.environ['LOCALAPPDATA'])/'Tailect/R07/实测原声'
fp={'Grandmother':'109ddb914edab5df1af815456bb147736e205daa9855e5eb7332158f894cbf45','Address':'0ab9f6246884a86c1a1c2e4572be0814a5d9199d5bd6cba37a5af0e64bac7aae','Carry':'a1e5d34bdb8c0779c8d9590e9c4999b35676a6445ce6abbcc3c3f37d74f68bcf','Family':'974742aa79257a49c84e1d01735629d93b3d4a85e5caec0b49c520433428fd10'}
assert hashlib.sha256((d/'demo.json').read_bytes()).hexdigest()=='37c0cf20d92392cb8c681cef01f9455898e2828c400146bd729a9e8df52216d7'
def player(k):
 path=d/(k+'.wav')
 assert hashlib.sha256(path.read_bytes()).hexdigest()==fp[k]
 return '<audio controls preload="metadata" src="'+k+'.wav"></audio>'
info=[
 ('叫谁呢','奶奶你干嘛去啊','这次补出了称呼。问对方去做什么的“去”仍没有明确写出。'),
 ('谁在带孩子','奶奶带孙','仍写成“老娘”。这是否是说话人惯用的亲属称呼，要结合本地说法和上下文。请保留歧义。'),
 ('没有登记称呼的一句','像妈妈像爸爸','没有多写奶奶，但妈妈仍被听成了你。避免错插和完整听懂是两项不同的要求。')]
s="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>教一次以后 · 三段实录</title>
<style>
*{box-sizing:border-box}body{max-width:850px;margin:40px auto;padding:0 20px 56px;background:#f3f3ee;color:#172e31;font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif}p{margin:.6em 0}a{color:#186751}h1{font-size:clamp(26px,4.6vw,39px);font-weight:650;margin:.25em 0;line-height:1.35}small{font-size:14px;color:#4e6768}article,header{background:white;margin:18px 0;border:1px solid #d6ded8;border-radius:16px;padding:20px}header{background:#163d39;color:white}header small{color:#bddccd}audio{width:100%;display:block;margin:12px 0;max-width:610px}summary{cursor:pointer;color:#126452;font-weight:600;padding:6px 0}dl{display:grid;grid-template-columns:minmax(96px,32%) auto;margin:9px 0}dt,dd{margin:0;border-top:1px solid #e1e8e5;padding:6px 0}dt{color:#627876;font-size:14px}dd{font-weight:600}.note{color:#624117;background:#faf2df;padding:12px;border-radius:8px}textarea{font:inherit;resize:vertical;border:1px solid #b2c8c2;border-radius:9px;padding:7px;width:100%;min-height:55px}button{cursor:pointer;background:#175749;color:white;padding:11px 16px;border-radius:8px;border:0;font:inherit}button:hover{background:#0b4137}h2{margin:0;font-size:22px}
</style><small>天台话　　R07　/　私有回听</small>
<h1>教一次“奶奶”，再听三句话</h1>
<p>先听词音，再独立听每句话。可以先写下你听见的意思，再揭晓两版和题稿。全程无需联网。</p>
<header><small>唯一示范　·　语保录音 FR03</small><h2>奶奶</h2>"""+player('Grandmother')+"""只在登记时提供这条词音。下面三次识别同时启用原有 64 个词及 7 个补充词，不单独提示要听哪个词。</header>"""
for i,v in enumerate(json.loads((d/'demo.json').read_text(encoding='utf-8'))):
 title,ref,note=info[i]
 s+='<article><b>录音 0'+str(i+1)+'</b>　<small>'+v['id']+'</small>'+player(v['name'])+'<textarea aria-label="听记 '+str(i+1)+'" placeholder="你听到谁，在做什么？"></textarea><details><summary>听完再看两版和题稿</summary><h2>'+title+'</h2><dl>'
 for name,key in [('V5.1 单遍','V51'),('只开出厂词','only64'),('加入七条词音','R07'),('错配词音','wrong')]:
  s+='<dt>'+name+'</dt><dd>'+html.escape(v[key])+'</dd>'
 s+='<dt>项目题稿</dt><dd>'+ref+'</dd></dl><p class="note">'+note+'</p></details></article>'
s+="""<button onclick="save()">保存本次听记</button><p><small>关闭前请保存。听记只写到本机。以上是旧录音回看，模型有过相同文字的训练接触。题稿对词义有参考价值，实际发音和指代仍以原声及上下文为准。仅限授权自查。</small></p><p><a href="http://127.0.0.1:6027/#words">打开本机教词页</a>　　<a href="Grandmother.wav" download>取用本例示范音</a></p>
<script>
document.querySelectorAll("audio").forEach(a=>a.onplay=()=>{document.querySelectorAll("audio").forEach(b=>{if(b!==a)b.pause()})})
function save(){let t=Array.from(document.querySelectorAll("textarea"),(v,i)=>"录音 0"+(i+1)+"　"+v.value).join("\\n");const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([t],{type:"text/plain;charset=utf-8"}));a.download="三段听记.txt";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)}
</script></html>"""
file=d/'三句对比.html';file.write_text(s,encoding='utf-8')
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='msedge',headless=True)
 p=b.new_page(viewport={'width':390,'height':844})
 p.goto(file.as_uri());assert p.locator('audio').count()==4
 for k in range(4):
  a=p.locator('audio').nth(k);a.evaluate('v=>v.play()')
  p.wait_for_function('k=>document.querySelectorAll("audio")[k].currentTime>.03',arg=k,timeout=8000)
 for k in range(3):p.locator('summary').nth(k).click()
 assert p.locator('dd:visible').count()==15 and p.evaluate('document.documentElement.scrollWidth<=390')
 p.locator('textarea').first.fill('核验')
 with p.expect_download() as download:p.locator('button').click()
 assert '核验' in download.value.path().read_text(encoding='utf-8')
 b.close()
print('offline 4 audio, 3 reveals, 390px and file export OK',hashlib.sha256(file.read_bytes()).hexdigest())
