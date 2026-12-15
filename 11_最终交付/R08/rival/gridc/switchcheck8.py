"""Browser regression of the generated private local page in isolated browser contexts.
Preview creates only an in-memory layout and validates no research score.
"""
from switch8 import *
from playwright.sync_api import sync_playwright,expect
def preview():
    known=json.loads((HERE.parent/'grid8/traces8.json').read_text('utf8'))
    values={}
    for label in ['W10']+WORDS[1:]+['auto'+str(i) for i in range(1,5)]:
        group=WORDS[int(label[-1])] if label.startswith('auto') else label
        x={}
        for name in WORDS[1:]:
            u=known['cases'][name]
            x[name]=dict(rank=u['rank'],logit=u['best'],peak=u['at'],above=False,at_target=False,
                    relation='unknown' if group=='W10' else 'self' if name==group else 'transfer')
        values[label]=dict(threshold=3.65,cases=x,interval=TIMES[group])
    return render(audio_rows(),{'gridB':values,'gridC':values}).decode('utf8')
def run(temp=False,pictures=False):
    source=preview() if temp else None
    values={'hash':'preview' if temp else sha(TARGET.read_bytes()),'checks':[]}
    expected=None if temp else matrices()
    if not temp:assert TARGET.read_bytes()==render(audio_rows(),expected)
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True,args=['--mute-audio'])
        values['browser']=browser.version
        for width,height in [(1300,930),(390,850),(320,740)]:
            c=browser.new_context(viewport={'width':width,'height':height})
            page=c.new_page();page.set_default_timeout(7500)
            external=[];errors=[]
            page.on('pageerror',lambda er:errors.append(str(er)))
            page.on('request',lambda req:external.append(req.url) if req.url.startswith('http') else None)
            if temp:page.set_content(source)
            else:page.goto(TARGET.as_uri())
            assert page.locator('#intro').is_visible() and not page.locator('#lab').is_visible()
            assert '柚子' not in page.locator('body').inner_text()
            page.click('#enter')
            assert page.locator('[data-educator]').count()==6
            assert page.locator('[data-query]').count()==5
            assert page.locator('#rank').inner_text()=='18 / 74'
            if pictures:
                buffer=page.screenshot(full_page=True)
                print('[PICTURE]',width,base64.b64encode(buffer).decode('ascii'))
            assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
            checks=0;played=0
            for model in ('gridB','gridC'):
                page.select_option('#model',model)
                for i,name in enumerate(WORDS):
                    page.click('[data-educator="'+str(i)+'"]')
                    for mode in (('manual','automatic') if i in range(1,5) else ('manual',)):
                        if i in range(1,5):page.select_option('#boundary',mode)
                        key='auto'+str(i) if mode=='automatic' else name
                        for j,target in enumerate(WORDS[1:],1):
                            page.locator('[data-query="'+str(j)+'"]').click()
                            if expected:
                                r=expected[model][key]['cases'][target]
                                assert page.locator('#rank').inner_text()==str(r['rank'])+' / 74'
                                assert abs(float(page.locator('#score').inner_text())-r['logit'])<=.00501
                                assert ('没有超过' not in page.locator('#judge').inner_text())==r['above']
                                assert ('位置接近' in page.locator('#judge').inner_text())==r['at_target']
                            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                            checks+=1
                        if not temp and model=='gridB' and width==1300:
                            page.click('#pair');expect(page.locator('#playing')).to_contain_text('已播完')
                            expect(page.locator('#playing')).to_contain_text('模型最高点')
                            played+=1
                    if temp and i==1:break
                if temp:break
            page.click('[data-educator="1"]')
            page.click('[data-query="4"]')
            page.click('#pair');expect(page.locator('#playing')).to_contain_text('已播完')
            page.click('#manual');expect(page.locator('#playing')).to_contain_text('已播完')
            page.click('#whole');expect(page.locator('#playing')).to_contain_text('播放中')
            page.click('#stop');expect(page.locator('#playing')).to_contain_text('已停止')
            page.click('#teach');expect(page.locator('#playing')).to_contain_text('已播完')
            page.click('#original');expect(page.locator('#playing')).to_contain_text('播放中')
            page.keyboard.press('Escape');expect(page.locator('#playing')).to_contain_text('已停止')
            if not temp:
                for version in ('gridB','gridC'):
                    page.select_option('#model',version)
                    page.click('#contrast')
                    expect(page.locator('#lesson')).to_contain_text('油得分更高')
                    expect(page.locator('#playing')).to_contain_text('已播完')
                    expect(page.locator('#playing')).to_contain_text('丙的油')
                page.click('#misplaced')
                expect(page.locator('#lesson')).to_contain_text('3.08 秒')
                expect(page.locator('#playing')).to_contain_text('已播完')
                expect(page.locator('#playing')).to_contain_text('模型找到处')
                assert page.locator('#rank').inner_text()=='1 / 74'
                expect(page.locator('#judge')).to_contain_text('位置偏离')
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            assert not external and not errors,(external,errors)
            stats=dict(width=width,height=height,cells=checks,dual=played+1,manual=1,teacher=1,triple=0 if temp else 3,
                    escaped=True,stop=True,network=len(external),errors=len(errors))
            values['checks'].append(stats);print('[PASS]',stats,flush=True);c.close()
        browser.close()
    if not temp:(HERE/'switch8.check.json').write_text(json.dumps(values,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':run('--preview' in sys.argv,'--pictures' in sys.argv)
