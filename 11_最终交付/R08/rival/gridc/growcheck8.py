"""Exercise every chart state using the sealed numeric payload. Headless local browser only."""
from grow8 import *
from playwright.sync_api import sync_playwright
import base64
def run():
    assert PAGE.read_bytes()==render()
    rows=data()
    result={'page':sha(PAGE),'archive':sha(SMALL),'checks':[]}
    with sync_playwright() as p:
        b=p.chromium.launch(channel='msedge',headless=True,args=['--mute-audio'])
        result['browser']=b.version
        for width,height in ((1300,925),(390,845),(320,720)):
            c=b.new_context(viewport=dict(width=width,height=height),offline=True)
            page=c.new_page();page.set_default_timeout(4000)
            req=[];errors=[]
            page.on('pageerror',lambda er:errors.append(str(er)))
            page.on('request',lambda r:req.append(r.url) if r.url.startswith('http') else None)
            page.goto(PAGE.as_uri())
            assert page.locator('#keepAlarm').inner_text()=='7.29%'
            assert page.locator('#freshAlarm').inner_text()=='0.95%'
            if '--pictures' in sys.argv:
                pic=page.screenshot(type='jpeg',quality=78)
                print('IMAGE',width,base64.b64encode(pic).decode(),flush=True)
            states=0
            for model,sets in rows.items():
                page.locator('[data-model="'+model+'"]').click()
                for label,points in sets.items():
                    page.locator('[data-set="'+label+'"]').click()
                    assert page.locator('tbody tr').count()==len(points)
                    for n,x in enumerate(points):
                        page.locator('[data-index="'+str(n)+'"]').click()
                        q=page.evaluate("""() => ({
                          values:['size','first','keepAlarm','freshAlarm','keepHit','freshHit'].map(k=>document.getElementById(k).textContent),
                          width:document.documentElement.scrollWidth,
                          paths:[...document.querySelectorAll('polyline')].map(q=>q.getAttribute('points')),
                          selected:document.querySelector('.chosen th').textContent
                        })""")
                        assert q['width']<=width and q['selected']==str(x['size'])
                        values=[str(x['size'])+' 词']
                        for v in (x['first'],x['keep']['alarm'],x['fresh']['alarm'],x['keep']['hit'],x['fresh']['hit']):
                            values.append('—' if v is None else v*100)
                        for actual,target in zip(q['values'],values,strict=True):
                            if isinstance(target,str):assert actual==target
                            else:assert actual.endswith('%') and abs(float(actual[:-1])-target)<.00501
                        assert len(q['paths'])==4 and all(s and 'NaN' not in s and 'undefined' not in s for s in q['paths'])
                        states+=1
                    page.locator('#range').focus()
                    page.keyboard.press('Home')
                    assert page.locator('#size').inner_text()==str(points[0]['size'])+' 词'
                    page.keyboard.press('End')
                    assert page.locator('#size').inner_text()==str(points[-1]['size'])+' 词'
                    if '--pictures' in sys.argv and label=='factory' and model=='gridB':
                        pic=page.screenshot(type='jpeg',quality=78,full_page=True)
                        print('FACTORY',width,base64.b64encode(pic).decode(),flush=True)
            for summary in page.locator('summary').all():summary.click()
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            assert page.locator('details[open]').count()==3
            assert not req and not errors,(req,errors)
            row=dict(width=width,height=height,states=states,keyboard=True,open_details=3,network=len(req),errors=len(errors))
            result['checks'].append(row)
            print('PASS',row,flush=True)
            c.close()
        b.close()
    if '--pictures' not in sys.argv:
        (HERE/'grow8.check.json').write_text(json.dumps(result,indent=1)+'\n','utf8')
if __name__=='__main__':run()
