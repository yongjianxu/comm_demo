// Optional local browser test. Set BROWSER_LIBS to a folder containing node_modules.
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
const require = createRequire(resolve(process.env.BROWSER_LIBS||'.','package.json'))
const {default:puppeteer}=await import(pathToFileURL(require.resolve('puppeteer-core')))
const {default:chromium}=await import(pathToFileURL(require.resolve('@sparticuz/chromium')))
const browser=await puppeteer.launch({args:chromium.args,executablePath:await chromium.executablePath(),headless:true,pipe:true})
try {
 const p=await browser.newPage()
 const errors=[]
 p.on('pageerror',err=>errors.push(String(err)))
 await p.goto(pathToFileURL(resolve(process.argv[2])).href)
 for (const width of [1240,390]){
  await p.setViewport({width,height:920})
  const result=await p.evaluate(()=>{
    let n=0
    for (const d of data) {
      for (const k of ['host','pf','label']) document.getElementById(k).value=d[k]
      document.getElementById('pf').dispatchEvent(new Event('change'))
      if (document.querySelectorAll('svg').length!==(d.payload?3:2) || document.querySelectorAll('polyline').length!==d.series.filter(s=>!s.reason).length || document.querySelector('#charts').innerHTML.includes('NaN')) throw Error('bad chart')
      n++
    }
    return {n,overflow:document.body.scrollWidth>innerWidth}
  })
  console.log(width,result)
  assert.equal(result.overflow,false)
  assert.ok(result.n>0)
 }
 assert.deepEqual(errors,[])
} finally {await browser.close()}
