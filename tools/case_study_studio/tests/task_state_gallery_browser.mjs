// Read-only browser smoke test; the gallery requires neither a Studio identity nor a model.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdtemp, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

const base = process.env.STUDIO_URL || 'http://127.0.0.1:8876';
const profile = await mkdtemp(join(tmpdir(), 'bcg-task-gallery-'));
const browser = spawn(process.env.CHROME_BIN || '/usr/bin/google-chrome', [
  '--headless=new','--disable-gpu','--disable-background-networking','--disable-sync','--no-sandbox',
  '--no-first-run','--no-proxy-server','--remote-debugging-pipe','--user-data-dir='+profile,'about:blank',
], {stdio:['ignore','ignore','ignore','pipe','pipe']});
const exited = new Promise(resolve => browser.once('exit',resolve));
const pending = new Map(), errors = [];
let buffer = '', sequence = 0, session;
browser.stdio[4].setEncoding('utf8').on('data',chunk => {
  buffer += chunk;
  for (let p; (p=buffer.indexOf('\0'))!==-1;) {
    const m=JSON.parse(buffer.slice(0,p)); buffer=buffer.slice(p+1);
    if (pending.has(m.id)) {pending.get(m.id)(m); pending.delete(m.id);}
    if (m.method==='Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.text);
  }
});
function cdp(method,params={}) {
  return new Promise((resolve,reject) => {
    const id=++sequence, timer=setTimeout(()=>{pending.delete(id);reject(Error(method+' timed out'));},8000);
    pending.set(id,m=>{clearTimeout(timer); if(m.error) reject(Error(m.error.message)); else resolve(m.result);});
    browser.stdio[3].write(JSON.stringify({id,method,params,sessionId:session})+'\0');
  });
}
async function read(expression) {
  const r=await cdp('Runtime.evaluate',{expression,returnByValue:true,userGesture:true});
  if(r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
  return r.result.value;
}

try {
  const {targetId}=await cdp('Target.createTarget',{url:'about:blank'});
  ({sessionId:session}=await cdp('Target.attachToTarget',{targetId,flatten:true}));
  await cdp('Page.enable'); await cdp('Runtime.enable');
  await cdp('Emulation.setDeviceMetricsOverride',{width:1440,height:900,deviceScaleFactor:1,mobile:false});
  await cdp('Page.navigate',{url:base+'/task-state-examples.html#task-23'});
  for(let i=0;i<80 && !await read("document.querySelectorAll('figure.stage').length===8");i++) await delay(75);
  assert.equal(await read("document.querySelector('#run-label').textContent"),'RUN-0054');
  assert.deepEqual(await read("[...document.querySelectorAll('.case-link')].map(a=>new URL(a.href).searchParams.get('run'))"),['54','54']);
  assert.deepEqual(await read("[...document.querySelectorAll('.case')].map(e=>e.querySelectorAll('svg').length)"),[4,4]);
  assert.deepEqual(await read("[...document.querySelectorAll('.gallery')].map(e=>new Set([...e.children].map(c=>c.offsetTop)).size)"),[1,1]);
  await read("document.querySelector('#task-23-call-18 .open').click()");
  assert.equal(await read("detail.open && document.querySelector('#detail-meta').textContent"),'RUN-0054 ／ DRB2:23 ／ TURN 18 · 调用前');
  await read("document.querySelector('.source summary').click()");
  assert.equal(await read("document.querySelector('.source[open] pre').textContent.includes('[B218] web_fetch:')"),true);
  await read("document.querySelector('#next').click();document.querySelector('.source summary').click()");
  assert.equal(await read("document.querySelector('#detail-title').textContent"),'两项已覆盖，三项部分覆盖');
  assert.equal(await read("document.querySelector('#detail-meta').textContent.includes('报告完成后 · 未注入')"),true);
  assert.equal(await read("document.querySelector('#next').disabled && JSON.parse(document.querySelector('.source[open] pre').textContent).deliverables.length===5"),true);
  await read("document.querySelector('#previous').click()");
  assert.equal(await read("document.querySelector('.source pre').textContent.startsWith('<task_state>')"),true);
  await cdp('Input.dispatchKeyEvent',{type:'keyDown',key:'Escape',code:'Escape',windowsVirtualKeyCode:27});
  await cdp('Input.dispatchKeyEvent',{type:'keyUp',key:'Escape',code:'Escape',windowsVirtualKeyCode:27});
  assert.equal(await read("document.querySelector('dialog').open"),false);
  await cdp('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
  assert.equal(await read("document.documentElement.scrollWidth===innerWidth && new Set([...document.querySelector('#task-23 .gallery').children].map(e=>e.offsetTop)).size===4"),true);
  await read("document.querySelector('#task-119-call-5 .open').click()");
  assert.equal(await read("document.querySelector('#previous').disabled && document.querySelector('dialog').getBoundingClientRect().right<=innerWidth"),true);
  assert.deepEqual(errors,[]);
  console.log('OK: RUN-0054, six pre-call diagrams and two post-report archives, live original links, desktop/phone layouts, evidence and navigation.');
} finally {
  browser.kill('SIGTERM'); await exited;
  await rm(profile,{recursive:true,force:true,maxRetries:4});
}
