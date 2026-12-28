/* Verify the real client against controlled responses, including hostile timing. */
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

const root = path.resolve(__dirname, "../../deploy/guide/web");
const html = fs.readFileSync(path.join(root,"index.html"),"utf8");
const code = fs.readFileSync(path.join(root,"guide.js"),"utf8");
const tick = () => new Promise(resolve => setImmediate(resolve));

class Element {
  constructor() {
    this.children=[]; this.attrs={}; this.events={}; this.hidden=false; this.textContent="";
    this.classList={toggle(){}};
  }
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=nodes;this.textContent="";}
  setAttribute(k,v){this.attrs[k]=v;}
  addEventListener(name,listener){this.events[name]=listener;}
  focus(){this.focused=true;}
  contains(value){return value===this || this.children.includes(value);}
  showModal(){this.open=true;}
  close(){this.open=false;this.events.close?.();}
  click(){this.events.click();}
}
function setup() {
  const nodes=new Map();
  for(const match of html.matchAll(/<[^>]*\sid="([^"]+)"[^>]*>/g)){
    assert.ok(!nodes.has(match[1]));
    const value=new Element();
    value.hidden=match[0].includes(" hidden");
    nodes.set(match[1],value);
  }
  const get=k=>{assert.ok(nodes.has(k));return nodes.get(k);};
  const window=new Element(), pending=[], timers=new Map();
  let next=0;
  window.setTimeout=fn=>{timers.set(++next,fn);return next;};
  window.clearTimeout=id=>timers.delete(id);
  const document={getElementById:get,createElement:()=>new Element(),createElementNS:()=>new Element()};
  function fetch(url,opts){
    return new Promise((resolve,reject)=>pending.push({
      url,opts,reject,respond:body=>resolve({ok:true,json:()=>body}),
    }));
  }
  const env={document,window,AbortController,fetch,Image:Element,Intl};
  vm.runInNewContext(code,env,{timeout:3000});
  function choose(index) {
    get("choose").click();
    get("options").children[index].click();
    assert.equal(get("selector").open,false);
  }
  return {get,pending,window,choose,timers,document};
}

function example(intake=false) {
  const checked="2026-12-27T17:00:00Z";
  const opened=intake?"2026-12-27T16:30:00Z":"2026-12-27T05:00:00Z";
  const start=intake?opened:checked;
  return {status:"open",source:"example",elapsedMinutes:intake?30:720,reason:"ready",tenth:intake?5:2,
    moment:intake?"intake":"remaining",method:intake?"adaptive":"incumbent",usedText:intake,
    opened,checked,start,until:new Date(Date.parse(start)+7*86400000).toISOString()};
}

test("visiting, switching views and restoring history never start the model",()=>{
  const {get,pending,window}=setup();
  assert.equal(get("issue").textContent,"Pothole");
  assert.match(get("sample-description").textContent,/Deep hole/);
  assert.ok(!get("start-area").hidden && !get("official-help").hidden);
  get("planning").click();
  get("reported").click();
  window.events.pagehide();
  window.events.pageshow({persisted:true});
  assert.equal(pending.length,0);
  get("try-example").click();
  assert.deepEqual(JSON.parse(pending[0].opts.body),{example:"road"});
  assert.equal(pending.length,1);
  assert.ok(get("start-area").hidden && !get("waiting").hidden && !get("official-help").hidden);
});

test("the result replaces a cold-start announcement without stealing unrelated focus",async()=>{
  const {get,pending,timers,document,choose}=setup();
  get("try-example").click();
  const [slow] = timers.values();
  slow();
  assert.match(get("explain").textContent,/City tracker/);
  pending[0].respond(example(true));
  await tick();
  assert.equal(timers.size,0);
  assert.ok(get("result").focused);
  assert.equal(get("announce").textContent,"");
  choose(0);
  document.activeElement=get("official-help");
  get("result").focused=false;
  pending[1].respond(example());
  await tick();
  assert.equal(get("result").focused,false);
  assert.ok(get("next-action").focused);
  assert.match(get("announce").textContent,/About 2 in 10/);
  assert.doesNotMatch(get("announce").textContent,/Checking|\.\./);
});

test("a response arriving under the picker is announced on dismissal",async()=>{
  for (const ok of [true,false]) {
    const {get,pending}=setup();
    get("try-example").click();
    get("choose").click();
    if (ok) pending[0].respond(example(true));
    else pending[0].reject(new Error("busy"));
    await tick();
    assert.equal(get("announce").textContent,"");
    get("selector").close();
    assert.match(get("announce").textContent,ok?/About 5 in 10/:/unavailable/);
  }
});

test("an expired check leaves the City action available and no old prediction",async()=>{
  const {get,pending,timers}=setup();
  get("try-example").click();
  const [,expire] = timers.values();
  expire();
  pending[0].respond(example(true));
  await tick();
  assert.ok(get("result").hidden && !get("official-help").hidden && !get("retry").hidden);
  assert.equal(get("announce").textContent,"");
  assert.equal(timers.size,0);
});

test("every case selector maps to its own available street scene",()=>{
  const {get,pending,choose}=setup();
  const seen=new Set();
  const keys=["street","road","bin","park","tree","sidewalk","rubbish","prune","sign","overflow"];
  for(const [i,k] of keys.entries()){
    choose(i);
    const image=get("picture").children[0].src;
    assert.equal(image,"./art/"+k+".png");
    const raw=fs.readFileSync(path.join(root,image));
    assert.equal(raw.readUInt32BE(16),384);
    assert.equal(raw.readUInt32BE(20),240);
    seen.add(raw.toString("base64"));
    const {url,opts}=pending.at(-1);
    assert.equal(url,"./v1/example");
    assert.equal(opts.method,"POST");
    assert.equal(opts.cache,"no-store");
    assert.equal(opts.credentials,"omit");
    assert.equal(opts.referrerPolicy,"strict-origin");
    assert.equal(opts.mode,"same-origin");
    assert.deepEqual(JSON.parse(opts.body),{example:k});
  }
  assert.equal(seen.size,10);
  get("planning").click();
  assert.equal(get("picture").children[0].src,"./art/graffiti.png");
  assert.ok(get("case-area").hidden&&!get("file-area").hidden);
  assert.doesNotMatch(html+code,/localStorage|sessionStorage|<form|<input|open311\/v2|fetch\(.+https:/);
});

test("switching samples never mixes responses, cards or clocks",async()=>{
  const {get,pending,choose}=setup();
  choose(0);
  choose(1);
  assert.ok(pending[0].opts.signal.aborted);
  pending[1].respond(example(true));
  await tick();
  assert.equal(get("headline").textContent,"About 5 in 10");
  assert.match(get("summary").textContent,/week of filing/);
  pending[0].respond(example(false));
  await tick();
  assert.equal(get("headline").textContent,"About 5 in 10");
  assert.equal(get("picture").children[0].src,"./art/road.png");
  choose(0);
  assert.ok(get("result").hidden);
  assert.equal(get("headline").textContent,"");
  assert.equal(get("timeline").children.length,0);
  pending[2].respond(example(false));
  await tick();
  assert.match(get("summary").textContent,/week after this check/);
  assert.doesNotMatch(get("summary").textContent,/202[0-9]/);
});

test("a missing answer, stale reply or wrong source can never become a forecast",async()=>{
  const {get,pending,window,choose}=setup();
  choose(0);
  pending[0].reject(new Error("unavailable"));
  await tick();
  assert.ok(get("result").hidden && !get("official-help").hidden && !get("retry").hidden);
  get("retry").click();
  pending[1].respond({...example(),source:"city"});
  await tick();
  assert.ok(get("result").hidden);
  choose(1);
  pending[2].respond({...example(true),tenth:10});
  await tick();
  assert.ok(get("result").hidden);
  choose(0);
  window.events.pagehide();
  pending[3].respond(example());
  await tick();
  assert.ok(get("result").hidden);
  assert.equal(get("headline").textContent,"");
});

test("terminal scenarios have a specific action and no old figure",async()=>{
  const {get,pending,choose}=setup();
  choose(0);
  pending[0].respond(example());
  await tick();
  assert.match(get("headline").textContent,/About 2 in 10/);
  for(const [idx,reason] of [[3,"closed"],[4,"transferred"],[5,"reopened"],[8,"unknown"],[9,"first"]]){
    choose(idx);
    pending.at(-1).respond({...example(),status:reason==="first"?"open":reason,reason,until:null,
      start:null,method:null,moment:null,usedText:false,tenth:null});
    await tick();
    assert.equal(get("result").hidden,false);
    assert.doesNotMatch(get("headline").textContent,/in 10/);
    assert.equal(get("next-action").href,"https://311.boston.gov/");
    assert.equal(get("timeline").children.length,2);
  }
});
