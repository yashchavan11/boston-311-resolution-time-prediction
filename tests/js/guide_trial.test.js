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
  showModal(){this.open=true;}
  close(){this.open=false;}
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
  return {get,pending,window,choose,timers};
}

function example(intake=false) {
  const checked="2026-12-27T17:00:00Z";
  const opened=intake?"2026-12-27T16:30:00Z":"2026-12-27T05:00:00Z";
  const start=intake?opened:checked;
  return {status:"open",source:"example",elapsedMinutes:intake?30:720,reason:"ready",tenth:intake?5:2,
    moment:intake?"intake":"remaining",method:intake?"adaptive":"incumbent",usedText:intake,
    opened,checked,start,until:new Date(Date.parse(start)+7*86400000).toISOString()};
}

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
  pending[0].respond(example());
  await tick();
  assert.match(get("announce").textContent,/About 2 in 10/);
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
