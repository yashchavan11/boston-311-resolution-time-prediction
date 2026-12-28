/* Exercise the private UI with a simulated browser, clock and local responses only. */
"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const root = path.resolve(__dirname, "../../b311/resident_lab");
const html = fs.readFileSync(path.join(root, "panel.html"), "utf8");
const script = fs.readFileSync(path.join(root, "resident.js"), "utf8");
const now = Date.parse("2026-12-27T18:00:00Z");
const tick = () => new Promise(resolve => setImmediate(resolve));
const reply = {status:"open", source:"city", service:"Pothole", reason:"ready", elapsedMinutes:30,
  opened:"2026-12-27T17:30:00Z", checked:"2026-12-27T18:00:00Z", moment:"intake",
  tenth:5, usedText:true, until:"2027-01-03T17:30:00Z"};

class Item {
  constructor(tag) {
    this.tag=tag;
    this.checked=this.hidden=false;
    this.value=this.textContent="";
    this.children=[];
    this.events=new Map();
    this.attributes=new Map();
    this.classList={toggle(){}};
  }
  setAttribute(key,value) { this.attributes.set(key,value); }
  hasAttribute(key) { return this.attributes.has(key); }
  removeAttribute(key) { this.attributes.delete(key); }
  toggleAttribute(key,on) { if(on)this.setAttribute(key,"");else this.removeAttribute(key); }
  addEventListener(name,fn) { this.events.set(name,fn); }
  fire(name,target=this) { return this.events.get(name)?.({target, preventDefault(){}}); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children=nodes;this.textContent=""; }
  prepend(value) { this.textContent=value+this.textContent; }
  contains(el) { return this.children.includes(el); }
  cloneNode() { return new Item(this.tag); }
  querySelector(tag) { return this.children.find(c=>c.tag===tag); }
  reset() { for(const child of this.children) { child.value="";child.checked=false; } }
  closest() { return this; }
  after() {}
  focus() {}
  scrollIntoView() {}
}

async function makePage({invented=false, date=now}={}) {
  const items=new Map();
  for (const [, tag, id, rest] of html.matchAll(/<([\w-]+)[^>]*?\sid="([^"]+)"([^>]*)>/g)) {
    const element=new Item(tag);
    element.hidden=rest.includes("hidden");
    items.set(id,element);
  }
  const get=id=>items.get(id);
  const document=new Item("document"),window=new Item("window");
  document.getElementById=get;
  document.createElement=tag=>new Item(tag);
  document.createElementNS=(_,tag)=>new Item(tag);
  document.querySelector=()=>({content:"generated"});
  document.querySelectorAll=()=>[];
  const lookup=get("lookup-form"),manual=get("manual-form"),submit=new Item("button[type=submit]");
  lookup.append(submit,...["permission","reference","continuous","use-text","reported-date"].map(get));
  const submitDetails=new Item("button[type=submit]");
  manual.append(submitDetails,...["manual-date","manual-issue","manual-time","manual-state","short-text"].map(get));
  get("start-panel").querySelectorAll=()=>[submit,submitDetails,...get("sample-list").children];
  const jobs=new Map(),requests=[];
  let count=0;
  window.setTimeout=(job,ms)=>{jobs.set(++count,{job,ms});return count;};
  window.clearTimeout=id=>jobs.delete(id);
  const clock=class extends Date {
    constructor(...args){super(...(args.length?args:[date]));}
    static now(){return date;}
  };
  function fetch(url,options) {
    if (url==="./options") return Promise.resolve({ok:true,json:()=>({invented,direct:!invented,
      services:["Pothole"],excluded:[["2026-11-23","2026-12-22"],["2026-12-28","2027-02-21"]]})});
    return new Promise(resolve=>requests.push({url,options,finish:value=>resolve({ok:true,json:()=>value})}));
  }
  vm.runInNewContext(script,{window,document,Option:Item,Date:clock,Intl,AbortController,fetch});
  await tick();
  assert.equal(get("case-error").hidden,true);
  return {get,lookup,manual,document,requests,submit,submitDetails,jobs};
}

test("only explicit checks submit, with separate consent and no query strings",async()=>{
  const {get,lookup,requests}=await makePage();
  get("reference").value="fiction";
  get("reported-date").value="2026-12-27";
  lookup.fire("submit");
  assert.equal(requests.length,0);
  get("permission").checked=get("continuous").checked=get("use-text").checked=true;
  get("reference").fire("input");
  for(const id of ["permission","continuous","use-text"]) assert.equal(get(id).checked,false);
  get("permission").checked=true;
  lookup.fire("submit");
  assert.equal(requests.length,1);
  const {url,options}=requests[0];
  assert.equal(url,"/case");
  assert.equal(options.method,"POST");
  assert.equal(options.credentials,"omit");
  assert.equal(options.cache,"no-store");
  assert.deepEqual(JSON.parse(options.body),{reference:"fiction",filed:"2026-12-27",permission:true,original:false,useWords:false});
  assert.equal(get("reference").value,"");
  assert.equal(get("permission").checked,false);
});

test("a reserved date clears input and blocks both routes before transport",async()=>{
  const {get,lookup,manual,submit,submitDetails,requests}=await makePage({date:Date.parse("2027-01-20T17:00:00Z")});
  assert.equal(get("date-notice").hidden,false);
  get("reference").value="invented";
  get("reported-date").value="2026-12-28";
  lookup.fire("input",get("reported-date"));
  assert.equal(submit.disabled,true);
  assert.equal(get("reference").value,"");
  get("permission").checked=true;
  lookup.fire("submit");
  get("self-choice").fire("click");
  get("manual-date").value="2026-11-23";
  manual.fire("input",get("manual-date"));
  assert.equal(submitDetails.disabled,true);
  manual.fire("submit");
  assert.equal(requests.length,0);
  get("manual-date").value="2026-12-23";
  manual.fire("input",get("manual-date"));
  assert.equal(submitDetails.disabled,false);
  assert.equal(get("date-notice").hidden,true);
});

test("ten different examples have ten symbols and never share a result with a previous answer",async()=>{
  const {get,requests}=await makePage({invented:true});
  const list=get("sample-list");
  assert.equal(list.children.length,4);
  assert.ok(get("manual-form").hidden&&get("lookup-form").hidden);
  get("sample-toggle").fire("click");
  assert.equal(list.children.length,10);
  assert.equal(new Set(list.children.map(b=>b.children[1].textContent)).size,10);
  assert.equal(new Set(list.children.map(b=>b.children[0].children[0].children[0].attributes.get("d"))).size,10);
  list.children[0].fire("click");
  assert.equal(requests[0].url,"/example");
  requests[0].finish({...reply,source:"example"});
  await tick();
  assert.equal(get("answer-value").children[0].textContent,"Illustration only");
  get("case-again").fire("click");
  assert.ok(get("response").hidden);
  assert.equal(get("answer-value").children.length,0);
  get("sample-toggle").fire("click");
  assert.equal(list.children.length,4);
});

test("a late response cannot reappear after switching modes or hiding the page",async()=>{
  const {get,lookup,document,requests}=await makePage();
  get("permission").checked=true;
  lookup.fire("submit");
  get("self-choice").fire("click");
  assert.equal(requests[0].options.signal.aborted,true);
  requests[0].finish(reply);
  await tick();
  assert.equal(get("response").hidden,true);
  get("short-text").value="artificial";
  document.hidden=true;
  document.fire("visibilitychange");
  assert.equal(get("short-text").value,"");
});

test("a verified result expires with specific guidance and no previous details",async()=>{
  const {get,lookup,requests,jobs}=await makePage();
  get("permission").checked=get("continuous").checked=get("use-text").checked=true;
  lookup.fire("submit");
  assert.equal(JSON.parse(requests[0].options.body).useWords,true);
  requests[0].finish(reply);
  await tick();
  assert.equal(get("response").hidden,false);
  assert.ok(get("case-timeline").children.length>0);
  const expiring=Array.from(jobs.values()).find(t=>t.ms===300000);
  assert.ok(expiring);
  expiring.job();
  assert.match(get("case-error").textContent,/expired/);
  assert.equal(get("case-timeline").children.length,0);
  assert.ok(get("response").hidden);
});
