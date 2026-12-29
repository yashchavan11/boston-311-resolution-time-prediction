/* The live client with the real catalog and in-memory transports. Never uses a network. */
"use strict";
const assert=require("node:assert/strict");
const fs=require("node:fs");
const vm=require("node:vm");
const path=require("node:path");
const root=path.resolve(__dirname,"../../deploy/resident");
const html=fs.readFileSync(path.join(root,"web/index.html"),"utf8");
const app=fs.readFileSync(path.join(root,"web/app.js"),"utf8");
const residentPolicy=require(path.join(root,"lookup.js"));
const {config,replies}=JSON.parse(fs.readFileSync(0,"utf8"));
const clock=Date.parse("2027-04-12T16:00:00Z");
const tick=()=>new Promise(resolve=>setImmediate(resolve));

function visit({age=1200,description="Deep hole on road",status="open",service="Pothole",delay=false,at=clock}={}){
  const calls=[],requests=[],handles=new Map(),nodes=new Map();
  let now=at,timer=0,complete;
  const timeout=(callback,wait)=>{handles.set(++timer,{at:now+wait,callback});return timer;};
  function advance(delta){
    now+=delta;
    for(const [key,item] of [...handles])if(item.at<=now&&handles.delete(key))item.callback();
  }
  class Control {
    constructor(){
      this.children=[];this.attrs={};this.events={};
      this.value="";this.textContent="";this.hidden=false;
      this.checked=false;this.disabled=false;this.open=false;
      this.firstChild={nodeValue:""};this.classList={toggle(){}};
    }
    append(...children){this.children.push(...children);}
    replaceChildren(...children){this.children=children;this.textContent="";}
    replaceWith(el){nodes.set(this.id,el);}
    querySelectorAll(){return [];}
    querySelector(){return this.children.find(x=>x.attrs["aria-pressed"]==="true");}
    setAttribute(k,v){this.attrs[k]=v;}
    addEventListener(k,fn){(this.events[k]??=[]).push(fn);}
    reset(){}
    focus(){document.activeElement=this;}
    showModal(){this.open=true;}
    close(){this.open=false;}
    async fire(kind="click",target=this){
      for(const fn of this.events[kind]||[])await fn({preventDefault(){},target});
      await tick();
    }
  }
  const document=new Control(),window=new Control();
  const get=id=>{assert.ok(nodes.has(id),"Missing element "+id);return nodes.get(id);};
  for(const [,attrs,id] of html.matchAll(/<\w+\b([^>]*\bid="([^"]+)"[^>]*)>/g)){
    assert.ok(!nodes.has(id));
    const el=new Control();el.id=id;
    el.hidden=/\bhidden\b/.test(attrs);el.disabled=/\bdisabled\b/.test(attrs);
    nodes.set(id,el);
  }
  document.body=document.activeElement=new Control();
  document.getElementById=get;
  document.createElement=document.createElementNS=()=>new Control();
  window.setTimeout=timeout;window.clearTimeout=i=>handles.delete(i);
  const fetch=async(url,opts)=>{
    const data=opts.body?JSON.parse(opts.body):null;
    calls.push({url,data});requests.push(opts);
    let result;
    if(url==="/v1/example"){
      assert.equal(Object.keys(data).join(),"example");
      result=replies[data.example];
    }else if(url==="/v1/forecast"){
      assert.ok(Array.isArray(data)&&data.length===6);
      const method=data[3]>=3600?"remaining":!data[4]?"structured":data[5].length?"language":"missing";
      result={method,state:"ready",tenth:3};
      if(delay)await new Promise(res=>{complete=res;});
    }else{
      assert.ok(url.startsWith("https://311.boston.gov/open311/v2/requests/"));
      const key=url.split("/").pop().slice(0,-5);
      assert.equal(opts.method,"GET");assert.equal(opts.credentials,"omit");
      result=[{service_request_id:key,service_name:service,status,description,
        requested_datetime:new Date(now-age*1000).toISOString(),address:"Never sent",status_notes:"Never sent"}];
    }
    const r=new Response(JSON.stringify(result),{headers:{"Content-Type":"application/json"}});
    Object.defineProperty(r,"url",{value:url});return r;
  };
  const DateForTest=class extends Date {static now(){return now;}};
  vm.runInNewContext(app,{window,document,residentPolicy,residentConfig:config,
    fetch,Date:DateForTest,AbortController,performance:{now:()=>now-clock},Option:Control,
    MutationObserver:class {observe(){}}});
  const lookup=async checked=>{
    get("reference").value=String(1).padStart(6,"0");
    await get("reference").fire("input");
    get("lookup-words").checked=checked;
    await get("lookup").fire("submit");
  };
  return {get,window,document,calls,requests,advance,lookup,complete:()=>complete()};
}

async function examples(){
  const p=visit(),el=p.get;
  await el("example-choice").fire();
  await el("choose").fire();
  const titles=el("options").children.map(b=>b.children[1].textContent);
  assert.equal(titles.length,10);assert.equal(new Set(titles).size,10);
  await el("close").fire();
  let early=0;
  for(let i=0;i<10;i++){
    await el("choose").fire();
    await el("options").children[i].fire();
    assert.equal(el("sample-words").checked,false);
    assert.equal(el("example-controls").hidden,false);
    const seconds=Number(el("sample-age").value);
    assert.equal(el("sample-words").disabled,seconds>=3600);
    await el("try-example").fire();
    assert.equal(p.calls.at(-1).url,"/v1/forecast");
    assert.deepEqual(p.calls.at(-1).data.slice(3),[seconds,false,[]]);
    assert.match(el("headline").textContent,/3 in 10/);
    assert.match(el("basis").textContent,seconds<3600?/issue type and timing/:/time already open/);
    if(seconds<3600){
      early++;
      await el("another").fire();
      el("sample-words").checked=true;
      await el("try-example").fire();
      const body=p.calls.at(-1).data;
      assert.equal(body[4],true);assert.ok(body[5].length>0&&body[5].every(Number.isInteger));
      assert.match(el("basis").textContent,/description words/);
    }
  }
  assert.equal(early,4);
  for(let i=0;i<7;i++){
    await el("choose").fire();await el("offer-guide").fire();
    assert.equal(el("options").children.length,7);
    await el("options").children[i].fire();
    assert.equal(el("example-controls").hidden,true);
    await el("try-example").fire();
    assert.equal(p.calls.at(-1).url,"/v1/example");
    assert.equal(el("result").hidden,false);
    assert.doesNotMatch(el("headline").textContent,/in 10/);
    assert.equal(el("basis").hidden,true);
  }
  assert.equal(p.calls.length,21);
  assert.ok(p.calls.every(c=>c.url.startsWith("/v1/")));
}

async function matching(){
  for(const start of [true,false])for(const confirm of [true,false]){
    const page=visit(),el=page.get;
    assert.equal(el("lookup-words").checked,false);
    await page.lookup(start);
    assert.equal(page.calls.length,1);
    assert.equal(el("words").checked,start);assert.equal(el("words").disabled,false);
    el("words").checked=confirm;
    await el("confirm").fire();
    const {data,url}=page.calls[1];
    assert.equal(url,"/v1/forecast");
    assert.equal(data[4],confirm);
    assert.equal(data[5].length>0,confirm);
    assert.doesNotMatch(JSON.stringify(data),/BCS|Never sent|hole|road/);
    await el("another").fire();
    assert.equal(el("lookup-words").checked,false);assert.equal(el("words").checked,false);
  }
  for(const options of [{age:3600},{description:""},{description:"credit card near hole"}]){
    const p=visit(options);
    await p.lookup(true);
    assert.equal(p.get("words").disabled,true);assert.equal(p.get("words").checked,false);
    p.get("words").checked=true;
    await p.get("confirm").fire();
    assert.deepEqual(p.calls[1].data.slice(4),[false,[]]);
  }
  for(const options of [{age:55},{status:"closed"},{status:"reopened"},{status:"transferred"},{service:"Other"}]){
    const page=visit(options);
    await page.lookup(true);
    assert.equal(page.calls.length,1);
    assert.equal(page.get("confirm").hidden,true);
    assert.equal(page.get("word-option").hidden,true);
  }
}

async function boundaries(){
  const before=Date.parse("2026-12-30T04:59:59.999Z");
  const period=visit({at:before});
  await period.get("example-choice").fire();
  const available=()=>period.get("sample-age").children.map(el=>el.textContent);
  assert.deepEqual(available(),["30 minutes","4 hours","12 hours","1 day","2 days"]);
  period.advance(1);
  await period.get("sample-age").fire("focus");
  assert.equal(available().at(-1),"1 week");
  assert.equal(period.get("sample-age").value,"1800");
  const test=residentPolicy(config);
  for(const key of test.sampleKeys){
    assert.throws(()=>test.sampleRequest(key,604800,before,false),/restricted/);
    assert.equal(test.sampleRequest(key,604800,before+1,false).reason,"eligible");
    assert.equal(test.sampleRequest(key,172800,before,false).reason,"eligible");
    assert.throws(()=>test.sampleRequest(key,172800,before,true));
  }
  assert.equal(period.calls.length,0);
  const p=visit(),el=p.get;
  await el("manual-choice").fire();
  el("service").value="Pothole";el("status").value="open";
  el("opened").value="2027-04-12T11:56";
  await el("manual").fire("input",el("opened"));
  assert.equal(el("manual-words").disabled,true);
  p.advance(60001);
  assert.equal(el("manual-words").disabled,false);
  el("manual-words").checked=true;await el("manual").fire("input",el("manual-words"));
  el("details").value="Deep hole on road";
  p.advance(55*60000);
  assert.equal(el("manual-words").disabled,true);
  assert.equal(el("details").value,"");
  const late=visit({age:3596,delay:true});
  await late.lookup(true);await late.get("confirm").fire();
  late.advance(4100);late.complete();await tick();
  assert.equal(late.get("result").hidden,true);
  assert.match(late.get("notice").textContent,/expired/);
  const cancelled=visit({delay:true});
  await cancelled.get("example-choice").fire();
  const active=cancelled.get("try-example").fire();
  await tick();await cancelled.get("cancel").fire();
  assert.ok(cancelled.requests[0].signal.aborted);
  cancelled.complete();await active;
  assert.equal(cancelled.get("result").hidden,true);
}

(async()=>{
  assert.doesNotMatch(html,/winter study|prospective evaluation/i);
  await examples();await matching();await boundaries();
  process.stdout.write("pass");
})().catch(e=>{console.error(e);process.exitCode=1;});
