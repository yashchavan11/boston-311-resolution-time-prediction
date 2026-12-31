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
const {config,upgrade,replies,walkthrough}=JSON.parse(fs.readFileSync(0,"utf8"));
const clock=Date.parse("2027-04-12T16:00:00Z");
const tick=()=>new Promise(resolve=>setImmediate(resolve));

function visit({practice=false,options=false,age=1200,description="Deep hole on road",status="open",service="Pothole",delay=false,at=clock}={}){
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
  const markup=practice?walkthrough.html:html;
  for(const [,attrs,id] of markup.matchAll(/<\w+\b([^>]*\bid="([^"]+)"[^>]*)>/g)){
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
      assert.ok(Array.isArray(data)&&data.length===(options?7:6));
      const method=data[3]>=3600?(data[5].length?"remaining-language":"remaining"):!data[4]?"structured":data[5].length?"language":"missing";
      result={method,state:"ready",tenth:3};
      if(data.length===7){
        assert.equal(data[0],upgrade.v2.version);
        result.area=!practice&&data[6]>0;
        result.days=!practice&&data[3]<3600?1:7;
        if(practice)result.tenth=data[3]<3600?5:3;
      }
      if(delay)await new Promise(res=>{complete=res;});
    }else{
      assert.equal(practice,false,"offline client attempted a City lookup");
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
  vm.runInNewContext(practice?walkthrough.app:app,{window,document,residentPolicy,residentConfig:options?upgrade:config,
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

async function checkWalkthrough(){
  // Run the actual generated browser client, including the local report stub.
  const p=visit({practice:true,options:true}),el=p.get;
  await p.lookup(true);
  assert.equal(p.calls.length,0);
  assert.equal(el("confirm").hidden,false);
  el("lookup-district").value="2";
  p.document.activeElement=el("lookup-district");
  await el("confirm").fire();
  assert.equal(p.calls.length,1);
  assert.equal(p.calls[0].url,"/v1/forecast");
  assert.equal(p.calls[0].data[6],2);
  assert.match(el("headline").textContent,/Example.*5 in 10/);
  assert.equal(el("basis").hidden,false);
  assert.match(el("announce").textContent,/Illustration only/);
  assert.doesNotMatch(el("announce").textContent,/Used |Included selected|Retrieved/);
  const facts=el("dates").children.flatMap(pair=>pair.children.map(val=>val.textContent));
  assert.ok(facts.includes("Invented example"));
  assert.doesNotMatch(facts.join(" "),/Historical records|Nov 22, 2026/);
  assert.match(el("method").textContent,/No City lookup or trained model/);
  await el("another").fire();
  await el("example-choice").fire();
  const wait=el("sample-age");
  for(const age of [120,14400]){
    wait.value=String(age);
    await wait.fire("change");
    el("sample-words").checked=true;
    await el("try-example").fire();
    assert.match(el("headline").textContent,age===120?/Example.*5 in 10/:/Example.*3 in 10/);
    assert.match(el("summary").textContent,age===120?/of filing/:/after this check/);
    await el("another").fire();
  }
  assert.match(walkthrough.html,/aria-describedby="result-service state checked summary caveat basis"/);
  assert.ok(p.calls.every(call=>call.url==="/v1/forecast"));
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

async function optionalDistricts(){
  for(const consent of [false,true]){
    const p=visit({options:true}), el=p.get;
    await p.lookup(consent);
    assert.equal(el("lookup-district-wrap").hidden,false);
    assert.equal(el("lookup-district").children.length,26);
    assert.equal(el("lookup-district").value,"0");
    el("lookup-district").value="8";
    await el("confirm").fire();
    const body=p.calls[1].data;
    assert.equal(body[6],8);assert.equal(body[4],consent);
    assert.doesNotMatch(JSON.stringify(body),/BCS|Never sent|Dorchester|road|hole/);
    assert.match(el("summary").textContent,/24 hours of filing/);
    assert.match(el("basis").textContent,/neighborhood/);
    const stop=el("dates").children[2].children[1].textContent;
    assert.match(stop,/Apr 13.*11:40/);
    assert.equal(el("lookup-district").value,"0");
    await el("another").fire();
    p.advance(3001);
    await p.lookup(false);await el("confirm").fire();
    assert.equal(p.calls.length,4);
    assert.equal(p.calls.at(-1).data[6],0);
  }
  const older=visit({age:3600,options:true});
  await older.lookup(true);
  assert.ok(older.get("lookup-district-wrap").hidden);
  await older.get("confirm").fire();
  assert.equal(older.calls[1].data.length,7);
  assert.equal(older.calls[1].data[6],0);
  assert.equal(older.calls[1].data[4],true);
  assert.match(older.get("basis").textContent,/selected words and time already open/);
  assert.match(older.get("summary").textContent,/week after this check/);
  const newReport=visit({age:11,options:true});
  await newReport.lookup(true);
  await newReport.get("confirm").fire();
  assert.equal(newReport.calls[1].data[3],11);
  assert.equal(newReport.calls[1].data[4],true);
  assert.match(newReport.get("summary").textContent,/24 hours of filing/);
  const manual=visit({options:true}),m=manual.get;
  await m("manual-choice").fire();
  m("service").value="Pothole";m("status").value="open";m("opened").value="2027-04-12T11:15";
  await m("manual").fire("input",m("opened"));
  assert.equal(m("manual-district-wrap").hidden,false);
  m("manual-district").value="3";
  await m("manual").fire("submit");
  assert.equal(manual.calls[0].data[6],3);
  assert.equal(m("manual-district").value,"0");
  const sample=visit({options:true}),v=sample.get;
  await v("example-choice").fire();v("sample-district").value="4";
  await v("try-example").fire();
  assert.equal(sample.calls[0].data[6],4);
  await v("another").fire();
  v("sample-age").value="14400";await v("sample-age").fire("change");
  assert.ok(v("sample-district-wrap").hidden);
  assert.equal(v("sample-district").value,"0");
  const active=residentPolicy(upgrade);
  assert.equal(active.sampleInfo("bin").seconds,120);
  for(const key of active.sampleKeys){
    const info=active.sampleInfo(key);
    assert.equal(active.sampleRequest(key,info.seconds,clock,true).reason,"eligible");
  }
  const missing=visit({options:true,description:""});
  await missing.lookup(true);await missing.get("confirm").fire();
  assert.deepEqual(missing.calls[1].data.slice(4),[false,[],0]);
}

(async()=>{
  assert.doesNotMatch(html,/winter study|prospective evaluation/i);
  await checkWalkthrough();await examples();await matching();await boundaries();await optionalDistricts();
  process.stdout.write("pass");
})().catch(e=>{console.error(e);process.exitCode=1;});
