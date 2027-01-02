/* The live client with the real catalog and in-memory transports. Never uses a network. */
"use strict";
const assert=require("node:assert/strict");
const {createHash}=require("node:crypto");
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
const historySource=/const SAME_SERVICE=Object\.freeze\((\{[^{}]*\})\);/;
const longerSource=/const LONGER_WAIT=Object\.freeze\((\{[^{}]*\})\);/;
const synthetic=bits=>Object.fromEntries(upgrade.services.map(name=>[name,name==="Pothole"?bits:"0".repeat(23)]));
const missingFlags=synthetic("0".repeat(23)),allDays=synthetic("1".repeat(23));

function visit({practice=false,options=false,age=1200,description="Deep hole on road",status="open",service="Pothole",delay=false,at=clock,
                withhold=false,tenth=3,days=null,table=null,longer=null,fault=null}={}){
  const calls=[],requests=[],handles=new Map(),nodes=new Map();
  let now=at,timer=0,complete,clockDelta=0;
  const timeout=(callback,wait)=>{handles.set(++timer,{at:now+wait,callback});return timer;};
  function advance(delta,fire=true){
    now+=delta;
    if(!fire)return;
    for(const [key,item] of [...handles])if(item.at<=now&&handles.delete(key))item.callback();
  }
  class Control {
    constructor(){
      this.children=[];this.attrs={};this.events={};
      this.value="";this.textContent="";this.hidden=false;
      this.checked=false;this.disabled=false;this.open=false;
      this.firstChild={nodeValue:""};this.classList={toggle(){}};
    }
    append(...children){
      for(const el of children){
        if(el.parentElement)el.parentElement.children=el.parentElement.children.filter(other=>other!==el);
        el.parentElement=this;
        this.children.push(el);
      }
    }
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
  // The separately loaded filing navigator controls section visibility.
  get("reported").hidden=fault==="hidden-section";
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
      result={method,state:"ready",tenth};
      if(data.length===7){
        assert.equal(data[0],upgrade.v2.version);
        result.area=!practice&&data[6]>0;
        result.days=days??(!practice&&data[3]<3600?1:7);
        if(practice)result.tenth=data[3]<3600?5:3;
      }
      if(withhold)result={state:"limited"};
      if(practice&&data[3]>=604800&&data[3]<2592000&&
         ["Pruning Request","Sidewalk Repair","Street Light Outage"].includes(upgrade.services[data[1]])){
        result={state:"limited"};
      }
      if(fault==="busy")throw new Error("simulated transport failure");
      if(fault==="extra")result={state:"limited",extra:true};
      if(delay)await new Promise(res=>{complete=res;});
    }else{
      assert.equal(practice,false,"offline client attempted a City lookup");
      assert.ok(url.startsWith("https://311.boston.gov/open311/v2/requests/"));
      const key=url.split("/").pop().slice(0,-5);
      assert.equal(opts.method,"GET");assert.equal(opts.credentials,"omit");
      if(fault==="missing")throw new Error("unavailable");
      result=[{service_request_id:key,service_name:service,status,description,
        requested_datetime:new Date(now-age*1000).toISOString(),address:"Never sent",status_notes:"Never sent"}];
      if(fault==="ambiguous")result[0].times_reopened=1;
    }
    let encoded=JSON.stringify(result);
    if(url==="/v1/forecast"&&fault==="duplicate")encoded='{"state":"failure","\\u0073tate":"limited"}';
    const r=new Response(encoded,{headers:{"Content-Type":"application/json"}});
    Object.defineProperty(r,"url",{value:url});return r;
  };
  const DateForTest=class extends Date {static now(){return now;}};
  const script=table||longer?app
    .replace(historySource,"const SAME_SERVICE=Object.freeze("+JSON.stringify(table||missingFlags)+");")
    .replace(longerSource,"const LONGER_WAIT=Object.freeze("+JSON.stringify(longer||missingFlags)+");"):app;
  vm.runInNewContext(practice?walkthrough.app:script,{window,document,residentPolicy,residentConfig:options?upgrade:config,
    fetch,Date:DateForTest,AbortController,performance:{now:()=>now-at+clockDelta},Option:Control,
    MutationObserver:class {observe(){}}});
  const lookup=async checked=>{
    get("reference").value=String(1).padStart(6,"0");
    await get("reference").fire("input");
    get("lookup-words").checked=checked;
    await get("lookup").fire("submit");
  };
  return {get,window,document,calls,requests,advance,lookup,skipClock:ms=>{clockDelta+=ms;},complete:()=>complete()};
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
    assert.match(el("headline").textContent,/Unlikely to close/);
    assert.match(el("frequency").textContent,/3 in 10/);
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
    assert.equal(el("frequency").textContent,"");
    assert.equal(el("frequency").hidden,true);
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
  assert.match(el("headline").textContent,/Example.*even chance/);
  assert.match(el("frequency").textContent,/5 in 10/);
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
    assert.match(el("headline").textContent,age===120?/Example.*even chance.*of filing/:/Example.*Unlikely.*next week/);
    assert.match(el("frequency").textContent,age===120?/5 in 10.*of filing/:/3 in 10.*after this check/);
    assert.match(el("summary").textContent,/In this example/);
    await el("another").fire();
  }
  for(const page of [html,walkthrough.html]){
    assert.match(page,/aria-describedby="result-service state checked summary caveat basis follow-note"/);
    assert.match(page,/<details id="explanation">[\s\S]*?id="frequency"[\s\S]*?id="basis"[\s\S]*?<\/details>/);
  }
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
    assert.match(el("headline").textContent,/24 hours of filing/);
    assert.match(el("frequency").textContent,/24 hours of filing/);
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
  assert.match(older.get("headline").textContent,/in the next week/);
  assert.match(older.get("frequency").textContent,/week after this check/);
  const newReport=visit({age:11,options:true});
  await newReport.lookup(true);
  await newReport.get("confirm").fire();
  assert.equal(newReport.calls[1].data[3],11);
  assert.equal(newReport.calls[1].data[4],true);
  assert.match(newReport.get("headline").textContent,/24 hours of filing/);
  assert.match(newReport.get("frequency").textContent,/24 hours of filing/);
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

async function residentOutcomes(){
  // Every number accepted by the released contract has a direction derived
  // from that rounded number only. The disclosure keeps the original value.
  for(const tenth of [1,2,3,4,5,6,7,8,9])for(const age of [1200,14400]){
    const p=visit({age,options:true,tenth}),el=p.get;
    assert.equal(el("lookup-loading").hidden,true);
    assert.equal(el("lookup-area").hidden,false);
    await p.lookup(false);
    el("confirm").focus();
    await el("confirm").fire();
    const direction=tenth===5?"About an even chance of closure":tenth>5?"Likely to close":"Unlikely to close";
    const period=age<3600?"within 24 hours of filing":"in the next week";
    assert.equal(el("headline").textContent,direction+" "+period);
    assert.doesNotMatch(el("headline").textContent,/in 10/);
    assert.doesNotMatch(el("summary").textContent,/in 10|half|City records|will close/i);
    assert.equal(el("summary").textContent,"This estimate runs through "+(age<3600?"Tuesday, Apr 13 at 11:40 AM EDT.":"Monday, Apr 19 at 12:00 PM EDT."));
    assert.match(el("caveat").textContent,/mark a report closed before the work is done/);
    assert.ok(el("frequency").textContent.startsWith("About "+tenth+" in 10 "));
    assert.equal(el("frequency").hidden,false);
    assert.equal(el("explanation").open,false);
    assert.equal(el("tracker").parentElement,el("follow-up"));
    assert.equal(p.document.activeElement,el("result"));
    assert.equal(el("announce").textContent,"");
    assert.notEqual(el("basis").textContent,"");
    await el("another").fire();
    assert.equal(el("frequency").textContent,"");
    assert.equal(el("tracker").parentElement,el("tracker-home"));
  }
  const week=visit({age:300,days:7,options:true});
  await week.lookup(false);await week.get("confirm").fire();
  assert.match(week.get("headline").textContent,/within a week of filing/);
  assert.match(week.get("summary").textContent,/Apr 19.*11:55.*EDT/);
  for(const withhold of [false,true])for(const [service,action] of [
    ["Pothole",/whether a repair/],["Pruning Request",/tree has been inspected/],["Litter & Debris",/cleanup/]
  ]){
    const p=visit({options:true,age:604800,withhold,service}),el=p.get;
    await p.lookup(false);await el("confirm").fire();
    assert.equal(el("state").textContent,"Open for 7 days");
    assert.equal(el("follow-note").hidden,false);
    assert.match(el("follow-note").textContent,action);
    assert.equal(el("tracker").parentElement,el("follow-up"));
    assert.equal(el("frequency").hidden,withhold);
    if(withhold){
      assert.equal(el("frequency").textContent,"");
      assert.doesNotMatch(el("headline").textContent+el("summary").textContent,/in 10|next week|likely to close|even chance/i);
    }else{
      assert.match(el("headline").textContent,/Unlikely to close in the next week/);
      assert.match(el("frequency").textContent,/3 in 10.*still open this long.*week after this check/);
    }
    p.advance(91000);
    assert.equal(el("result").hidden,true);
    assert.equal(el("follow-note").textContent,"");
    assert.equal(el("tracker").parentElement,el("tracker-home"));
    assert.equal(el("lookup-area").hidden,false);
  }
}

async function manualRecovery(){
  for(const expire of [false,true])for(const phrase of ["","12345","Кратер"]){
    const page=visit({options:true}),m=page.get;
    await m("manual-choice").fire();
    m("service").value="Pothole";m("status").value="open";m("opened").value="2027-04-12T11:30";
    await m("manual").fire("input",m("opened"));
    m("manual-district").value="3";
    m("manual-words").checked=true;
    await m("manual").fire("input",m("manual-words"));
    m("details").value=phrase;
    await m("manual").fire("input",m("details"));
    await m("manual").fire("submit");
    assert.equal(page.calls.length,0,"filtering cannot silently change the user's choice");
    assert.equal(page.document.activeElement,m("without-words"));
    assert.equal(m("manual-filter").hidden,false);
    if(expire){
      await m("without-words").fire();
      assert.deepEqual(page.calls[0].data.slice(4),[false,[],3]);
    }else{
      m("details").value="Deep hole in road";
      await m("manual").fire("input",m("details"));
      assert.equal(m("manual-filter").hidden,true);
      assert.equal(m("manual-submit").hidden,false);
      await m("without-words").fire();
      assert.equal(page.calls.length,0);
      await m("manual").fire("submit");
      assert.equal(page.calls[0].data[4],true);
      assert.ok(page.calls[0].data[5].length>0);
    }
    assert.equal(page.calls.length,1);
    assert.equal(page.calls[0].url,"/v1/forecast");
    assert.equal(m("manual-filter").hidden,true);
    assert.equal(m("details").value,"");
    assert.equal(m("manual-words").checked,false);
    assert.equal(m("another").textContent,"Start again");
    if(expire)page.advance(91000);
    else await m("another").fire();
    assert.equal(m("result").hidden,true);
    assert.equal(m("manual-area").hidden,false);
    assert.equal(m("lookup-area").hidden,true);
    assert.equal(m("manual-words").checked,false);
    assert.equal(m("manual-district").value,"0");
    assert.equal(m("manual-submit").hidden,false);
    assert.equal(page.document.activeElement,m("manual-title"));
    assert.equal(page.calls.length,1);
  }
  const empty=visit({description:"12345",options:true});
  await empty.lookup(true);
  assert.equal(empty.get("words").disabled,true);
  assert.match(empty.get("confirm").textContent,/without the description/);
  assert.equal(empty.calls.length,1);
  await empty.get("confirm").fire();
  assert.deepEqual(empty.calls[1].data.slice(4),[false,[],0]);
}

async function weekOldRequests(){
  // This is a display test for every label, independent of which forecasts
  // the worker can support. The held path must work without a probability.
  for(const service of upgrade.services){
    const p=visit({age:604800,service,options:true,withhold:true}),el=p.get;
    await p.lookup(false);
    await el("confirm").fire();
    assert.equal(p.calls.length,2);
    assert.equal(p.calls[1].data[3],604800);
    assert.match(el("follow-note").textContent,/^If there’s no update, ask 311 /);
    assert.doesNotMatch(el("follow-note").textContent,/which team has your report|\d+ in 10|deadline/i);
    assert.equal(el("frequency").hidden,true);
    assert.equal(el("tracker").parentElement,el("follow-up"));
  }
  for(const status of ["closed","transferred","reopened","unknown"]){
    const p=visit({age:604800,options:true,status});
    await p.lookup(false);
    assert.equal(p.calls.length,1);
    assert.equal(p.get("frequency").textContent,"");
    assert.equal(p.get("follow-note").textContent,"");
    assert.doesNotMatch(p.get("headline").textContent,/likely|even chance/i);
  }
  const month=visit({age:31*86400,options:true});
  await month.lookup(true);
  assert.equal(month.calls.length,1);
  assert.equal(month.get("state").textContent,"Open over 30 days");
  assert.match(month.get("follow-note").textContent,/repair/);
  const stale=visit({age:604800,options:true,delay:true});
  await stale.lookup(false);
  await stale.get("confirm").fire();
  stale.advance(91000);stale.complete();await tick();
  assert.equal(stale.get("result").hidden,true);
  assert.equal(stale.get("follow-note").textContent,"");
  assert.equal(stale.get("tracker").parentElement,stale.get("tracker-home"));
}

async function elapsedDeadlines(){
  // The day starts at filing. The later week starts at the observed check.
  // Both are elapsed-time questions, even across Boston's offset changes.
  for(const [at,first,later] of [
    ["2027-03-13T13:30:00Z",/Mar 14.*9:10 AM EDT/,/Mar 20.*9:30 AM EDT/],
    ["2027-11-06T13:30:00Z",/Nov 7.*8:10 AM EST/,/Nov 13.*8:30 AM EST/]
  ]){
    for(const age of [1200,604800]){
      const p=visit({at:Date.parse(at),age,options:true});
      await p.lookup(false);await p.get("confirm").fire();
      assert.match(p.get("summary").textContent,age===1200?first:later);
      assert.match(p.get("dates").children[2].children[1].textContent,age===1200?first:later);
    }
  }
}

const DAY=86400;
const historyTitles=["How similar waits went","This wait is longer than usual"];
const historical=el=>historyTitles.includes(el("headline").textContent);
async function compareCase(changes={},consent=false){
  const p=visit({options:true,age:7*DAY,withhold:true,table:allDays,...changes});
  await p.lookup(consent);
  assert.equal(historical(p.get),false,"no historical comparison before confirmation");
  if(!p.get("confirm").hidden)await p.get("confirm").fire();
  return p;
}
async function syntheticComparison(){
  for(const age of [7*DAY,7*DAY+10,8*DAY-1,29*DAY,30*DAY-1]){
    for(const use of [true,false]){
      const p=await compareCase({age},use),el=p.get;
      assert.equal(historical(el),true);
      assert.equal(el("frequency").textContent,"");
      assert.equal(el("frequency").hidden,true);
      assert.match(el("summary").textContent,/City records through Nov 22, 2026.*of this type.*still open a week later/);
      assert.match(el("caveat").textContent,/can’t predict your wait.*before the work is done/);
      assert.match(el("method").textContent,/only the issue type and full days.*Description words and neighborhood don’t affect/);
      assert.match(el("basis").textContent,/Historical context only/);
      assert.match(el("follow-note").textContent,/ask 311/);
      assert.equal(el("tracker").parentElement,el("follow-up"));
      assert.equal(el("dates").children.length,2);
      assert.equal(p.calls.length,2);
      assert.equal(p.calls[1].data[4],use);
      assert.equal(p.calls[1].data[6],0);
    }
  }
  for(const input of [
    {age:7*DAY-.001},{age:30*DAY},{age:30*DAY+.001},{age:31*DAY},{options:false},{status:"closed"},
    {status:"transferred"},{status:"reopened"},{status:"unknown"},{service:"Other"},{service:"Illegal Graffiti"},
    {service:"Litter & Debris"},{fault:"ambiguous"},{fault:"busy"},{fault:"extra"},{fault:"missing"},
    {fault:"hidden-section"},
    {table:synthetic("0".repeat(23))},{table:synthetic("1".repeat(22))},{table:synthetic("X".repeat(23))},
    {table:{Pothole:"1".repeat(23)}},{table:{...synthetic("1".repeat(23)),Unlisted:"1".repeat(23)}}
  ]){
    for(const extra of Object.hasOwn(input,"table")?[{}]:[{},{table:missingFlags,longer:allDays}]){
      const p=await compareCase({...input,...extra}),el=p.get;
      assert.equal(historical(el),false);
      for(const key of ["headline","summary","basis","method","announce"]){
        assert.doesNotMatch(el(key).textContent,/still open a week later|How similar waits went|longer than usual|Historical context only/);
      }
    }
  }
  const singleDay=synthetic("10"+"0".repeat(21));
  assert.equal(historical((await compareCase({age:8*DAY,table:singleDay})).get),false);
  const numbered=await compareCase({withhold:false});
  assert.match(numbered.get("headline").textContent,/Unlikely to close in the next week/);
  assert.match(numbered.get("frequency").textContent,/3 in 10/);
  const demo=visit({options:true,table:singleDay,withhold:true}),choose=demo.get;
  await choose("example-choice").fire();
  choose("sample-age").value="604800";await choose("sample-age").fire("change");
  await choose("try-example").fire();
  assert.equal(historical(choose),false);
  const manual=visit({options:true,withhold:true,table:singleDay}),m=manual.get;
  await m("manual-choice").fire();
  m("service").value="Pothole";m("status").value="open";m("opened").value="2027-04-05T12:00";
  await m("manual").fire("input",m("opened"));await m("manual").fire("submit");
  assert.equal(historical(m),true);
  assert.match(m("method").textContent,/No status was retrieved/);
  manual.advance(90000);
  assert.equal(m("manual-area").hidden,false);
  assert.equal(historical(m),false);
  assert.equal(m("summary").textContent,"");
  assert.equal(manual.calls.length,1);
}

async function longerWait(){
  for(const age of [7*DAY,8*DAY-.001,29*DAY,30*DAY-.001]){
    for(const use of [true,false]){
      const p=await compareCase({age,table:missingFlags,longer:allDays},use),el=p.get;
      assert.equal(el("headline").textContent,historyTitles[1]);
      assert.match(el("summary").textContent,/City records through Nov 22, 2026.*already been marked closed.*transfers or duplicates/);
      assert.doesNotMatch(el("summary").textContent,/a week later|in 10|will close/);
      assert.match(el("caveat").textContent,/can’t predict your wait.*before the work is done/);
      assert.match(el("follow-note").textContent,/ask 311/);
      assert.equal(el("frequency").hidden,true);
      assert.equal(el("dates").children.length,2);
      assert.equal(p.calls.length,2);
      const both=await compareCase({age,table:allDays,longer:allDays},use);
      assert.equal(both.get("headline").textContent,historyTitles[0]);
      const predicted=await compareCase({age,table:allDays,longer:allDays,withhold:false},use);
      assert.match(predicted.get("headline").textContent,/Unlikely to close in the next week/);
      assert.match(predicted.get("frequency").textContent,/3 in 10/);
    }
  }
  for(const bad of [{table:allDays,longer:{}},{table:{},longer:allDays},{table:missingFlags,longer:synthetic("1".repeat(24))}]){
    const p=await compareCase(bad);
    assert.equal(historical(p.get),false);
  }
  const p=await compareCase({age:9*DAY-.7,table:missingFlags,longer:allDays});
  p.advance(699);assert.ok(historical(p.get));p.advance(1);
  assert.equal(p.get("result").hidden,true);
  const delayed=await compareCase({age:9*DAY-.7,table:missingFlags,longer:allDays,delay:true});
  delayed.advance(700);delayed.complete();await tick();
  assert.match(delayed.get("notice").textContent,/expired/);
  assert.equal(delayed.get("result").hidden,true);
}

async function comparisonBoundaries(){
  // Use the exact opening millisecond even when the model slot began much earlier.
  for(const day of [8,17,30]){
    const p=await compareCase({age:day*DAY-.751,at:clock+189200});
    assert.equal(p.calls[1].data[3],day*DAY-1);
    p.advance(750);
    assert.ok(historical(p.get));
    p.advance(1);
    assert.equal(p.get("result").hidden,true);
    assert.equal(p.get("summary").textContent,"");
    assert.match(p.get("notice").textContent,/expired/);
    assert.equal(p.calls.length,2);
    const delayed=await compareCase({age:day*DAY-.751,delay:true});
    delayed.advance(751);delayed.complete();await tick();
    assert.equal(delayed.get("result").hidden,true);
    assert.match(delayed.get("notice").textContent,/expired/);
    assert.equal(delayed.get("summary").textContent,"");
  }
  const fresh=await compareCase();
  fresh.advance(89999);assert.ok(historical(fresh.get));fresh.advance(1);
  assert.equal(fresh.get("result").hidden,true);
  for(const delta of [-1,1001]){
    const paused=await compareCase({age:8*DAY-1});
    paused.advance(delta,false);await paused.window.fire("focus");
    assert.equal(historical(paused.get),false);
    assert.match(paused.get("notice").textContent,/expired/);
  }
  const hidden=await compareCase();
  hidden.document.hidden=true;await hidden.document.fire("visibilitychange");
  assert.equal(hidden.get("summary").textContent,"");
  assert.equal(hidden.get("follow-note").textContent,"");
  const abandoned=await compareCase({delay:true});
  abandoned.document.hidden=true;await abandoned.document.fire("visibilitychange");
  abandoned.complete();await tick();
  assert.equal(historical(abandoned.get),false);
  assert.equal(abandoned.get("result").hidden,true);
  assert.equal(abandoned.get("summary").textContent,"");
}

async function approvedComparisons(){
  // Exercise each publicly approved group flag with an invented, open report.
  // A matched statement conveys no numerical forecast or individual outcome.
  function checked(pattern,digest){
    const raw=app.match(pattern)[1].replaceAll("\r\n","\n")+"\n";
    assert.equal(createHash("sha256").update(raw).digest("hex"),digest);
    const table=JSON.parse(raw);
    assert.equal(Object.keys(table).length,30);
    for(const service of upgrade.services)assert.match(table[service],/^[01]{23}$/);
    assert.notEqual(JSON.stringify(JSON.parse(walkthrough.app.match(pattern)[1])),JSON.stringify(table));
    return table;
  }
  const first=checked(historySource,"357268d9e37c7211889df0b54f9c1814722b94d33aad2f5090927f9b93aad9b0");
  const second=checked(longerSource,"8c2a7f9e6edb810a60e62190555928547cd26880d2f1c0c733474cc749a3f33e");
  for(const service of upgrade.services)for(let day=7;day<30;day++){
    const p=await compareCase({service,age:day*DAY,table:null,longer:null});
    const expected=first[service][day-7]==="1"?historyTitles[0]:second[service][day-7]==="1"?
      historyTitles[1]:"We can’t estimate this wait";
    assert.equal(p.get("headline").textContent,expected);
    assert.equal(p.get("frequency").hidden,true);
    assert.equal(p.get("follow-note").hidden,false);
    assert.equal(p.get("tracker").parentElement,p.get("follow-up"));
    assert.equal(p.calls.length,2);
  }
}

async function imaginedComparisons(){
  assert.doesNotMatch(walkthrough.app,/Nov 22, 2026|In City records through/);
  for(const [index,expected] of [[8,/Example.*Unlikely/],[9,/can’t estimate/],
      [10,/Example.*similar waits/],[11,/Example.*longer than usual/]]){
    const p=visit({practice:true,options:true}),el=p.get;
    el("reference").value=String(index).padStart(6,"0");
    await el("reference").fire("input");await el("lookup").fire("submit");
    assert.equal(p.calls.length,0);
    await el("confirm").fire();
    assert.equal(p.calls.length,1);assert.equal(p.calls[0].url,"/v1/forecast");
    assert.match(el("headline").textContent,expected);
    assert.equal(el("frequency").hidden,index!==8);
    if(index>=10)assert.match(el("summary").textContent,/made-up example/);
    assert.match(el("basis").textContent,/Illustration only/);
  }
}

async function overdueCallbacks(){
  // A suspended timer may fire only after focus returns or a reply is delivered.
  for(const check of [{},{confirming:true},{status:"closed"},{status:"transferred"},
                      {withhold:true,table:allDays},{withhold:true,table:missingFlags}]){
    for(const elapsedOnly of [false,true]){
      const p=visit({at:clock,age:7*DAY,options:true,...check});
      await p.lookup(false);
      if(!check.confirming&&!p.get("confirm").hidden)await p.get("confirm").fire();
      assert.equal(p.get("result").hidden,false);
      const old=p.calls.length;
      if(elapsedOnly)p.skipClock(91000);
      else p.advance(91000,false);
      await p.window.fire("focus");
      assert.equal(p.get("result").hidden,true);
      assert.equal(p.get("summary").textContent,"");
      assert.match(p.get("notice").textContent,/expired/);
      assert.equal(p.calls.length,old);
    }
  }
  for(const ms of [74999,75000,89000]){
    const p=visit({options:true});
    await p.lookup(false);
    p.advance(ms);
    assert.equal(p.get("confirm").hidden,ms>=75000);
    await p.get("confirm").fire();
    assert.equal(p.calls.length,ms<75000?2:1);
  }
  for(const delay of [50999,51000,60000])for(const withhold of [true,false]){
    const p=await compareCase({withhold,delay:true});
    p.advance(delay,false);p.complete();await tick();
    assert.equal(historical(p.get),withhold&&delay<51000);
    assert.equal(p.get("frequency").hidden,withhold||delay>=51000);
    if(delay>=51000)assert.match(p.get("headline").textContent,/unavailable/);
  }
  const malformed=await compareCase({fault:"duplicate"});
  assert.equal(historical(malformed.get),false);
  assert.equal(malformed.get("frequency").hidden,true);
  assert.match(malformed.get("headline").textContent,/unavailable/);
}

async function recoveryAndExamples(){
  const p=visit({options:true}),el=p.get;
  await el("manual-choice").fire();
  el("service").value="Utility Contractor Complaints";
  await el("manual").fire("input",el("service"));
  assert.equal(el("service-note").hidden,false);
  assert.match(el("service-note").textContent,/Utility Contractor Complaints/);
  el("service").value="Pothole";el("opened").value="2027-04-05T12:00";el("status").value="open";
  await el("manual").fire("input",el("opened"));
  await el("manual").fire("submit");
  p.advance(90000);
  assert.equal(el("notice").parentElement,el("manual-expiry"));
  assert.equal(el("service-note").hidden,true);
  assert.equal(el("service-note").textContent,"");
  assert.equal(p.document.activeElement,el("manual-title"));
  await el("manual").fire("input",el("service"));
  assert.equal(el("notice").hidden,true);
  await el("back-manual").fire();
  await el("example-choice").fire();
  assert.match(el("intro-text").textContent,/1 week/);
  el("sample-age").value="604800";await el("sample-age").fire("change");
  el("sample-words").checked=true;
  await el("choose").fire();
  for(const button of el("options").children)assert.match(button.children[1].children[0].textContent,/Open for 1 week/);
  await el("options").children[1].fire();
  assert.equal(el("sample-age").value,"604800");
  assert.equal(el("sample-words").checked,false);
  await el("try-example").fire();
  assert.deepEqual(p.calls.at(-1).data.slice(3),[604800,false,[],0]);
  await el("back-example").fire();await el("example-choice").fire();
  assert.equal(el("sample-age").value,"1800");
  const early=visit({at:Date.parse("2026-12-30T04:59:59.999Z"),options:true});
  await early.get("example-choice").fire();
  assert.doesNotMatch(early.get("intro-text").textContent,/1 week/);
  assert.match(html,/<select id="status" required aria-describedby="status-note">/);
  assert.match(html,/id="status-note">.*never transferred or reopened/);
}

(async()=>{
  assert.doesNotMatch(html,/winter study|prospective evaluation/i);
  assert.match(html,/<div id="lookup-area" hidden>/);
  assert.match(html,/<p id="guide-loading"[\s\S]*?https:\/\/311\.boston\.gov\//);
  await checkWalkthrough();await examples();await matching();await boundaries();await optionalDistricts();
  await residentOutcomes();await manualRecovery();await weekOldRequests();await elapsedDeadlines();
  await syntheticComparison();await comparisonBoundaries();await longerWait();
  await approvedComparisons();await imaginedComparisons();
  await overdueCallbacks();await recoveryAndExamples();
  process.stdout.write("pass");
})().catch(e=>{console.error(e);process.exitCode=1;});
