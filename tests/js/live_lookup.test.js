"use strict";
const test=require("node:test");
const assert=require("node:assert/strict");
const factory=require("../../deploy/resident/lookup.js");
const t=Date.parse("2027-01-06T17:00:00Z");
const ref="BCS-"+"0".repeat(7)+"1";
const config={version:27,services:["Pothole","Sidewalk Repair"],vocabulary:["deep","hole","on","road"],works:["road"],
  patterns:Object.fromEntries(["STOP","ADMIN","HINT","STREET","EMAIL","IDENT","PRIVATE","NUMBER","MEDIA_WORDS"].map(s=>[s,"(?!)"]))};
const api=factory(config);
const iso=ms=>new Date(ms).toISOString();
const row=(changes={})=>({service_request_id:ref,requested_datetime:iso(t-1234000),service_name:"Pothole",status:"open",
  address:"invented",description:"deep hole on road",notes:["unused"],photos:["unused"],...changes});
const project=(patch={},use=false)=>api.project(JSON.stringify([row(patch)]),ref,t,use);
const action=()=>new AbortController().signal;

test("real pathway emits only selected categories, age, slot and explicitly permitted tokens",()=>{
  const observed=project({},false);
  assert.equal(observed.reason,"eligible");
  assert.deepEqual(observed.features,[27,0,Math.floor((t-1234000)/300000),1234,false,[]]);
  const enabled=project({},true);
  assert.deepEqual(enabled.features.at(-1),[0,1,2,3]);
  assert.equal(enabled.features[4],true);
  assert.ok(!JSON.stringify(enabled).includes(ref));
  assert.doesNotMatch(JSON.stringify(enabled),/invented|unused|deep|road/);
  assert.equal(project({service_name:"Some unknown name"}).service,null);
  assert.equal(project({service_name:"Illegal Graffiti"}).reason,"unsupported");
  assert.equal(project({service_name:"Needle Pickup"}).reason,"unsupported");
});

test("the offline dropdown exercises the same browser checks without a City fetch",async()=>{
  const vm=require("node:vm"),fs=require("node:fs"),path=require("node:path");
  const stub=fs.readFileSync(path.join(__dirname,"../../benchmarks/service/invented_guide.js"),"utf8");
  const policy=factory({...config,services:[...config.services,"Street Light Outage"]});
  const check=vm.runInNewContext(stub+"\ncheckCity",{policy,Date:class extends Date {static now(){return t;}}});
  const expected=["eligible","eligible","closed","transferred","reopened","first","unsupported"];
  for(const [i,reason] of expected.entries()){
    const result=await check(policy.canonical(String(i+1).padStart(6,"0")),true,action());
    assert.equal(result.reason,reason);
  }
  await assert.rejects(check(ref+"0",false,action()),/unavailable/);
});

test("issue date and visibility are verified locally before using a status",()=>{
  assert.throws(()=>project({requested_datetime:"2026-12-22T23:12:33Z"}),/restricted/);
  assert.throws(()=>project({requested_datetime:"2026-12-23T04:59:59Z"}),/restricted/);
  assert.equal(project({requested_datetime:"2026-12-23T05:00:00Z"}).reason,"eligible");
  assert.equal(project({requested_datetime:"2026-10-01T11:00:00Z"}).reason,"old");
  for(const invalid of [{private:true},{extended_attributes:{hidden:1}},{is_public:false},{redacted:"1"},
    {service_request_id:"different"},{updated_datetime:iso(t+2)},{updated_datetime:iso(t-7000000)},
    {requested_datetime:iso(t+1000)},{requested_datetime:"2026-10-01T11:00:00"},
    {requested_datetime:"2026-02-30T11:00:00Z"},{requested_datetime:null},{extended_attributes:[]}])
      assert.throws(()=>project(invalid));
  assert.throws(()=>api.project(JSON.stringify(row()).replace("{",'{"status":"closed",'),ref,t,false));
  assert.throws(()=>api.project(JSON.stringify([row(),row()]),ref,t,false));
});

test("status exceptions and the first five minutes never reach inference",()=>{
  for(const [patch,want] of [[{status:"closed"},"closed"],[{status:"OTHER"},"unknown"],[{transferred:true},"transferred"],
    [{extended_attributes:{times_reopened:2}},"reopened"],[{reopened:true,transferred:true},"unknown"],
    [{requested_datetime:iso(t-299999)},"first"]]){
    const result=project(patch,true);
    assert.equal(result.reason,want);
    assert.equal(result.features,undefined);
  }
  const early=project({requested_datetime:iso(t-300000)},true);
  assert.equal(early.features[4],true);
  assert.equal(project({requested_datetime:iso(t-3599999)},true).features[4],true);
  assert.deepEqual(project({requested_datetime:iso(t-3600000)},true).features.slice(4),[false,[]]);
  const check=Date.parse("2027-02-10T17:00:00Z");
  const later=age=>api.project(JSON.stringify(row({requested_datetime:iso(check-age)})),ref,check,true);
  assert.equal(later(2592000000).reason,"eligible");
  assert.equal(later(2592000001).reason,"old");
});

test("age limits remain conservative down to a millisecond",()=>{
  for(const [milliseconds,allowed] of [[86399999,9],[86400000,6],[259200000,6],[259200001,3]]){
    const info=project({requested_datetime:iso(t-milliseconds)});
    const reply={state:"ready",method:"remaining",tenth:allowed};
    assert.equal(api.verified(reply,info).tenth,allowed);
    assert.throws(()=>api.verified({...reply,tenth:allowed+1},info));
    assert.throws(()=>api.verified({...reply,method:"language"},info));
    assert.throws(()=>api.verified({...reply,extra:"field"},info));
  }
});

test("confirmation, display and slow replies stop at each model or probability limit",()=>{
  const check=Date.parse("2027-02-07T17:00:00Z");
  const atAge=ms=>api.project(JSON.stringify(row({requested_datetime:iso(check-ms)})),ref,check,true);
  for(const [last,first] of [[3599999,3600000],[86399999,86400000],
                           [259200000,259200001],[2592000000,2592000001]]){
    const pending=atAge(last-9999);
    assert.equal(pending.reason,"eligible");
    assert.equal(api.displayMillis(pending,check),10000);
    const method=pending.age<3600?"language":"remaining";
    const ready=api.verified({state:"ready",method,tenth:3},pending);
    assert.equal(api.displayMillis(ready,check+9999),1);
    assert.equal(api.displayMillis(ready,check+10000),0);
    assert.equal(api.displayMillis(ready,check+51000),0);
    assert.equal(api.displayMillis(atAge(last),check),1);
    const later=atAge(first);
    if(first===2592000001)assert.equal(later.reason,"old");
    else assert.equal(api.displayMillis(later,check),90000);
  }
});

test("a display cannot outlive its observation or precede retrieval",()=>{
  const info={...project(),received:t+65000};
  assert.equal(api.displayMillis(info,t+64999),0);
  assert.equal(api.displayMillis(info,t+65000),25000);
  assert.equal(api.displayMillis(info,t+90000),0);
  assert.equal(api.displayMillis(info,NaN),0);
  const closed=project({status:"closed",requested_datetime:iso(t-3599999)});
  assert.equal(api.displayMillis(closed,t+1000),89000);
});

test("manual Boston clocks reject both daylight saving anomalies and future timestamps",()=>{
  assert.throws(()=>api.manual("Pothole","2026-11-01T01:30",t,""),/date/);
  assert.throws(()=>api.manual("Pothole","2026-03-08T02:30",t,""),/date/);
  assert.throws(()=>api.manual("Pothole","2027-01-06T13:10",t,""),/date/);
  assert.equal(api.manual("Pothole","2027-01-06T11:45",t,"").age,900);
  assert.equal(api.manual("Pothole","2027-01-06T11:45",t,"deep").features[4],true);
});

test("only canonical references reach one fixed Boston URL and the entire body has a deadline",async()=>{
  let calls=0;
  function mock(url,opts){
    calls++;
    assert.ok(url==="https://311.boston.gov/open311/v2/requests/"+ref+".json");
    assert.deepEqual([opts.method,opts.mode,opts.redirect,opts.cache,opts.credentials,opts.referrerPolicy],
      ["GET","cors","error","no-store","omit","no-referrer"]);
    const res=new Response(JSON.stringify(row()),{headers:{"Content-Type":"application/json"}});
    Object.defineProperty(res,"url",{value:url});
    return res;
  }
  let tick=0;
  const check=api.makeReader(mock,()=>t,()=>tick);
  for (const bad of ["", "other", "../case", "test#url", "https://example.invalid/", "1".repeat(33)]){
    await assert.rejects(check(bad,false,action()),/invalid/);
  }
  assert.equal(calls,0);
  assert.equal((await check(ref,false,action())).reason,"eligible");
  await assert.rejects(check(ref,false,action()),/cooldown/);
  assert.equal(calls,1);
  tick+=3000;
  assert.equal((await check(ref,false,action())).status,"open");
  assert.equal(calls,2);
  let time=0;
  const late=api.makeReader((url,o)=>{time=12000;return mock(url,o)},()=>t+time,()=>time);
  await assert.rejects(late(ref,false,action()));
});

test("visible cache age controls both the route and the observation time",async()=>{
  const checker=(age,date,elapsed)=>api.makeReader((url)=>{
    const r=new Response(JSON.stringify(row({requested_datetime:iso(t-elapsed)})),{headers:{
      "content-type":"application/json","Age":String(age),"Date":new Date(t-date).toUTCString()}});
    Object.defineProperty(r,"url",{value:url});
    return r;
  },()=>t,()=>10);
  const out=await checker(55,25000,330000)(ref,true,action());
  assert.equal(out.reason,"first");
  assert.equal(out.received-out.checked,55000);
  assert.equal((await checker(30,40000,3620000)(ref,true,action())).features[4],true);
  await assert.rejects(checker(91,0,400000)(ref,false,action()));
  await assert.rejects(checker(1,95000,400000)(ref,false,action()));
});

test("never retries, honors throttling, caps oversized bodies and rejects missing identity",async()=>{
  let count=0, tick=0;
  const fn=api.makeReader(()=>{count++;return new Response("{}",{status:429,headers:{"Retry-After":"180"}})},()=>t+tick,()=>tick);
  await assert.rejects(fn(ref,false,action()),/cooldown/);
  tick=120000;
  await assert.rejects(fn(ref,false,action()),/cooldown/);
  assert.equal(count,1);
  const large=new Response("x".repeat(1000),{headers:{"Content-Type":"application/json"}});
  await assert.rejects(api.limitedText(large,100,action()));
  const bad=api.makeReader(async()=>new Response("[]",{headers:{"Content-Type":"application/json"}}),()=>t,()=>0);
  await assert.rejects(bad(ref,false,action()));
});

test("a disabled area cannot be selected from an old tab, and unknown fields cannot create a deadline",()=>{
  const upgraded=factory({...config,v2:{version:35,areas:["Allston"],services:[0]}});
  const current=upgraded.project(JSON.stringify(row()),ref,t,true);
  const body=upgraded.options(current,1);
  assert.equal(body.features[6],1);
  assert.equal(body.features[0],35);
  const answer={state:"ready",method:"language",tenth:6,days:1,area:true};
  assert.equal(upgraded.verified(answer,body).days,1);
  assert.throws(()=>upgraded.verified({...answer,days:3},body));
  assert.throws(()=>upgraded.verified({...answer,area:false},body));
  assert.throws(()=>upgraded.verified({...answer,days:true},body));
  assert.throws(()=>upgraded.verified({...answer,words:[0]},body));
  const empty=upgraded.options(upgraded.project(JSON.stringify(row({description:""})),ref,t,true),0);
  assert.throws(()=>upgraded.verified({...answer,method:"missing",area:false},empty));
  const notAvailable=upgraded.project(JSON.stringify(row({service_name:"Sidewalk Repair"})),ref,t,true);
  assert.throws(()=>upgraded.options(notAvailable,1));
  assert.equal(upgraded.options(notAvailable).features[6],0);
  for(const bad of [-1,2,false,"1",1.1])assert.throws(()=>upgraded.options(current,bad));
  assert.throws(()=>api.options(current,1));
});
