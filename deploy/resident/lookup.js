/* Direct browser-to-Boston lookup. No deployment credential or ticket proxy. */
"use strict";
function residentPolicy(config) {
  const {services,vocabulary,patterns} = config;
  const glossary = new Map(vocabulary.map((word,index)=>[word,index]));
  const maxBytes=524288;
  const city="https://311.boston.gov/open311/v2/requests/";
  const dateFmt=new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",
      year:"numeric",month:"2-digit",day:"2-digit",hourCycle:"h23",hour:"2-digit",minute:"2-digit"});
  function require(ok,code="unavailable") {if(!ok)throw new Error(code);}
  function canonical(text) {
    require(typeof text==="string" && text.length<=32 && /^[\x20-\x7e]+$/.test(text),"invalid");
    const token=text.trim().toUpperCase();
    const bcs=/^(?:BCS[- ]?)?([0-9]{6,8})$/.exec(token);
    if(bcs&&Number(bcs[1]))return "BCS-"+bcs[1].padStart(8,"0");
    if(/^[0-9]{12}$/.test(token)&&Number(token))return token;
    if(/^[0-9]{2}-[0-9]{5,10}$/.test(token)&&Number(token.slice(3)))return token;
    throw new Error("invalid");
  }
  function wall(ms) {
    const f=Object.fromEntries(dateFmt.formatToParts(ms).map(o=>[o.type,o.value]));
    return f.year+"-"+f.month+"-"+f.day+"T"+f.hour+":"+f.minute;
  }
  function instant(value) {
    require(typeof value==="string" && value.length<=40 &&
      /^\d{4}-\d\d-\d\dT(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d{1,9})?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)$/.test(value));
    const ms=Date.parse(value);
    const atMidnight=Date.parse(value.slice(0,10)+"T00:00:00Z");
    require(Number.isFinite(ms)&&Number.isFinite(atMidnight)&&
      new Date(atMidnight).toISOString().slice(0,10)===value.slice(0,10));
    return ms;
  }
  function manualTime(value,now) {
    require(typeof value==="string" && /^\d{4}-\d\d-\d\dT\d\d:\d\d$/.test(value),"date");
    const utc=Date.parse(value+":00Z");
    require(Number.isFinite(utc),"date");
    const choices=[utc+4*3600000,utc+5*3600000].filter(ms=>wall(ms)===value);
    require(choices.length===1&&choices[0]<=now,"date");
    return choices[0];
  }
  function flags(record,key,defaultValue=null) {
    if(!Object.hasOwn(record,key))return defaultValue;
    const v=record[key];
    if([false,0,"false","False","0"].includes(v))return false;
    if([true,1,"true","True","1"].includes(v))return true;
    throw new Error("unavailable");
  }
  function filtered(value) {
    if(typeof value!=="string"||!value.trim())return [];
    const rule=(key,flags="iu")=>new RegExp(patterns[key],flags);
    let text=value.slice(0,1800).normalize("NFKC");
    text=text.split(rule("STOP"),1)[0].split(rule("ADMIN"),1)[0];
    if(rule("HINT").test(text))return [];
    text=text.replace(rule("STREET","giu"),s=>" "+s.toLowerCase().split(/\s+/).filter(t=>config.works.includes(t)).join(" ")+" ");
    for(const name of ["EMAIL","IDENT","PRIVATE","NUMBER","MEDIA_WORDS"])text=text.replace(rule(name,"giu")," ");
    const terms=[];
    let size=0;
    for(const term of (text.toLowerCase().match(/\p{L}+(?:'\p{L}+)?/gu)||[]).slice(0,230)){
      if(!glossary.has(term))continue;
      size+=term.length+(terms.length?1:0);
      if(size>1500)break;
      terms.push(glossary.get(term));
    }
    return terms;
  }
  function make(service,opened,now,status,mayUseText,value) {
    const elapsed=now-opened;
    const age=elapsed>259200000?Math.max(259201,Math.floor(elapsed/1000)):Math.floor(elapsed/1000);
    const date=wall(opened).slice(0,10);
    require(date>="2011-01-01" && opened<=now,"date");
    require(date<"2026-11-23"||date>"2026-12-22","restricted");
    const index=services.indexOf(service);
    const answer={service:index<0?null:service,opened,checked:now,status,age};
    if(status!=="open")return {...answer,reason:status};
    if(!config.v2&&age<300)return {...answer,reason:"first"};
    if(elapsed>2592000000||date<"2026-12-23")return {...answer,reason:"old"};
    if(index<0)return {...answer,reason:"unsupported"};
    const consent=mayUseText===true&&(!!config.v2||age<3600);
    const terms=consent?filtered(value):[];
    // The reference, notes, media and unconstrained strings cannot enter this array.
    return {...answer,reason:"eligible",features:[config.version,index,Math.floor(opened/300000),age,consent,terms]};
  }
  function parseRecord(raw) {
    require(typeof raw==="string"&&raw.length>0&&raw.length<=maxBytes);
    let members=0;
    const data=JSON.parse(raw,(_k,v)=>{
      if(v&&typeof v==="object"&&!Array.isArray(v))members+=Object.keys(v).length;
      return v;
    });
    // Count lexical member names independently of JSON.parse's last-value rule.
    const keys=raw.match(/"(?:[^"\\]|\\.)*"\s*:/g);
    require(keys&&keys.length===members&&members<=4096);
    if(Array.isArray(data)){require(data.length===1);return data[0];}
    return data;
  }
  function project(raw,expected,now,mayUseText) {
    const item=parseRecord(raw);
    require(item && typeof item==="object" && !Array.isArray(item));
    require(typeof item.service_request_id==="string"&&item.service_request_id===expected);
    const opened=instant(item.requested_datetime);
    const date=wall(opened).slice(0,10);
    require(date<"2026-11-23"||date>"2026-12-22","restricted");
    require(opened<=now);
    const extra=item.extended_attributes??{};
    require(typeof extra==="object"&&!Array.isArray(extra));
    let transferred=false,reopened=false;
    for(const row of [item,extra]){
      for(const key of ["private","is_private","hidden","is_hidden","sensitive","blocked","internal","confidential","redacted","deleted"])
        require(!flags(row,key,false));
      for(const key of ["public","is_public","is_shared","shared"])require(flags(row,key,true));
      const count=row.times_reopened;
      if(count!==undefined)require((typeof count==="string"||Number.isInteger(count))&&/^\d{1,6}$/.test(String(count)));
      transferred=transferred||flags(row,"transferred",false)||!!row.transferred_at;
      reopened=reopened||flags(row,"reopened",false)||!!row.reopened_at||Number(count)>0;
    }
    if(item.updated_datetime!=null){
      const changed=instant(item.updated_datetime);
      require(changed>=opened&&changed<=now);
    }
    const rawStatus=typeof item.status==="string"?item.status.trim().toLowerCase():"";
    transferred=transferred||rawStatus==="transferred";
    reopened=reopened||rawStatus==="reopened";
    let status="unknown";
    if(["open","in progress","in_progress"].includes(rawStatus))status="open";
    if(rawStatus==="closed")status="closed";
    if(transferred&&reopened)status="unknown";
    else if(transferred)status="transferred";
    else if(reopened&&status!=="closed")status="reopened";
    return make(item.service_name,opened,now,status,mayUseText,
      mayUseText===true&&status==="open"&&(config.v2||now-opened<3600000)?item.description:null);
  }
  function displayMillis(info,now){
    // A slow model response may cross an eligibility or display-cap boundary.
    // Preserve the original observation. Never reinterpret it at the next age.
    if(!Number.isFinite(now)||!Number.isFinite(info.checked)||
       now<info.checked||now<(info.received??info.checked))return 0;
    const observationEnd=info.checked+90000;
    if(!info.features)return Math.max(0,observationEnd-now);
    if(!Number.isFinite(info.opened)||info.opened>info.checked)return 0;
    const elapsed=info.checked-info.opened;
    // Day three and day thirty include their exact final millisecond.
    const end=elapsed<3600000?3600000:elapsed<86400000?86400000:
      elapsed<=259200000?259200001:2592000001;
    return Math.max(0,Math.min(observationEnd,info.opened+end)-now);
  }
  function options(info,area=0) {
    require(Number.isInteger(area)&&area>=0);
    if(!config.v2||info.reason!=="eligible"){
      require(area===0);
      return info;
    }
    const f=info.features;
    require(Array.isArray(f)&&f.length===6&&f[0]===config.version&&f[3]===info.age);
    require(area<=config.v2.areas.length&&Number.isInteger(config.v2.version));
    require(!area||(info.age<3600&&config.v2.services.includes(f[1])));
    // The index comes only from the visible selection, never a City address or location.
    return {...info,features:[config.v2.version,...f.slice(1),area]};
  }
  function verified(item,info){
    require(info.reason==="eligible"&&item&&typeof item==="object"&&!Array.isArray(item));
    if(item.state==="limited"&&Object.keys(item).length===1)return {...info,reason:"limited"};
    const f=info.features;
    const method=f[3]>=3600?(f[5].length?"remaining-language":"remaining"):!f[4]?"structured":f[5].length?"language":"missing";
    const max=f[3]<86400?9:f[3]<=259200?6:3;
    require(item.method===method && item.state==="ready"&&Number.isInteger(item.tenth)&&item.tenth>=1&&item.tenth<=max);
    if(f.length===7){
      require(config.v2&&f[0]===config.v2.version&&f[3]>=0&&f[3]<=2592000);
      if(f[3]>=3600)require(item.days===7&&f[6]===0);
      require(Object.keys(item).sort().join(",")==="area,days,method,state,tenth");
      require([1,7].includes(item.days)&&typeof item.area==="boolean"&&(!item.area||f[6]>0));
      if(item.days===1)require((!f[6]||item.area)&&(!f[4]||f[5].length>0));
      return {...info,reason:"ready",tenth:item.tenth,method,days:item.days,area:item.area};
    }
    require(f.length===6&&f[0]===config.version&&Object.keys(item).sort().join(",")==="method,state,tenth");
    return {...info,reason:"ready",tenth:item.tenth,method};
  }
  function manual(service,when,now,description){
    require(services.includes(service),"unsupported");
    return make(service,manualTime(when,now),now,"open",!!description.trim(),description);
  }
  // Each open example uses the same feature projection as a confirmed report.
  // Deliberately use the current clock, with no reference or Boston lookup.
  const samples=Object.freeze({
    road:["Pothole","Pothole",1800,"Deep hole in the road along a crossing."],
    street:["Street Light Outage","Streetlight out",43200,"A single street lamp went dark by a crosswalk."],
    park:["Park Groundskeeping","Park upkeep",1800,"Broken glass by the benches at the park."],
    tree:["Fallen Tree or Branches","Fallen branch",14400,"A fallen branch is blocking a sidewalk."],
    sidewalk:["Sidewalk Repair","Broken sidewalk",1800,"Cracked concrete and an uneven curb."],
    rubbish:["Litter & Debris","Litter",14400,"Litter and broken glass on a sidewalk."],
    prune:["Pruning Request","Tree pruning",86400,"Branches hang low over the sidewalk."],
    overflow:["Overflowing Trash","Overflowing bin",14400,"Waste is spilling from a full barrel."],
    debris:["Construction Debris","Construction debris",1800,"Broken boards left on a sidewalk."],
    bin:["Missed Waste Pick-up","Missed trash pickup",14400,"A trash bin was missed during the pickup."]
  });
  function sampleInfo(key){
    require(Object.hasOwn(samples,key));
    const [service,name,seconds,description]=samples[key];
    require(services.includes(service));
    // The new model can illustrate a freshly confirmed report. Leave older tabs unchanged.
    return {service,name,seconds:config.v2&&key==="bin"?120:seconds,description};
  }
  const waits=Object.freeze([...(config.v2?[120]:[]),1800,14400,43200,86400,172800,604800]);
  function sampleRequest(key,seconds,now,include){
    const {service,description}=sampleInfo(key);
    require(waits.includes(seconds)&&Number.isSafeInteger(now));
    require(typeof include==="boolean"&&(!include||config.v2||seconds<3600));
    const record=make(service,now-seconds*1000,now,"open",include,description);
    require(record.reason==="eligible"&&(!include||record.features[5].length>0));
    return record;
  }
  function sampleWaits(key,now){
    // An invented age must correspond to a permitted filing instant today.
    // Reuse the same checks as submission, without making any requests.
    return waits.filter(seconds=>{
      try{return sampleRequest(key,seconds,now,false).reason==="eligible";}
      catch{return false;}
    });
  }
  async function limitedText(response,max,signal) {
    require(response.status===200&&!response.redirected&&
      (response.headers.get("content-type")||"").split(";")[0].trim().toLowerCase()==="application/json");
    const length=response.headers.get("content-length");
    require(length===null||(/^\d+$/.test(length)&&Number(length)<=max));
    const reader=response.body.getReader(),decoder=new TextDecoder("utf-8",{fatal:true});
    let text="",size=0;
    try{
      while(true){
        const {done,value}=await reader.read();
        require(!signal.aborted);
        if(done)break;
        size+=value.length;
        require(size<=max);
        text+=decoder.decode(value,{stream:true});
      }
      return text+decoder.decode();
    }catch(e){await reader.cancel().catch(()=>{});throw e;}
  }
  function makeReader(fetcher,clock,monotonic) {
    let next=0,stopped=false,attempts=[],last=-1;
    function pause(header,now){
      let interval=900000;
      if(typeof header==="string"&&header){
        if(/^\d{1,8}$/.test(header))interval=Number(header)*1000;
        else if(Number.isFinite(Date.parse(header)))interval=Date.parse(header)-now;
        else stopped=true;
      }
      next=Math.max(next,monotonic()+Math.max(interval,60000));
    }
    return async function lookup(number,mayUseText,signal){
      const key=canonical(number),start=monotonic(),wallStart=clock();
      attempts=attempts.filter(t=>start-t<3600000);
      require(!stopped&&start>=next&&last<=start&&attempts.length<20&&attempts.filter(t=>start-t<60000).length<4,"cooldown");
      last=start;next=start+3000;attempts.push(start);
      const url=city+key+".json";
      const response=await fetcher(url,{method:"GET",mode:"cors",redirect:"error",cache:"no-store",credentials:"omit",
          referrerPolicy:"no-referrer",headers:{"Accept":"application/json"},signal});
      if([401,403,451].includes(response.status))stopped=true;
      const retry=response.headers.get("retry-after");
      if(response.status===429||retry!==null){pause(retry,clock());throw new Error("cooldown");}
      require(!signal.aborted&&response.url===url);
      const raw=await limitedText(response,maxBytes,signal);
      const elapsed=monotonic()-start;
      const now=clock();
      require(elapsed>=0&&elapsed<12000&&Math.abs(now-wallStart-elapsed)<=3000&&!signal.aborted);
      // Cross-origin Date/Age aren't always exposed. Record the verified retrieval
      // time, never claim that Boston itself updated the case at that moment.
      const date=response.headers.get("date"),age=response.headers.get("age");
      if(date!==null)require(Number.isFinite(Date.parse(date))&&Date.parse(date)<=now+5000&&now-Date.parse(date)<=90000);
      if(age!==null)require(/^\d{1,6}$/.test(age)&&Number(age)<=90);
      const observed=Math.min(now,date===null?now:Date.parse(date),now-Number(age||0)*1000);
      try{return {...project(raw,key,observed,mayUseText),received:now};}
      catch(e){throw new Error(e.message==="restricted"?"restricted":"unavailable");}
    };
  }
  return Object.freeze({canonical,project,manual,filtered,options,verified,displayMillis,makeReader,wall,limitedText,
    sampleKeys:Object.freeze(Object.keys(samples)),sampleInfo,sampleRequest,sampleWaits});
}
if(typeof module==="object"&&module.exports)module.exports=residentPolicy;
