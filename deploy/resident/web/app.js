/* The two primary modes share one location, illustration and source of filing decisions. */
"use strict";
(()=>{
  const $=id=>document.getElementById(id);
  const cfg=residentConfig,policy=residentPolicy(cfg);
  const checkCity=policy.makeReader(fetch.bind(window),Date.now,performance.now.bind(performance));
  const clock=ms=>new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",month:"short",day:"numeric",
    year:"numeric",hour:"numeric",minute:"2-digit",timeZoneName:"short"}).format(ms);
  const districts=cfg.v2?.areas||[];
  const offersDistrict=name=>districts.length>0&&cfg.v2.services.includes(cfg.services.indexOf(name));
  function districtPanel(section,enabled,reset=false){
    if(!districts.length)return;
    const select=$(section+"-district");
    $(section+"-district-wrap").hidden=!enabled;
    select.disabled=!enabled;
    if(!enabled||reset)select.value="0";
  }
  function requestOptions(info,section){
    const field=districts.length?$(section+"-district"):null;
    const code=field&&!field.disabled&&info.age<3600?Number(field.value):0;
    return policy.options(info,code);
  }
  if(cfg.v2){
    $("guide-deadline").textContent="During the first hour, the estimate covers one day or one week from filing. After that, it covers the week after you check. We compare reports that have already waited as long as yours.";
    if(districts.length){
      $("area-privacy").hidden=false;
      for(const section of ["lookup","manual","sample"]){
        const field=$(section+"-district");
        field.append(new Option("Skip this","0"));
        districts.forEach((name,i)=>field.append(new Option(name,String(i+1))));
        districtPanel(section,false);
      }
    }
  }
  const form=$("lookup"),manual=$("manual"),ref=$("reference"),words=$("words");
  // The status walkthroughs stay on the separately verified example route.
  const casesWithoutNumbers=cfg.v2?["park","tree","sidewalk","sign","prune"]:
    ["park","tree","sidewalk","sign","overflow","prune","bin"];
  const ageNames={120:"2 minutes",1800:"30 minutes",14400:"4 hours",43200:"12 hours",86400:"1 day",172800:"2 days",604800:"1 week"};
  const intakeHelp=cfg.v2?"Choose an open report and its filing time first.":"Available for open reports filed 5–59 minutes ago.";
  const laterHelp="After the first hour, the estimate uses how long similar reports stayed open.";
  let exampleType="open",sampleAge=1800,manualTimer=0,entered=false;
  let route="lookup",sample="road",generation=0,active=null,waiting=null,stamp=0,deadline=0,slow=0,art="skyline";
  function node(tag,text="",cls=""){
    const element=document.createElement(tag);
    element.textContent=text;
    element.className=cls;
    return element;
  }
  function symbol(path){
    const mark=node("span","","symbol"),ns="http://www.w3.org/2000/svg";
    const svg=document.createElementNS(ns,"svg"),line=document.createElementNS(ns,"path");
    for(const [k,v] of Object.entries({viewBox:"0 0 24 24",fill:"none",stroke:"currentColor",
      "stroke-linecap":"round","stroke-linejoin":"round","stroke-width":"1.8","aria-hidden":"true"}))svg.setAttribute(k,v);
    line.setAttribute("d",path);
    svg.append(line);
    mark.append(svg);
    return mark;
  }
  function scene(key){
    art=key||"skyline";
    if(!window.residentScenes)return;
    const raw=window.residentScenes[art]||window.residentScenes.skyline;
    const image=new Image();
    image.alt="";image.width=384;image.height=240;
    image.src="data:image/png;base64,"+raw;
    $("picture").replaceChildren(image);
  }
  window.addEventListener("scenes-ready",()=>scene(art));
  const issueScene=name=>scene(cfg.artwork[name]?.[0]);
  const planning=$("planning");
  function addIcons(){
    for(const li of $("service-list").children){
      if(li.querySelector(".symbol"))continue;
      const name=li.firstChild?.nodeValue;
      if(name&&cfg.artwork[name])li.prepend(symbol(cfg.artwork[name][1]));
    }
  }
  new MutationObserver(addIcons).observe($("service-list"),{childList:true});
  new MutationObserver(()=>{
    if(!planning.hidden)issueScene($("answer-subject")?.textContent);
  }).observe($("planning-result"),{childList:true});
  for(const button of $("common-list").querySelectorAll("button")){
    const title=button.lastElementChild.textContent;
    if(cfg.artwork[title])button.firstElementChild.replaceWith(symbol(cfg.artwork[title][1]));
  }

  const messages={
    closed:["Closed","Boston marked it closed","Check the closing note in the City tracker. If the issue remains, contact 311 before filing again."],
    transferred:["Transferred","The request changed hands","The original timeline no longer applies. Ask 311 which team is handling the request."],
    reopened:["Reopened","The report was reopened","A previous estimate no longer applies. Ask when the new review began."],
    unknown:["Unconfirmed","The status is unclear","Check the original report before relying on a wait estimate."],
    first:["Just filed","It’s too early to estimate","Give Boston a few minutes to process the report. Keep your confirmation number."],
    old:["Open","Ask for a progress update","This guide covers the first 30 days. Check the latest activity in Boston’s tracker."],
    age:["Open over 30 days","Ask for a progress update","This wait is outside the guide’s 30-day range. Contact 311 for an update."],
    unsupported:["Open","No estimate for this issue","We haven’t verified a reliable estimate for this type of report. Check for updates with 311."],
    limited:["Open","No reliable estimate","There may be too few similar reports still open, or the estimate may be outside the range we can show reliably. Check Boston’s tracker for an update."],
    high:["Open","A number could be misleading","Rounding this estimate would make closure sound certain. Check the report again later."],
    match:["Open","Is this the right report?","Check the filing date and service before estimating."],
    busy:["Open","The estimate is unavailable","You can still review the latest activity in the City tracker. Try again later."]
  };
  const errors={
    invalid:"Enter just the Boston 311 report number.",
    cooldown:"Please wait before checking again. You can use Boston’s tracker in the meantime.",
    date:"Check the Boston filing date and time. Choose a past time that occurs only once.",
    unavailable:"We couldn’t verify this report. Check the number or try Boston’s tracker. New reports can take time to appear.",
    example:"That example is unavailable. Try again in a moment.",
    expired:"The result has expired. Check again for a current answer.",
    unsupported:"Please choose a supported issue.",
    manual:"We couldn’t verify an estimate with these details. Check the date and try again."
  };
  function clear(){
    generation++;
    if(active)active.abort();
    active=null;waiting=null;
    for(const section of ["lookup","manual","sample"])districtPanel(section,false);
    for(const timer of [slow,deadline,stamp,manualTimer])window.clearTimeout(timer);
    $("notice").hidden=$("result").hidden=$("progress").hidden=$("confirm").hidden=true;
    words.checked=false;words.disabled=true;
    $("word-option").hidden=$("basis").hidden=true;
    $("explanation").open=false;
    for(const key of ["result-service","state","checked","headline","summary","caveat","method","dates","announce","notice","basis","word-note"])
      $(key).replaceChildren();
  }
  function empty(){
    form.reset();manual.reset();ref.value=$("details").value="";
    entered=false;
    $("lookup-words").checked=$("manual-words").checked=$("sample-words").checked=words.checked=false;
    $("manual-words").disabled=true;
    $("manual-help").textContent=intakeHelp;
    $("word-option").hidden=$("erase-ref").hidden=true;
    $("manual-writing").hidden=true;
  }
  function panels(visible){
    $("lookup-area").hidden=!(visible&&route==="lookup");
    $("manual-area").hidden=!(visible&&route==="manual");
    $("example-area").hidden=route!=="example";
    $("sample-intro").hidden=!visible;
  }
  function exampleEntry(key,type){
    if(type==="guide"){
      const entry=cfg.examples[key];
      return key==="bin"?{...entry,state:"Rounding would mislead"}:entry;
    }
    const info=policy.sampleInfo(key);
    return {...info,icon:cfg.artwork[info.service][1],state:"Open for "+ageNames[info.seconds]};
  }
  function refreshWaits(){
    if(route!=="example"||exampleType!=="open"||$("sample-intro").hidden)return;
    const choices=policy.sampleWaits(sample,Date.now());
    const select=$("sample-age");
    const current=Array.from(select.children,item=>Number(item.value));
    if(choices.join()!==current.join()){
      select.replaceChildren(...choices.map(seconds=>{
        const item=node("option",ageNames[seconds]);
        item.value=String(seconds);
        return item;
      }));
    }
    select.value=String(sampleAge);
  }
  function sampleOptions(){
    const enabled=exampleType==="open"&&sampleAge<3600;
    $("sample-words").checked=false;
    const mayDescribe=enabled||(!!cfg.v2&&exampleType==="open");
    $("sample-words").disabled=!mayDescribe;
    districtPanel("sample",enabled&&offersDistrict(policy.sampleInfo(sample).service),true);
    $("sample-help").textContent=mayDescribe?"Try it with or without selected words. Rounding can give the same answer.":laterHelp;
  }
  function exampleView(){
    const entry=exampleEntry(sample,exampleType),open=exampleType==="open";
    const icon=symbol(entry.icon);icon.id="icon";
    $("icon").replaceWith(icon);
    $("issue").textContent=entry.name;
    $("example-kind").textContent=open?"Invented open report":"Example without an estimate";
    $("sample-time").textContent=entry.state;
    $("sample-time").hidden=open;
    $("sample-description").textContent=entry.description;
    $("example-controls").hidden=!open;
    refreshWaits();
    $("try-example").firstChild.nodeValue=open?"Run this example ":"See why ";
    sampleOptions();
    scene(sample);
  }
  function chooseRoute(next,focus=true){
    clear();empty();
    route=next;
    panels(true);
    if(!planning.hidden){issueScene($("answer-subject")?.textContent);return;}
    $("page-question").textContent=next==="example"?"Try an example":"What happens next?";
    $("intro-text").textContent=next==="example"?(exampleType==="open"?
      "Choose an issue and change the wait to see what the model predicts.":
      "See why a status update can be more useful than a number."):
      next==="manual"?"Estimate the wait without a report number. This won’t contact the City.":
      "Check a public Boston 311 report and see how long it might stay open.";
    if(next==="example")exampleView();
    else scene("skyline");
    if(focus)$(next==="manual"?"manual-title":next==="example"?"choose":"reference").focus({preventScroll:true});
  }
  function issueError(key){
    clear();panels(true);
    if(route==="example")sampleOptions();
    if(route==="manual")manualUpdate();
    $("notice").textContent=errors[key]||errors.unavailable;
    $("notice").hidden=false;
    if(route==="lookup")ref.focus({preventScroll:true});
  }
  function detail(name,value){
    const pair=node("div");
    pair.append(node("dt",name),node("dd",value));$("dates").append(pair);
  }
  function describe(info){
    const manualReport=route==="manual",example=route==="example";
    const numerical=info.reason==="ready",early=info.age<3600;
    const at=info.checked;
    $("result-service").textContent=example?"Invented example · "+exampleEntry(sample,exampleType).name:manualReport?"Your details · "+info.service:
      info.service||"Boston 311 report";
    $("result-service").classList.toggle("sr-only",example);
    $("checked").hidden=example;
    $("checked").textContent=example?"":(manualReport?"Entered · ":"Retrieved · ")+clock(info.received||at);
    let status,heading,summary,caution="",method;
    if(numerical){
      const hours=Math.floor(info.age/3600);
      status=info.age<60?"Just filed":hours<1?"Open for "+Math.floor(info.age/60)+" min":hours<48?
        "Open for "+hours+(hours===1?" hour":" hours"):"Open for "+Math.floor(hours/24)+" days";
      heading="About "+info.tenth+" in 10";
      const short=early&&info.days===1;
      summary=early&&cfg.v2?
        "similar reports may be marked closed within "+(short?"24 hours":"a week")+" of filing.":
        early?"similar reports still open at five minutes may be marked closed within a week of filing.":
        "similar reports still open this long may be marked closed in the week after this check.";
      caution="A closed report can still need work.";
      method=({remaining:"This comparison uses earlier reports of the same type still open after a similar wait. It accounts for the filing weekday and other ways a case can leave the queue.",
        "remaining-language":"The model used selected words, the issue type and how long the report has been open. It compares reports still open after a similar wait.",
        structured:"This estimate uses the type of issue, filing time and historical workload. No description was used.",
        language:"A language model combined filtered words with the issue type, filing time and historical workload.",
        missing:"No usable words remained after filtering. The model used its estimate for a missing description."})[info.method];
      if(short)method+=" A week was too broad for this comparison, so we show the first day.";
      if(info.area)method+=" The model also used the neighborhood you selected.";
      else if(info.features?.[6]>0)method+=" The neighborhood didn’t contribute to this estimate.";
      method+=" The history is fixed. We can’t see today’s work queue. This isn’t a City deadline.";
    }else{
      [status,heading,summary]=messages[info.reason]||messages.unknown;
      method="The guide skips a number when the timeline, history or support is uncertain.";
      if(info.reason==="match"){
        heading=info.service;
        summary="Filed "+clock(info.opened)+" in Boston.";
        caution="Is this the right report, still open without a transfer or reopening?";
        method="Confirming sends the issue type, timing and any optional details you selected. Check the City tracker if the report changed hands.";
      }
      if(manualReport&&info.reason==="closed")heading="You marked the report closed";
    }
    if(example)method="Fictional report. "+exampleEntry(sample,exampleType).description+" "+method;
    if(manualReport)method="Based on the details you entered. No status was retrieved from Boston. "+method;
    $("state").textContent=status;
    $("state").classList.toggle("held",!numerical);
    $("headline").textContent=heading;
    $("headline").classList.toggle("primary",numerical);
    $("summary").textContent=summary;
    $("caveat").hidden=!caution;
    $("caveat").textContent=caution;
    $("method").textContent=method;
    $("basis").hidden=!numerical;
    $("basis").textContent=numerical?({language:"Included selected description words",structured:"Used issue type and timing",
      remaining:"Used issue type and time already open","remaining-language":"Used selected words and time already open",
      missing:"No usable words remained after filtering"})[info.method]:"";
    if(numerical&&info.area)$("basis").textContent=info.method==="language"?
      "Used selected words and neighborhood":"Used issue type, timing and neighborhood";
    $("explain-title").textContent=numerical?"How to read this estimate":"About this result";
    $("dates").replaceChildren();
    detail("Filed",clock(info.opened));
    detail(example?"Example checked":manualReport?"Calculated":"Retrieved",clock(info.received??at));
    if(numerical){
      detail("Comparison ends",clock((early?info.opened:at)+(info.days||7)*86400000));
      detail("Historical records through","Nov 22, 2026");
    }
    $("another").hidden=false;
    $("another").textContent=example?(exampleType==="open"?"Adjust this example":"Try an open report"):
      manualReport?"Start again":info.reason==="match"?"Wrong report? Try again":"Check another report";
    $("confirm").hidden=info.reason!=="match";
    if(info.reason==="match"){
      $("result-service").textContent="Boston 311 report";
      const possible=info.features[4]&&info.features[5].length>0;
      districtPanel("lookup",info.age<3600&&offersDistrict(info.service),true);
      $("word-option").hidden=false;
      words.disabled=!possible;
      words.checked=possible&&info.preferWords===true;
      $("word-note").textContent=possible?"Your browser filters the description. No photos, address or City notes are sent.":
        !cfg.v2&&info.age>=3600?laterHelp:"There are no usable description words for this report. We’ll use the issue type and timing.";
    }
    $("result").hidden=false;
    $("progress").hidden=true;
    if(!example)issueScene(info.service);
    const text=[$("result-service").textContent,status,$("checked").textContent,heading,summary,caution,$("basis").textContent].filter(Boolean).join(" ");
    $("announce").textContent=text;
    if(!$("selector").open&&[document.body,$("check"),$("confirm"),$("cancel"),$("try-example"),$("choose")].includes(document.activeElement)){
      $("announce").textContent="";
      $("result").focus({preventScroll:true});
    }
  }
  function show(info){
    const example=route==="example";
    const available=example?0:policy.displayMillis(info,Date.now());
    if(!example&&available<=0){issueError("expired");return;}
    const ticket=generation;
    describe(info);
    if(!example)stamp=window.setTimeout(()=>{
      if(ticket===generation){chooseRoute("lookup",false);issueError("expired");}
    },available);
  }
  function current(id){
    return id===generation&&!document.hidden&&planning.hidden;
  }
  function loading(text){
    $("announce").textContent=$("progress-message").textContent=text;
    $("progress").hidden=false;
  }
  async function post(path,body,signal){
    const response=await fetch(path,{method:"POST",mode:"same-origin",cache:"no-store",credentials:"omit",
      redirect:"error",referrerPolicy:"strict-origin",headers:{"Content-Type":"application/json"},signal,
      body:JSON.stringify(body)});
    return JSON.parse(await policy.limitedText(response,2048,signal));
  }
  async function compute(info,confirmed){
    const id=generation;
    if(info.reason!=="eligible"){show(info);return;}
    if(!confirmed){
      waiting=info;
      show({...info,reason:"match"});
      return;
    }
    const currentTime=Date.now();
    if(currentTime-info.checked>=75000||policy.displayMillis(info,currentTime)<=0){
      issueError("expired");return;
    }
    const controller=new AbortController();
    active=controller;
    loading("Calculating your estimate…");
    slow=window.setTimeout(()=>{if(current(id))loading("Starting the model. This can take about 15 seconds…");},2800);
    deadline=window.setTimeout(()=>controller.abort(),51000);
    try{
      const reply=await post("/v1/forecast",info.features,controller.signal);
      if(!current(id))return;
      if(controller.signal.aborted)throw new Error();
      show(policy.verified(reply,info));
    }catch{
      if(current(id)){
        if(route==="example")issueError("example");
        else show({...info,reason:"busy"});
      }
    }finally{
      if(current(id)){window.clearTimeout(slow);window.clearTimeout(deadline);active=null;}
    }
  }
  ref.addEventListener("input",()=>{
    clear();
    if(entered||!ref.value)$("lookup-words").checked=false;
    try{policy.canonical(ref.value);entered=true;}catch{entered=false;}
    $("erase-ref").hidden=!ref.value;
  });
  $("erase-ref").addEventListener("click",()=>chooseRoute("lookup"));
  form.addEventListener("submit",async event=>{
    event.preventDefault();
    if(active||document.hidden||!planning.hidden)return;
    let key;
    try{key=policy.canonical(ref.value);}catch{issueError("invalid");return;}
    const preferWords=$("lookup-words").checked;
    clear();empty();panels(false);
    const id=generation,controller=new AbortController();
    active=controller;
    loading("Checking with Boston 311…");
    deadline=window.setTimeout(()=>controller.abort(),12000);
    let data;
    try{
      // The selected words remain in the browser until explicit consent.
      data=await checkCity(key,true,controller.signal);
      if(!current(id))return;
      if(controller.signal.aborted)throw new Error();
      data.preferWords=preferWords;
    }catch(err){
      if(current(id))issueError(err.message==="cooldown"?"cooldown":"unavailable");
      return;
    }finally{
      key="";
      if(current(id)){window.clearTimeout(deadline);active=null;}
    }
    await compute(data,false);
  });
  $("confirm").addEventListener("click",()=>{
    if(!waiting||active||document.hidden)return;
    const data=waiting;
    if(!words.checked||words.disabled||$("word-option").hidden){data.features[4]=false;data.features[5]=[];}
    let selected;
    try{selected=requestOptions(data,"lookup");}
    catch{issueError("unavailable");return;}
    clear();panels(false);compute(selected,true);
  });
  for(const name of cfg.services)$("service").append(new Option(name,name));
  function manualUpdate(event){
    window.clearTimeout(manualTimer);
    if(route!=="manual"||$("manual-area").hidden)return;
    const now=Date.now();
    $("opened").max=policy.wall(now);
    if(event&&[$("service"),$("opened"),$("status")].includes(event.target)){
      $("details").value="";
      $("manual-words").checked=false;
    }
    let recent=false,open=false,help=intakeHelp;
    try{
      const info=policy.manual($("service").value,$("opened").value,now,"");
      if($("status").value==="open"){
        open=info.reason==="eligible";
        recent=open&&info.age<3600;
        if(recent||(cfg.v2&&open))help="Only selected words go to the model. Leave out personal details.";
        else if(info.age>=3600)help=laterHelp;
        else if(info.age<300)help="Wording becomes available five minutes after filing.";
        const change=info.opened+(info.age<300?300000:3600000);
        if(change>now)manualTimer=window.setTimeout(()=>manualUpdate(),change-now+1);
      }
    }catch{}
    districtPanel("manual",recent&&offersDistrict($("service").value),!!event&&[$("service"),$("opened"),$("status")].includes(event.target));
    $("manual-help").textContent=help;
    const mayDescribe=recent||(!!cfg.v2&&open);
    $("manual-words").disabled=!mayDescribe;
    if(!mayDescribe)$("manual-words").checked=false;
    $("manual-writing").hidden=!mayDescribe||!$("manual-words").checked;
    if($("manual-writing").hidden)$("details").value="";
    if(event?.target===$("service"))issueScene($("service").value);
  }
  manual.addEventListener("input",manualUpdate);
  window.addEventListener("focus",()=>{manualUpdate();refreshWaits();});
  $("sample-age").addEventListener("focus",refreshWaits);
  $("opened").addEventListener("focus",()=>manualUpdate());
  manual.addEventListener("submit",event=>{
    event.preventDefault();
    if(active||document.hidden||!planning.hidden)return;
    let data;
    try{
      if(!["open","unknown","reopened","transferred","closed"].includes($("status").value))throw new Error();
      manualUpdate();
      data=policy.manual($("service").value,$("opened").value,Date.now(),
        $("manual-writing").hidden||$("manual-words").disabled||!$("manual-words").checked?"":$("details").value);
      if($("status").value!=="open")data.reason=$("status").value;
      else data=requestOptions(data,"manual");
    }catch(err){issueError(err.message==="unsupported"?"unsupported":"date");return;}
    clear();empty();panels(false);
    compute(data,true);
  });
  const selector=$("selector");
  function displayOptions(type){
    const open=type==="open";
    $("offer-open").setAttribute("aria-pressed",String(open));
    $("offer-guide").setAttribute("aria-pressed",String(!open));
    $("options-note").textContent=open?"Pick an invented report. You can adjust the wait.":"These examples explain why the guide skips a number.";
    $("options").replaceChildren();
    for(const key of open?policy.sampleKeys:casesWithoutNumbers){
      const item=exampleEntry(key,type);
      const b=node("button","","sample");b.type="button";
      b.setAttribute("aria-pressed",String(type===exampleType&&key===sample));
      const name=node("span",item.name);name.append(node("small",item.state));
      b.append(symbol(item.icon),name);
      b.addEventListener("click",()=>{
        selector.close();sample=key;exampleType=type;sampleAge=item.seconds??1800;
        chooseRoute("example",false);
        $(open?"sample-age":"try-example").focus({preventScroll:true});
      });
      $("options").append(b);
    }
  }
  $("offer-open").addEventListener("click",()=>displayOptions("open"));
  $("offer-guide").addEventListener("click",()=>displayOptions("guide"));
  $("choose").addEventListener("click",()=>{
    displayOptions(exampleType);
    selector.showModal();
    $("options").querySelector('[aria-pressed="true"]')?.focus();
  });
  $("sample-age").addEventListener("change",()=>{
    if(route!=="example"||exampleType!=="open"||active)return;
    sampleAge=Number($("sample-age").value);
    sampleOptions();
  });
  $("close").addEventListener("click",()=>selector.close());
  $("try-example").addEventListener("click",async()=>{
    if(active||route!=="example"||document.hidden)return;
    if(exampleType==="open"){
      let data;
      try{
        const use=$("sample-words").checked&&!$("sample-words").disabled;
        data=requestOptions(policy.sampleRequest(sample,sampleAge,Date.now(),use),"sample");
      }catch{issueError("example");return;}
      clear();panels(false);
      await compute(data,true);
      return;
    }
    clear();panels(false);
    const id=generation,controller=new AbortController();
    active=controller;
    loading("Running the example…");
    slow=window.setTimeout(()=>{if(current(id))loading("Starting the model. This can take about 15 seconds…");},2800);
    deadline=window.setTimeout(()=>controller.abort(),51000);
    try{
      const data=await post("/v1/example",{example:sample},controller.signal);
      if(!current(id))return;
      if(controller.signal.aborted||data.source!=="example"||!casesWithoutNumbers.includes(sample)||
         !["closed","transferred","reopened","unknown","first","age","high"].includes(data.reason))throw new Error();
      show({service:null,opened:Date.parse(data.opened),checked:Date.parse(data.checked),
        age:Math.floor((Date.parse(data.checked)-Date.parse(data.opened))/1000),reason:data.reason});
    }catch{if(current(id))issueError("example");}
    finally{if(current(id)){window.clearTimeout(slow);window.clearTimeout(deadline);active=null;}}
  });
  $("manual-choice").addEventListener("click",()=>{chooseRoute("manual");manualUpdate();});
  function startExamples(){
    sample="road";sampleAge=1800;exampleType="open";
    chooseRoute("example");
  }
  $("example-choice").addEventListener("click",startExamples);
  for(const x of ["back-example","back-manual"])$(x).addEventListener("click",()=>chooseRoute("lookup"));
  $("another").addEventListener("click",()=>{
    if(route!=="example"){chooseRoute("lookup");return;}
    if(exampleType==="guide"){startExamples();return;}
    chooseRoute("example",false);
    $("sample-age").focus();
  });
  $("cancel").addEventListener("click",()=>chooseRoute(route));
  function reset(){
    if(selector.open)selector.close();
    chooseRoute("lookup",false);
  }
  window.addEventListener("hashchange",reset);
  window.addEventListener("pagehide",reset);
  window.addEventListener("pageshow",event=>{if(event.persisted)reset();});
  document.addEventListener("visibilitychange",()=>{if(document.hidden)reset();});
  reset();
})();
