/* The two primary modes share one location, illustration and source of filing decisions. */
"use strict";
(()=>{
  const $=id=>document.getElementById(id);
  const cfg=residentConfig,policy=residentPolicy(cfg);
  const checkCity=policy.makeReader(fetch.bind(window),Date.now,performance.now.bind(performance));
  const clock=ms=>new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",month:"short",day:"numeric",
    year:"numeric",hour:"numeric",minute:"2-digit",timeZoneName:"short"}).format(ms);
  const form=$("lookup"),manual=$("manual"),ref=$("reference"),words=$("words");
  const examples=cfg.examples;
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
    limited:["Open","No reliable estimate","There isn’t enough support for a number in this situation. Check for an update before filing again."],
    high:["Open","No reliable estimate","We can’t show this estimate reliably. Check for an update before filing again."],
    match:["Open","Is this your report?","Check the filing date and service before estimating."],
    busy:["Open","The estimate is unavailable","You can still review the latest activity in the City tracker. Try again later."]
  };
  const errors={
    invalid:"Enter just the report number from your Boston 311 confirmation.",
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
    for(const timer of [slow,deadline,stamp])window.clearTimeout(timer);
    $("notice").hidden=$("result").hidden=$("progress").hidden=$("confirm").hidden=true;
    words.checked=false;
    $("word-option").hidden=$("word-note").hidden=true;
    $("explanation").open=false;
    for(const key of ["result-service","state","checked","headline","summary","caveat","method","dates","announce","notice"])
      $(key).replaceChildren();
  }
  function empty(){
    form.reset();manual.reset();ref.value=$("details").value="";
    $("manual-words").checked=words.checked=false;
    $("word-option").hidden=$("word-note").hidden=$("erase-ref").hidden=$("manual-early").hidden=true;
    $("manual-writing").hidden=true;
  }
  function panels(visible){
    $("lookup-area").hidden=!(visible&&route==="lookup");
    $("manual-area").hidden=!(visible&&route==="manual");
    $("example-area").hidden=route!=="example";
    $("sample-intro").hidden=!visible;
  }
  function exampleView(){
    const entry=examples[sample];
    $("icon").replaceWith(Object.assign(symbol(entry.icon),{id:"icon"}));
    $("issue").textContent=entry.name;
    $("sample-time").textContent=entry.state;
    $("sample-description").textContent=entry.description;
    scene(sample);
  }
  function chooseRoute(next,focus=true){
    clear();empty();
    route=next;
    panels(true);
    if(!planning.hidden){issueScene($("answer-subject")?.textContent);return;}
    $("page-question").textContent=next==="example"?"Try an example":"What happens next?";
    $("intro-text").textContent=next==="example"?"Explore ten invented reports using the same model and its safeguards.":
      next==="manual"?"Estimate the wait without a report number. This won’t contact the City.":
      "Check your Boston 311 report and see how much longer it might stay open.";
    if(next==="example")exampleView();
    else scene("skyline");
    if(focus)$(next==="manual"?"manual-title":next==="example"?"choose":"reference").focus({preventScroll:true});
  }
  function issueError(key){
    clear();panels(true);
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
    $("result-service").textContent=example?"Invented example":manualReport?"Your details · "+info.service:
      info.service||"Boston 311 report";
    $("checked").textContent=(example?"Example · ":manualReport?"Entered · ":"Retrieved · ")+clock(info.received||at);
    let status,heading,summary,caution="",method;
    if(numerical){
      const hours=Math.floor(info.age/3600);
      status=hours<1?"Open for "+Math.floor(info.age/60)+" min":hours<48?
        "Open for "+hours+(hours===1?" hour":" hours"):"Open for "+Math.floor(hours/24)+" days";
      heading="About "+info.tenth+" in 10";
      summary=early?"similar reports still open at five minutes may be marked closed within a week of filing.":
        "similar reports still open this long may be marked closed in the week after this check.";
      caution=early?"This is the first week after filing. Closing a case doesn’t guarantee a repair.":
        "A closed report can still need work.";
      method=({remaining:"This comparison uses earlier reports of the same type still open after a similar wait. It accounts for the filing weekday and other ways a case can leave the queue.",
        structured:"This estimate uses the type of issue, filing time and historical workload. No description was used.",
        language:"A language model combined filtered words with the issue type, filing time and historical workload.",
        missing:"No usable words remained. The model used its missing-description estimate with issue and timing information."})[info.method];
      method+=" The history is fixed. We can’t see today’s work queue. This isn’t a City deadline.";
    }else{
      [status,heading,summary]=messages[info.reason]||messages.unknown;
      method="The guide skips a number when the timeline, history or support is uncertain.";
      if(info.reason==="match"){
        heading=info.service;
        summary="Filed "+clock(info.opened)+" in Boston.";
        caution="Is this your report, still open without a transfer or reopening?";
        method="Choosing Yes sends the issue type and timing to our model. Wording is optional for a recent request. Check with Boston if your report may have changed hands.";
      }
      if(manualReport&&info.reason==="closed")heading="You marked the report closed";
    }
    if(example)method="Fictional report. "+examples[sample].description+" "+method;
    if(manualReport)method="Based on the details you entered. No status was retrieved from Boston. "+method;
    $("state").textContent=status;
    $("state").classList.toggle("held",!numerical);
    $("headline").textContent=heading;
    $("headline").classList.toggle("primary",numerical);
    $("summary").textContent=summary;
    $("caveat").hidden=!caution;
    $("caveat").textContent=caution;
    $("method").textContent=method;
    $("explain-title").textContent=numerical?"How to read this estimate":"About this result";
    $("dates").replaceChildren();
    detail("Filed",clock(info.opened));
    detail(example?"Example checked":manualReport?"Calculated":"Status as of",clock(at));
    if(numerical){
      detail("Comparison ends",clock((early?info.opened:at)+604800000));
      detail("Historical records through","Nov 22, 2026");
    }
    $("another").hidden=example;
    $("another").textContent=manualReport?"Start again":info.reason==="match"?"Wrong report? Try again":"Check another report";
    $("confirm").hidden=info.reason!=="match";
    if(info.reason==="match"){
      $("result-service").textContent="Boston 311 report";
      $("word-option").hidden=!(info.age<3600&&info.features[4]&&info.features[5].length>0);
    }
    $("result").hidden=false;
    $("progress").hidden=true;
    if(!example)issueScene(info.service);
    const text=[$("result-service").textContent,status,$("checked").textContent,heading,summary,caution].filter(Boolean).join(" ");
    $("announce").textContent=text;
    if(!$("selector").open&&[document.body,$("check"),$("confirm"),$("cancel"),$("try-example"),$("choose")].includes(document.activeElement)){
      $("announce").textContent="";
      $("result").focus({preventScroll:true});
    }
  }
  function show(info){
    const example=route==="example";
    const elapsed=Date.now()-info.checked;
    if(!example&&(elapsed<0||elapsed>=90000)){issueError("expired");return;}
    const ticket=generation;
    describe(info);
    if(!example)stamp=window.setTimeout(()=>{
      if(ticket===generation){chooseRoute("lookup",false);issueError("expired");}
    },90000-elapsed);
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
    if(currentTime-info.checked>=75000||currentTime<info.checked||
        (info.age<3600&&currentTime-info.opened>=3600000)||
        currentTime-info.opened>2592000000){issueError("expired");return;}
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
      if(current(id))show({...info,reason:"busy"});
    }finally{
      if(current(id)){window.clearTimeout(slow);window.clearTimeout(deadline);active=null;}
    }
  }
  function updateOptions(){
    $("erase-ref").hidden=!ref.value;
    $("word-note").hidden=!words.checked;
  }
  words.addEventListener("change",updateOptions);
  ref.addEventListener("input",()=>{clear();updateOptions();});
  $("erase-ref").addEventListener("click",()=>chooseRoute("lookup"));
  form.addEventListener("submit",async event=>{
    event.preventDefault();
    if(active||document.hidden||!planning.hidden)return;
    let key;
    try{key=policy.canonical(ref.value);}catch{issueError("invalid");return;}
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
    if(!words.checked||$("word-option").hidden){data.features[4]=false;data.features[5]=[];}
    clear();panels(false);compute(data,true);
  });
  for(const name of cfg.services)$("service").append(new Option(name,name));
  function manualUpdate(event){
    if([$("service"),$("opened"),$("status")].includes(event.target)){
      $("details").value="";
      $("manual-words").checked=false;
    }
    let recent=false;
    try{
      const info=policy.manual($("service").value,$("opened").value,Date.now(),"");
      recent=info.age>=300&&info.age<3600&&info.reason==="eligible"&&$("status").value==="open";
    }catch{}
    $("manual-early").hidden=!recent;
    if(!recent)$("manual-words").checked=false;
    $("manual-writing").hidden=!recent||!$("manual-words").checked;
    if($("manual-writing").hidden)$("details").value="";
    issueScene($("service").value);
  }
  manual.addEventListener("input",manualUpdate);
  manual.addEventListener("submit",event=>{
    event.preventDefault();
    if(active||document.hidden||!planning.hidden)return;
    let data;
    try{
      if(!["open","unknown","reopened","transferred","closed"].includes($("status").value))throw new Error();
      data=policy.manual($("service").value,$("opened").value,Date.now(),
        $("manual-writing").hidden||!$("manual-words").checked?"":$("details").value);
      if($("status").value!=="open")data.reason=$("status").value;
    }catch(err){issueError(err.message==="unsupported"?"unsupported":"date");return;}
    clear();empty();panels(false);
    compute(data,true);
  });
  const selector=$("selector");
  $("choose").addEventListener("click",()=>{
    $("options").replaceChildren();
    for(const [key,item] of Object.entries(examples)){
      const b=node("button","","sample");b.type="button";
      b.setAttribute("aria-pressed",String(key===sample));
      const name=node("span",item.name);name.append(node("small",item.state));
      b.append(symbol(item.icon),name);
      b.addEventListener("click",()=>{
        selector.close();sample=key;
        chooseRoute("example",false);
        $("try-example").focus({preventScroll:true});
      });
      $("options").append(b);
    }
    selector.showModal();
    $("options").querySelector('[aria-pressed="true"]').focus();
  });
  $("close").addEventListener("click",()=>selector.close());
  $("try-example").addEventListener("click",async()=>{
    if(active||route!=="example"||document.hidden)return;
    clear();panels(false);
    const id=generation,controller=new AbortController();
    active=controller;
    loading("Running the example…");
    slow=window.setTimeout(()=>{if(current(id))loading("Starting the model. This can take about 15 seconds…");},2800);
    deadline=window.setTimeout(()=>controller.abort(),51000);
    try{
      const data=await post("/v1/example",{example:sample},controller.signal);
      if(!current(id))return;
      if(controller.signal.aborted||data.source!=="example"||
         ![...Object.keys(messages),"ready"].includes(data.reason))throw new Error();
      const method=data.moment==="remaining"?"remaining":"language";
      show({service:null,opened:Date.parse(data.opened),checked:Date.parse(data.checked),
        age:Math.floor((Date.parse(data.checked)-Date.parse(data.opened))/1000),reason:data.reason,tenth:data.tenth,method});
    }catch{if(current(id))issueError("example");}
    finally{if(current(id)){window.clearTimeout(slow);window.clearTimeout(deadline);active=null;}}
  });
  $("manual-choice").addEventListener("click",()=>{chooseRoute("manual");$("opened").max=policy.wall(Date.now());});
  $("example-choice").addEventListener("click",()=>chooseRoute("example"));
  for(const x of ["back-example","back-manual","another"])$(x).addEventListener("click",()=>chooseRoute("lookup"));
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
