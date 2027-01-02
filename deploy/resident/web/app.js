/* The two primary modes share one location, illustration and source of filing decisions. */
"use strict";
(()=>{
  const $=id=>document.getElementById(id);
  const cfg=residentConfig,policy=residentPolicy(cfg);
  const checkCity=policy.makeReader(fetch.bind(window),Date.now,performance.now.bind(performance));
  const clock=ms=>new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",month:"short",day:"numeric",
    year:"numeric",hour:"numeric",minute:"2-digit",timeZoneName:"short"}).format(ms);
  const briefTime=new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",month:"short",day:"numeric",
    hour:"numeric",minute:"2-digit",timeZoneName:"short"});
  const endDate=new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",weekday:"long",month:"short",day:"numeric"});
  const endTime=new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",hour:"numeric",minute:"2-digit",timeZoneName:"short"});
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
    $("guide-deadline").textContent="In the first hour, the estimate covers the first day or week from filing. After an hour, we look ahead one week from your check, comparing reports that have already waited as long as yours. If we can’t give a forecast, we may show what happened to older reports of the same type. That comparison uses only the issue type and how long you’ve waited.";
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
  // Dated comparisons, by service and full days open from day 7 through 29.
  // A zero never authorizes the opposite claim. Neither flag is a forecast.
  const SAME_SERVICE=Object.freeze({
  "Abandoned Vehicles": "00000000000000000000000",
  "Broken Park Equipment": "11111111111111111111111",
  "Construction Debris": "00000000000000000000000",
  "Dead Animal General": "00000000000000000000000",
  "Domestic Animal Issue": "11111111111111111111111",
  "Fallen Tree or Branches": "00000000000000000000000",
  "Illegal Dumping or Disposal": "00000000000000000000000",
  "Illegal Parking": "00000000000000000000000",
  "Illegally Blocked Sidewalk": "00000000000000000000000",
  "Improper Trash Storage": "00000000000000000000000",
  "Install New Signal": "00000000000000000000000",
  "Litter & Debris": "11000000000000000000000",
  "Missed Waste Pick-up": "00000000000000000000000",
  "Missing / Knocked Down Sign": "11111111111111000000000",
  "New / Modified Sign Request": "10000000000000000000000",
  "Overflowing Trash": "00000000000000000000000",
  "Overgrown Weeds": "00000000000000000000000",
  "Park Groundskeeping": "11111111111111111111111",
  "Pothole": "11111111111111100000000",
  "Pruning Request": "11111111111111111111111",
  "Sidewalk Repair": "11111111111000000000000",
  "Sticker Request": "00000000000000000000000",
  "Street Light Other": "11111111111111111111111",
  "Street Light Outage": "11111111111111111111111",
  "Traffic Signal Request": "00000000000000000000000",
  "Trash Placed Out Early": "00000000000000000000000",
  "Tree or Stump Removal": "11111111111111111111111",
  "Unauthorized Signage": "00000000000000000000000",
  "Utility Contractor Complaints": "11111111111100000000000",
  "Wild Animal Issue": "00000000000000000000000"
});
  const LONGER_WAIT=Object.freeze({
  "Abandoned Vehicles": "00000000000000000000000",
  "Broken Park Equipment": "00000000000000000000000",
  "Construction Debris": "11111111111111111111111",
  "Dead Animal General": "11111111111111111111111",
  "Domestic Animal Issue": "11111111111111111111111",
  "Fallen Tree or Branches": "11111111111111111111111",
  "Illegal Dumping or Disposal": "11111111111111111111111",
  "Illegal Parking": "00000000000000000000000",
  "Illegally Blocked Sidewalk": "11111111111111111111111",
  "Improper Trash Storage": "11111111111111111111111",
  "Install New Signal": "00000000000000000000000",
  "Litter & Debris": "11111111111111111111111",
  "Missed Waste Pick-up": "11111111111111111111111",
  "Missing / Knocked Down Sign": "00000000000000000000000",
  "New / Modified Sign Request": "00000000000000000000000",
  "Overflowing Trash": "11111111111111111111111",
  "Overgrown Weeds": "11111111111111111111111",
  "Park Groundskeeping": "00000011111111111111111",
  "Pothole": "00000000000000000000000",
  "Pruning Request": "00000000000000000000000",
  "Sidewalk Repair": "00000000000000000000000",
  "Sticker Request": "11111111111111111111111",
  "Street Light Other": "00000000000000000000000",
  "Street Light Outage": "00000000000000000000000",
  "Traffic Signal Request": "00000000000000000000000",
  "Trash Placed Out Early": "11111111111111111111111",
  "Tree or Stump Removal": "00000000000000000000000",
  "Unauthorized Signage": "11111111111111111111111",
  "Utility Contractor Complaints": "00000000000000000000000",
  "Wild Animal Issue": "11111111111111111111111"
});
  const validTables=cfg.services.length===30&&[SAME_SERVICE,LONGER_WAIT].every(table=>
    Object.keys(table).length===30&&cfg.services.every(name=>
      Object.hasOwn(table,name)&&typeof table[name]==="string"&&/^[01]{23}$/.test(table[name])));
  const DAY=86400000;
  function comparison(info){
    // Called only on the response returned by policy.verified. The old client,
    // the example carousel and unavailable or ambiguous records get no match.
    if(!validTables||!cfg.v2||!["lookup","manual"].includes(route)||info.reason!=="limited"||info.status!=="open")return null;
    if(document.hidden||!planning.hidden||$("reported").hidden)return null;
    const f=info.features;
    if(!Array.isArray(f)||f.length!==7||f[0]!==cfg.v2.version||f[6]!==0||
       !Number.isInteger(f[1])||cfg.services[f[1]]!==info.service||!Object.hasOwn(SAME_SERVICE,info.service))return null;
    if(!Number.isSafeInteger(info.opened)||!Number.isSafeInteger(info.checked)||
       f[2]!==Math.floor(info.opened/300000)||f[3]!==info.age||info.age!==Math.floor((info.checked-info.opened)/1000))return null;
    const days=Math.floor(info.age/86400);
    if(days<7||days>=30)return null;
    const kind=SAME_SERVICE[info.service][days-7]==="1"?"remaining":
      LONGER_WAIT[info.service][days-7]==="1"?"longer":null;
    // Use the exact filing instant. The five-minute request slot can differ.
    return kind?{kind,end:info.opened+(days+1)*DAY}:null;
  }
  // The status walkthroughs stay on the separately verified example route.
  const casesWithoutNumbers=cfg.v2?["park","tree","sidewalk","sign","prune"]:
    ["park","tree","sidewalk","sign","overflow","prune","bin"];
  const ageNames={120:"2 minutes",1800:"30 minutes",14400:"4 hours",43200:"12 hours",86400:"1 day",172800:"2 days",604800:"1 week"};
  const intakeHelp=cfg.v2?"Choose an open report and its filing time first.":"Available for open reports filed 5–59 minutes ago.";
  const laterHelp="After the first hour, the estimate uses how long similar reports stayed open.";
  let chosenWait=0;
  let exampleType="open",sampleAge=1800,manualTimer=0,entered=false;
  const SERVICE_TIMEOUT=51000,CONFIRM_TIMEOUT=75000;
  let displayWindow=null;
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
    old:["Open","Ask for a progress update","This filing date falls outside the guide’s estimate window."],
    age:["Open over 30 days","Ask for a progress update","This wait falls outside the guide’s 30-day range."],
    unsupported:["Open","No estimate for this issue","We haven’t verified a reliable estimate for this type of report."],
    limited:["Open","We can’t estimate this wait","There may be too few similar reports, or the estimate may be too uncertain to show."],
    high:["Open","A number could be misleading","Rounding this estimate would make closure sound certain. Check the report again later."],
    match:["Open","Is this the right report?","Check the filing date and service before estimating."],
    busy:["Open","The estimate is unavailable","You can still review the latest activity in the City tracker. Try again later."]
  };
  function waitLabel(age){
    const hours=Math.floor(age/3600);
    if(age<60)return "Just filed";
    if(!hours)return "Open for "+Math.floor(age/60)+" min";
    if(hours<48)return "Open for "+hours+(hours===1?" hour":" hours");
    if(age>30*86400)return "Open over 30 days";
    return "Open for "+Math.floor(hours/24)+" days";
  }
  // Questions to ask, never an assertion that a crew was sent.
  const followUpQuestions=Object.freeze({
    "Abandoned Vehicles":"whether the vehicle has been checked",
    "Broken Park Equipment":"whether the equipment has been inspected",
    "Construction Debris":"whether the debris has been inspected",
    "Dead Animal General":"whether a pickup is planned",
    "Domestic Animal Issue":"which team is following up on the animal report",
    "Fallen Tree or Branches":"whether a crew has checked the fallen branches",
    "Illegal Dumping or Disposal":"whether a cleanup is planned",
    "Illegal Parking":"whether anyone was able to check the location",
    "Illegally Blocked Sidewalk":"whether the obstruction has been checked",
    "Improper Trash Storage":"whether the trash storage issue has been checked",
    "Install New Signal":"whether the signal request is under review",
    "Litter & Debris":"whether a cleanup is scheduled",
    "Missed Waste Pick-up":"whether a return pickup is planned",
    "Missing / Knocked Down Sign":"whether a replacement sign is planned",
    "New / Modified Sign Request":"whether the sign request has been reviewed",
    "Overflowing Trash":"whether a pickup has been scheduled",
    "Overgrown Weeds":"whether a site visit is planned",
    "Park Groundskeeping":"whether the park needs a site visit",
    "Pothole":"whether a repair has been scheduled",
    "Pruning Request":"whether the tree has been inspected and pruning is planned",
    "Sidewalk Repair":"whether the sidewalk has been inspected",
    "Sticker Request":"whether the sticker request needs more information",
    "Street Light Other":"whether the light has been inspected",
    "Street Light Outage":"whether the light has been inspected",
    "Traffic Signal Request":"whether the signal has been checked",
    "Trash Placed Out Early":"whether anyone was able to check the location",
    "Tree or Stump Removal":"whether the tree or stump has been inspected",
    "Unauthorized Signage":"whether the sign has been inspected",
    "Utility Contractor Complaints":"who is following up with the contractor",
    "Wild Animal Issue":"which team is following up on the wildlife report"
  });
  function followUp(info,example){
    // A week is a cue to offer help. It changes no eligibility or forecast.
    if(info.age<7*86400||!["ready","limited","old","age","unsupported","busy"].includes(info.reason))return "";
    const question=followUpQuestions[info.service]||"which team has your report and what happens next";
    return (example?"For a real report, you could ask 311 ":"If there’s no update, ask 311 ")+question+".";
  }
  const errors={
    invalid:"Enter just the Boston 311 report number.",
    cooldown:"Please wait before checking again. You can use Boston’s tracker in the meantime.",
    date:"Check the Boston filing date and time. Choose a past time that occurs only once.",
    restricted:"We can’t estimate a wait for that filing date. Check the report with Boston 311.",
    unavailable:"We couldn’t verify this report. Check the number or try Boston’s tracker. New reports can take time to appear.",
    example:"That example is unavailable. Try again in a moment.",
    expired:"The result has expired. Check again for a current answer.",
    unsupported:"Please choose a supported issue.",
    manual:"We couldn’t verify an estimate with these details. Check the date and try again."
  };
  function clear(){
    generation++;
    displayWindow=null;
    if(active)active.abort();
    active=null;waiting=null;
    for(const section of ["lookup","manual","sample"])districtPanel(section,false);
    for(const timer of [slow,deadline,stamp,manualTimer])window.clearTimeout(timer);
    $("notice").hidden=$("result").hidden=$("progress").hidden=$("confirm").hidden=true;
    words.checked=false;words.disabled=true;
    $("word-option").hidden=$("basis").hidden=$("frequency").hidden=true;
    $("follow-up").hidden=$("follow-note").hidden=true;
    if($("tracker").parentElement!==$("tracker-home"))$("tracker-home").append($("tracker"));
    $("explanation").open=false;
    for(const key of ["result-service","state","checked","headline","summary","caveat","method","dates","announce","notice","basis","word-note","frequency","follow-note"])
      $(key).replaceChildren();
  }
  function filterWarning(visible){
    $("manual-filter").hidden=!visible;
    $("manual-submit").hidden=visible;
    if(visible)$("without-words").focus();
  }
  function empty(){
    form.reset();manual.reset();ref.value=$("details").value="";
    $("service-note").textContent="";$("service-note").hidden=true;
    entered=false;
    $("lookup-words").checked=$("manual-words").checked=$("sample-words").checked=words.checked=false;
    $("manual-words").disabled=true;
    $("manual-help").textContent=intakeHelp;
    $("word-option").hidden=$("erase-ref").hidden=true;
    $("manual-writing").hidden=true;
    filterWarning(false);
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
    if(!chosenWait&&choices.includes(604800)){
      $("intro-text").textContent="Choose an issue. For a longer wait, select 1 week.";
    }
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
    $(route==="manual"&&key==="expired"?"manual-expiry":"notice-home").append($("notice"));
    $("notice").textContent=errors[key]||errors.unavailable;
    $("notice").hidden=false;
    if(route==="lookup")ref.focus({preventScroll:true});
    if(route==="manual"&&key==="expired")$("manual-title").focus();
  }
  function detail(name,value){
    const pair=node("div");
    pair.append(node("dt",name),node("dd",value));$("dates").append(pair);
  }
  function describe(info,historical){
    const manualReport=route==="manual",example=route==="example";
    const numerical=info.reason==="ready",early=info.age<3600;
    const at=info.checked;
    const until=(early?info.opened:at)+(info.days||7)*86400000;
    $("result-service").textContent=example?"Invented example · "+exampleEntry(sample,exampleType).name:manualReport?"Your details · "+info.service:
      info.service||"Boston 311 report";
    $("result-service").classList.toggle("sr-only",example);
    $("checked").hidden=example;
    $("checked").textContent=example?"":(manualReport?"As of ":"Retrieved ")+briefTime.format(info.received||at);
    let status,heading,summary,caution="",method;
    if(numerical){
      status=waitLabel(info.age);
      const short=early&&info.days===1;
      // Five tenths can represent either side of half. Never infer a direction
      // from the unrounded value or recast a transfer as continued waiting.
      const chance=info.tenth===5?"About an even chance of closure":info.tenth>5?"Likely to close":"Unlikely to close";
      const windowText=early?(short?"within 24 hours of filing":"within a week of filing"):"in the next week";
      heading=chance+" "+windowText;
      summary="This estimate runs through "+endDate.format(until)+" at "+endTime.format(until)+".";
      const comparison=early?(cfg.v2?"similar reports":"similar reports still open at five minutes"):"similar reports still open this long";
      $("frequency").textContent="About "+info.tenth+" in 10 "+comparison+" may be marked closed "+
        (early?windowText:"in the week after this check")+".";
      $("frequency").hidden=false;
      caution="Boston can mark a report closed before the work is done.";
      method=({remaining:"This comparison uses earlier reports of the same type still open after a similar wait. It accounts for the filing weekday and other ways a case can leave the queue.",
        "remaining-language":"The model used selected words, the issue type and how long the report has been open. It compares reports still open after a similar wait.",
        structured:"This estimate uses the type of issue, filing time and historical workload. No description was used.",
        language:"A language model combined filtered words with the issue type, filing time and historical workload.",
        missing:"No usable words remained after filtering. The model used its estimate for a missing description."})[info.method];
      if(short)method+=" Rounding the weekly estimate would make closure sound certain. We can give a more useful estimate for the first day.";
      if(info.area)method+=" The model also used the neighborhood you selected.";
      else if(info.features?.[6]>0)method+=" The neighborhood didn’t contribute to this estimate.";
      method+=" The history is fixed. We can’t see today’s work queue. This isn’t a City deadline.";
    }else{
      [status,heading,summary]=messages[info.reason]||messages.unknown;
      if(["limited","old","unsupported","busy"].includes(info.reason))status=waitLabel(info.age);
      method="The guide skips a number when the timeline, history or support is uncertain.";
      if(info.reason==="match"){
        heading=info.service;
        summary="Filed "+clock(info.opened)+" in Boston.";
        caution="Is this the right report, still open without a transfer or reopening?";
        method="Confirming sends the issue type, timing and any optional details you selected. Check the City tracker if the report changed hands.";
      }
      if(manualReport&&info.reason==="closed")heading="You marked the report closed";
      if(historical){
        const remaining=historical.kind==="remaining";
        heading=remaining?"How similar waits went":"This wait is longer than usual";
        summary=remaining?
          "In City records through Nov 22, 2026, most reports of this type open this long were still open a week later.":
          "In City records through Nov 22, 2026, most reports of this type had already been marked closed by this point. That can include transfers or duplicates.";
        caution="We can’t predict your wait. Boston can mark a report closed before the work is done.";
        method="This comparison uses only the issue type and full days already open. Description words and neighborhood don’t affect it. It can’t tell us when Boston will close your report.";
      }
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
    if(historical){
      $("basis").hidden=false;
      $("basis").textContent="Historical context only. No personal forecast is available.";
    }
    $("explain-title").textContent=numerical?"Estimate details":historical?"About this comparison":"About this result";
    $("dates").replaceChildren();
    detail("Filed",clock(info.opened));
    detail(example?"Example checked":manualReport?"Calculated":"Retrieved",clock(info.received??at));
    if(numerical){
      detail("Comparison ends",clock(until));
      detail("Historical records through","Nov 22, 2026");
    }
    $("another").hidden=false;
    $("another").textContent=example?(exampleType==="open"?"Adjust this example":"Try an open report"):
      manualReport?"Start again":info.reason==="match"?"Wrong report? Try again":"Check another report";
    $("confirm").hidden=info.reason!=="match";
    const prompt=followUp(info,example);
    $("follow-note").textContent=prompt;
    $("follow-note").hidden=!prompt;
    $("follow-up").hidden=example?!prompt:info.reason==="match";
    if(!example&&info.reason!=="match")$("follow-up").append($("tracker"));
    if(info.reason==="match"){
      $("result-service").textContent="Boston 311 report";
      const possible=info.features[4]&&info.features[5].length>0;
      districtPanel("lookup",info.age<3600&&offersDistrict(info.service),true);
      $("word-option").hidden=false;
      words.disabled=!possible;
      words.checked=possible&&info.preferWords===true;
      $("confirm").textContent=info.preferWords&&!possible?"Yes, estimate without the description":"Yes, estimate the wait";
      $("word-note").textContent=possible?"Your browser filters the description. No photos, address or City notes are sent.":
        !cfg.v2&&info.age>=3600?laterHelp:"There are no usable description words for this report. We’ll use the issue type and timing.";
    }
    if(expireDisplay())return;
    $("result").hidden=false;
    $("progress").hidden=true;
    if(!example)issueScene(info.service);
    const text=[$("result-service").textContent,status,$("checked").textContent,heading,summary,caution,$("basis").textContent,prompt].filter(Boolean).join(" ");
    $("announce").textContent=text;
    if(!$("selector").open&&[document.body,$("check"),$("confirm"),$("cancel"),$("try-example"),$("choose"),$("manual-submit"),$("without-words")].includes(document.activeElement)){
      $("announce").textContent="";
      $("result").focus();
    }
  }
  function expireResult(){
    chooseRoute(route==="manual"?"manual":"lookup",false);
    issueError("expired");
  }
  // Suspended tabs and delayed timer queues can return after the deadline.
  // Neither a wall-clock jump nor a pending abort can extend a result.
  function timeLeft(mark){
    const wall=Date.now()-mark.start,elapsed=performance.now()-mark.tick;
    if(!(wall>=0&&elapsed>=0&&Math.abs(wall-elapsed)<=3000))return 0;
    return Math.max(0,mark.limit-Math.max(wall,elapsed));
  }
  function expireDisplay(){
    if(!displayWindow||timeLeft(displayWindow)>0)return false;
    expireResult();
    return true;
  }
  function show(info,historical=null){
    const example=route==="example";
    const now=Date.now();
    let available=example?0:policy.displayMillis(info,now);
    if(info.reason==="match")available=Math.min(available,info.checked+CONFIRM_TIMEOUT-now);
    if(historical)available=Math.min(available,historical.end-now);
    if(!example&&available<=0){issueError("expired");return;}
    const ticket=generation;
    if(!example)displayWindow={start:now,tick:performance.now(),limit:available};
    describe(info,historical);
    if(ticket!==generation||expireDisplay())return;
    if(displayWindow){
      available=timeLeft(displayWindow);
      if(available<=0){expireResult();return;}
    }
    if(!example)stamp=window.setTimeout(()=>{
      if(ticket===generation)expireResult();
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
    const flight={start:Date.now(),tick:performance.now(),limit:SERVICE_TIMEOUT};
    const response=await fetch(path,{method:"POST",mode:"same-origin",cache:"no-store",credentials:"omit",
      redirect:"error",referrerPolicy:"strict-origin",headers:{"Content-Type":"application/json"},signal,
      body:JSON.stringify(body)});
    const raw=await policy.limitedText(response,2048,signal);
    const result=JSON.parse(raw);
    // A forecast is a flat record. Reject duplicate members, including escaped names.
    if(path==="/v1/forecast"&&(raw.match(/"(?:[^"\\]|\\.)*"\s*:/g)||[]).length!==Object.keys(result).length)
      throw new Error("unavailable");
    if(signal.aborted||timeLeft(flight)<=0)throw new Error("unavailable");
    return result;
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
    if(currentTime-info.checked>=CONFIRM_TIMEOUT||policy.displayMillis(info,currentTime)<=0){
      issueError("expired");return;
    }
    const controller=new AbortController();
    active=controller;
    loading("Calculating your estimate…");
    slow=window.setTimeout(()=>{if(current(id))loading("Starting the model. This can take about 15 seconds…");},2800);
    deadline=window.setTimeout(()=>controller.abort(),SERVICE_TIMEOUT);
    try{
      const reply=await post("/v1/forecast",info.features,controller.signal);
      if(!current(id))return;
      if(controller.signal.aborted)throw new Error();
      const answer=policy.verified(reply,info);
      show(answer,comparison(answer));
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
    if(!waiting||active||document.hidden||expireDisplay())return;
    const data=waiting;
    if(!words.checked||words.disabled||$("word-option").hidden){data.features[4]=false;data.features[5]=[];}
    let selected;
    try{selected=requestOptions(data,"lookup");}
    catch{issueError("unavailable");return;}
    clear();panels(false);compute(selected,true);
  });
  // Keep the City's label as the value. A few long names clip inside a native
  // select on small phones, so show the full name below the selected option.
  const shortLabel=new Map([
    ["Illegal Dumping or Disposal","Illegal dumping"],
    ["Illegally Blocked Sidewalk","Blocked sidewalk"],
    ["Missing / Knocked Down Sign","Sign missing or down"],
    ["New / Modified Sign Request","New or changed sign"],
    ["Utility Contractor Complaints","Utility contractor"]
  ]);
  for(const name of cfg.services)$("service").append(new Option(shortLabel.get(name)||name,name));
  function manualUpdate(event){
    window.clearTimeout(manualTimer);
    if(route!=="manual"||$("manual-area").hidden)return;
    const now=Date.now();
    if(event){$("notice").hidden=true;$("notice").textContent="";}
    const service=$("service").value;
    $("service-note").textContent=shortLabel.has(service)?"City category · "+service:"";
    $("service-note").hidden=!shortLabel.has(service);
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
    if(event||$("manual-writing").hidden)filterWarning(false);
    if($("manual-writing").hidden)$("details").value="";
    if(event?.target===$("service"))issueScene($("service").value);
  }
  manual.addEventListener("input",manualUpdate);
  window.addEventListener("focus",()=>{if(!expireDisplay()){manualUpdate();refreshWaits();}});
  $("sample-age").addEventListener("focus",refreshWaits);
  $("opened").addEventListener("focus",()=>manualUpdate());
  function submitManual(skipWords){
    if(active||document.hidden||!planning.hidden||route!=="manual"||$("manual-area").hidden)return;
    if(skipWords&&$("manual-filter").hidden)return;
    let data;
    try{
      if(!["open","unknown","reopened","transferred","closed"].includes($("status").value))throw new Error();
      manualUpdate();
      const include=!skipWords&&!$("manual-writing").hidden&&!$("manual-words").disabled&&$("manual-words").checked;
      data=policy.manual($("service").value,$("opened").value,Date.now(),include?$("details").value:"");
      if($("status").value!=="open")data.reason=$("status").value;
      else{
        if(include&&data.reason==="eligible"&&!data.features[5].length){filterWarning(true);return;}
        data=requestOptions(data,"manual");
      }
    }catch(err){issueError(["unsupported","restricted"].includes(err.message)?err.message:"date");return;}
    clear();empty();panels(false);
    compute(data,true);
  }
  manual.addEventListener("submit",event=>{event.preventDefault();submitManual(false);});
  $("without-words").addEventListener("click",()=>submitManual(true));
  const selector=$("selector");
  function displayOptions(type){
    const open=type==="open";
    $("offer-open").setAttribute("aria-pressed",String(open));
    $("offer-guide").setAttribute("aria-pressed",String(!open));
    $("options-note").textContent=open?"Pick an invented report. You can adjust the wait.":"These examples explain why the guide skips a number.";
    $("options").replaceChildren();
    for(const key of open?policy.sampleKeys:casesWithoutNumbers){
      const item=exampleEntry(key,type);
      if(open&&chosenWait&&policy.sampleWaits(key,Date.now()).includes(chosenWait)){
        item.seconds=chosenWait;
        item.state="Open for "+ageNames[chosenWait];
      }
      const b=node("button","","sample");b.type="button";
      b.setAttribute("aria-pressed",String(type===exampleType&&key===sample));
      const name=node("span",item.name);name.append(node("small",item.state));
      b.append(symbol(item.icon),name);
      b.addEventListener("click",()=>{
        selector.close();sample=key;exampleType=type;sampleAge=item.seconds??1800;
        if(!open||sampleAge!==chosenWait)chosenWait=0;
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
    chosenWait=policy.sampleWaits(sample,Date.now()).includes(sampleAge)?sampleAge:0;
    if(chosenWait)$("intro-text").textContent="Change the issue to compare the same wait, or choose another wait.";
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
    deadline=window.setTimeout(()=>controller.abort(),SERVICE_TIMEOUT);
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
    chosenWait=0;sample="road";sampleAge=1800;exampleType="open";
    chooseRoute("example");
  }
  $("example-choice").addEventListener("click",startExamples);
  for(const x of ["back-example","back-manual"])$(x).addEventListener("click",()=>chooseRoute("lookup"));
  $("another").addEventListener("click",()=>{
    if(route!=="example"){chooseRoute(route);return;}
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
  $("lookup-loading").hidden=true;
})();
