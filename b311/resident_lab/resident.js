/* The only City lookup is an explicit submission. Nothing is persisted here. */
(() => {
  "use strict";
  const id = x => document.getElementById(x);
  const token = document.querySelector('meta[name="request-check"]').content;
  const direct = id("lookup-form"), manual = id("manual-form"), start = id("start-panel");
  const result = id("response"), warning = id("case-error"), busy = id("loading-case");
  const request = id("reference"), filed = id("reported-date"), text = id("short-text");
  const heading = id("reported-title"), examples = id("sample-list"), toggle = id("sample-toggle");
  const note = id("date-notice"), manualDate = id("manual-date"), tryExample = id("try-example");
  let exclusions = [], invented = false;
  let hasLookup = false, active = "lookup", expanded = false, revision = 0;
  let controller = null, expiry = 0, expiresAt = 0;
  const titles = {
    open: "Open", closed: "Closed", transferred: "Transferred", reopened: "Reopened", unknown: "Unconfirmed"
  };
  const descriptions = {
    first: ["Just filed", "The first five minutes can include upload and intake delays. It’s too soon for an estimate.",
      "Keep your confirmation. Check the tracker again after the report has had time to appear."],
    history: ["The request is open", "One status check can’t tell whether a report has been closed or transferred before.",
      "Review the history in the City tracker. If this is the original uninterrupted wait, you can check again with that confirmed."],
    support: ["No reliable comparison yet", "There aren’t enough comparable cases with verified follow-up for this estimate.",
      "Ask 311 which team owns the request and whether they need anything from you."],
    age: ["Check with the assigned team", "The research model only covers original waits through 30 days. It can’t safely forecast this case.",
      "Have your number ready and ask Boston 311 when the responsible department last reviewed your request."],
    long: ["A longer wait than usual", "Few past requests of this type stayed open this long. A weekly estimate would be unreliable.",
      "Ask the City whether this request is waiting on an inspection, a referral or more information."],
    closed: ["This case was marked closed", "Closure means the City ended this case. The physical issue may still need attention.",
      "Read the City’s closure note. If the issue is still there, contact 311 with your original number before filing again."],
    transferred: ["The request changed hands", "The original team’s timeline no longer describes the wait.",
      "Ask Boston 311 for the receiving team, the next step and any new reference number."],
    reopened: ["The case was reopened", "The original wait no longer gives a reliable starting point for this case.",
      "Check the most recent update and ask 311 when the new review began."],
    unknown: ["Check the official status", "We don’t have enough information about this case’s status to estimate a remaining wait.",
      "Use the City tracker or call Boston 311 and ask if the request is still open under the original number."],
    quality: ["No estimate for this request", "We couldn’t verify a reliable comparison for this situation.",
      "Check Boston’s tracker for the latest note. Contact 311 if you need help understanding it."],
    held: ["Status only for this issue", "This research tool doesn’t give estimates for this type of report.",
      "Contact Boston 311 for an update from the assigned team."],
    high: ["No reliable weekly estimate", "This estimate falls outside the range that held up in earlier checks.",
      "Look for a new status update on the City tracker. Ask 311 if a follow-up is needed."],
    stale: ["A fresh check is needed", "The last status information is too old for an estimate.",
      "Check once more with the City before relying on a remaining wait."]
  };
  const messages = {
    stale: "This check has expired. Confirm the current status again before using an estimate.",
    time: "Check the Boston filing date and time. Future, skipped and ambiguous clock times can’t be used.",
    invalid: "Check the number and date in your Boston 311 confirmation, or try entering the details instead.",
    restricted: "This filing date is set aside for independent evaluation. Use the City tracker to check this request.",
    consent: "Use the City tracker or the manual option to check this request.",
    unavailable: "We couldn’t verify a matching public report. Check the number and filing date or use the City tracker.",
    cooldown: "Please pause before checking again. You can still use the City tracker below.",
    offline: "The local tool didn’t respond. Check that it’s still running. Your entry was not saved."
  };
  const samples = [
    ["street", "Streetlight", "Open for 12 hours", "M5 22V6q0-4 4-4h6M11 7a4 4 0 0 1 8 0H11Zm1 3-1 3m4-3v4m3-4 1 3M2 22h6"],
    ["road", "Pothole", "Filed 30 min ago", "M2 10l3-4 8-2 6 2 3 5-4 4-7 2-7-2-2-5Zm4 1 5 2 6-2M3 20l4-2m10 0 4 2"],
    ["bin", "Missed pickup", "Just reported", "M4 7h16M9 7V4h6v3M6 7l1 14h10l1-14M10 11v6m4-6v6"],
    ["park", "Park upkeep", "Closed", "M2 18h20M5 18v4m14-4v4M4 14h16V8H4v6Zm3 0v4m10-4v4M8 5V2m8 3V2"],
    ["tree", "Fallen branch", "Transferred", "M4 21 18 3M9 15 6 9m6 2 6-1m-3-3V3m-5 16h11M18 16l3 3-3 3"],
    ["sidewalk", "Sidewalk", "Reopened", "M4 21 8 3h8l4 18H4ZM6 12h12M9 18l4-3-3-3 4-4-3-2"],
    ["rubbish", "Litter", "Open for hours", "m4 15 1-5 6 1 2 5-5 4-4-5Zm9-9 4-3 4 4-4 3-4-4ZM3 22h18m-5-7 3-2 2 3-3 3Z"],
    ["prune", "Tree pruning", "Over a month", "M12 2 6 10h3l-5 6h16l-5-6h3l-6-8Zm0 14v6M8 22h8"],
    ["sign", "Damaged light", "Unclear status", "M3 22h15M5 22l5-10-2-3 7-6h4m-5 4h6l-1-4M18 11v3m0 3v1"],
    ["overflow", "Overflowing bin", "First few minutes", "M4 10h16M6 10l1 11h10l1-11M7 7 5 4l3-2 3 4m2 0 3-4 3 2-2 3m-7 7v4m4-4v4"]
  ];
  function node(tag, value, cls) {
    const el = document.createElement(tag);
    if (value !== undefined) el.textContent = value;
    if (cls) el.className = cls;
    return el;
  }
  function icon(path) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const line = document.createElementNS(svg.namespaceURI, "path");
    for (const [key, value] of Object.entries({viewBox:"0 0 24 24", width:23, height:23, fill:"none",
      stroke:"currentColor", "stroke-linecap":"round", "stroke-linejoin":"round", "stroke-width":1.8, "aria-hidden":true})) {
      svg.setAttribute(key, value);
    }
    line.setAttribute("d", path);
    svg.append(line);
    return svg;
  }
  function drawExamples() {
    examples.replaceChildren();
    for (const [name, label, situation, path] of samples.slice(0, expanded ? samples.length : 4)) {
      const button = node("button"), symbol = node("span", undefined, "glyph");
      button.type = "button";
      symbol.append(icon(path));
      const option = node("span", label, "s-label");
      option.append(node("small", situation));
      button.append(symbol, option);
      button.addEventListener("click", () => submit("/example", {example:name}));
      examples.append(button);
    }
    toggle.textContent = expanded ? "Fewer examples" : "More examples";
    toggle.setAttribute("aria-expanded", String(expanded));
  }
  const format = new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",month:"short",day:"numeric",year:"numeric",hour:"numeric",minute:"2-digit",timeZoneName:"short"});
  const when = value => format.format(new Date(value));
  function day(offset) {
    const parts = Object.fromEntries(new Intl.DateTimeFormat("en-CA",{timeZone:"America/New_York",year:"numeric",month:"2-digit",day:"2-digit"}).formatToParts(new Date()).map(v=>[v.type,v.value]));
    return new Date(Date.UTC(+parts.year, +parts.month-1, +parts.day-offset)).toISOString().slice(0,10);
  }
  function elapsed(total) {
    const d = Math.floor(total/1440), h = Math.floor((total%1440)/60), m = total%60;
    const part = (n, u) => n+" "+u+(n===1 ? "" : "s");
    if (d) return part(d,"day")+(h ? ", "+part(h,"hour") : "");
    if (h) return part(h,"hour")+(m ? ", "+part(m,"minute") : "");
    return m ? part(m,"minute") : "less than a minute";
  }
  function setBusy(value) {
    busy.hidden = !value;
    start.setAttribute("aria-busy",String(value));
    for(const el of start.querySelectorAll("button[type=submit],#sample-list button")) el.disabled=value||el.hasAttribute("data-held");
  }
  function cancel() {
    revision++;
    controller?.abort();
    controller=null;
    window.clearTimeout(expiry);
    expiresAt=0;
    setBusy(false);
    warning.textContent="";
    warning.hidden=true;
  }
  function wipe() {
    manual.reset();
    direct.reset();
    text.value="";
    request.value="";
    id("description-details").open=false;
    id("use-text-label").hidden=true;
  }
  function removeAnswer() {
    for (const target of ["case-source","case-state","outcome","case-type","answer-value","answer-detail","case-guidance","case-timeline","result-explainer"]) id(target).replaceChildren();
    id("how-result").open=false;
    result.hidden=true;
    start.hidden=false;
    heading.hidden=false;
  }
  function restart(focus=false) {
    cancel();
    wipe();
    removeAnswer();
    dateAvailability();
    if (focus) (invented ? examples.querySelector("button") : active==="lookup" ? request : id("manual-issue")).focus();
  }
  function mode(next, focus=false) {
    restart();
    active = hasLookup && next==="lookup" ? "lookup" : "manual";
    direct.hidden=active!=="lookup";
    manual.hidden=active!=="manual";
    id("ref-choice").setAttribute("aria-pressed",String(!direct.hidden));
    id("self-choice").setAttribute("aria-pressed",String(!manual.hidden));
    heading.textContent = direct.hidden ? "Use your report details" : "Check my request";
    id("source-line").textContent=direct.hidden ? "Enter what you know. Use the City tracker if the status is unclear." : "Find your number in the confirmation from Boston 311.";
    if(invented) {
      heading.textContent="See how an answer works";
      id("source-line").textContent="This offline preview uses made-up reports and illustrative numbers. No live lookup is available.";
      manual.hidden=true;
    }
    dateAvailability();
    if(focus) (direct.hidden ? id("manual-issue") : request).focus();
  }
  function alertUser(kind) {
    warning.textContent=messages[kind] || messages.unavailable;
    warning.hidden=false;
    warning.focus();
  }
  function show(data) {
    const city=data.source==="city", mock=data.source==="example";
    const status=titles[data.status];
    if(!status || !Number.isInteger(data.elapsedMinutes) || data.elapsedMinutes<0) throw new Error();
    const open=data.status==="open";
    const left=data.reason==="ready" && data.moment==="remaining";
    const stamp=mock ? "Invented example" : city ? "Boston 311 public status" : "Status you entered";
    id("case-source").textContent=stamp;
    id("case-state").textContent=status;
    id("case-state").classList.toggle("caution",!open);
    id("case-type").textContent=data.service||"Boston 311 report";
    const output=id("answer-value");
    output.replaceChildren();
    output.hidden=data.reason!=="ready";
    if (data.reason==="ready") {
      if(!open || !["intake","remaining"].includes(data.moment) || !Number.isInteger(data.tenth) || data.tenth<1 || data.tenth>9) throw new Error();
      id("outcome").textContent="Open for "+elapsed(data.elapsedMinutes);
      output.append(node("small", left ? "Historical estimate · next 7 days" : "Historical estimate · at five minutes"));
      output.append(node("strong","About "+data.tenth+" in 10"));
      const marks=node("div",undefined,"dots");
      marks.setAttribute("aria-hidden","true");
      for(let i=0;i<10;i++)marks.append(node("i",undefined,i<data.tenth?"yes":""));
      output.append(marks);
      output.append(node("p",left
        ? "similar cases still open this long were estimated to close by "+when(data.until)+"."
        : "similar cases were estimated to close within a week of filing, by "+when(data.until)+"."));
      id("answer-detail").textContent=left
        ? "This assumes the case has stayed open. Boston may close a case before the work is done."
        : "This estimates the original outlook at five minutes. The clock starts when you filed, and closure may come before a repair.";
      id("case-guidance").textContent="Check the City tracker for changes. If you need an update, ask which team has the request and when to follow up.";
      id("how-result").hidden=false;
      id("result-explainer").textContent=left
        ? "This estimate uses past reports with the same issue type and a similar wait. It accounts for the filing weekday and for requests that left the original queue."
        : data.method==="incumbent"
          ? "This estimate uses the issue type, filing time and historical workload. It uses no description or image."
          : (data.usedText
          ? "The model combined filing details with wording filtered on this computer using BERT. Descriptions can change after filing. No photo is used."
          : "This estimate uses filing details without usable report wording. No photograph or attachment indicator is used.");
    } else {
      const copy=descriptions[data.reason]||descriptions.unknown;
      id("outcome").textContent=copy[0];
      id("answer-detail").textContent=copy[1];
      id("case-guidance").textContent=copy[2];
      id("how-result").hidden=true;
    }
    const receipt=id("case-timeline");
    receipt.replaceChildren();
    function row(key,value) {
      const line=node("div");
      line.append(node("dt",key),node("dd",value));
      receipt.append(line);
    }
    row("Filed",when(data.opened));
    if(data.updated)row("Last City update",when(data.updated));
    if(open&&!data.tenth)row("Time open",elapsed(data.elapsedMinutes));
    row(mock?"Example as of":city?"Checked":"Status as of",when(data.checked));
    if(data.reason==="ready")row("Historical records through","Nov 22, 2026");
    if(mock)id("result-explainer").prepend("This report is invented. ");
    if(invented && data.reason==="ready") {
      output.querySelector("small").textContent="Illustration only";
      id("result-explainer").textContent="This preview uses a fixed example value. It cannot check real reports or run the private model.";
    }
    wipe();
    start.hidden=true;
    result.hidden=false;
    heading.hidden=true;
    result.focus({preventScroll:true});
    result.scrollIntoView({block:"nearest"});
    expiresAt=(mock ? Date.now() : Math.min(Date.now(),Date.parse(data.checked)))+5*60000;
    expiry=window.setTimeout(()=>{restart();alertUser("stale");},Math.max(0,expiresAt-Date.now()));
  }
  async function submit(path,payload) {
    cancel();
    const key=revision, job=new AbortController();
    controller=job;
    const timer=window.setTimeout(()=>job.abort(),25000);
    busy.textContent=path==="/case" ? "Checking one request with Boston 311…" : "Checking for a reliable comparison…";
    setBusy(true);
    const data=JSON.stringify(payload);
    request.value="";
    text.value="";
    try {
      const response=await fetch(path,{method:"POST",signal:job.signal,cache:"no-store",referrerPolicy:"no-referrer",
        credentials:"omit",mode:"same-origin",redirect:"error",headers:{"Content-Type":"application/json","X-Request-Check":token},body:data});
      const value=await response.json();
      if(key!==revision || id("reported").hidden || document.hidden)return;
      if(!response.ok){alertUser(value.error);return;}
      if(path!=="/example" && (!Number.isFinite(Date.parse(value.checked)) || Date.now()-Date.parse(value.checked)>300000)){
        alertUser("stale");return;
      }
      show(value);
    } catch {
      if(key===revision)alertUser("offline");
    } finally {
      window.clearTimeout(timer);
      if(key===revision){controller=null;setBusy(false);}
    }
  }
  function protectedDate(dayText) {
    return exclusions.some(([from,through])=>from<=dayText&&dayText<=through);
  }
  function dateAvailability() {
    const today=day(0);
    filed.max=manualDate.max=today;
    const current=active==="lookup" ? filed : manualDate;
    const value=current.value;
    const paused=protectedDate(value);
    for (const form of [direct,manual]) {
      const submit=form.querySelector("button[type=submit]");
      const held=paused&&form.contains(current);
      submit.toggleAttribute("data-held",held);
      submit.disabled=held||Boolean(controller);
    }
    note.hidden=true;
    if(invented || (!paused && (value || !protectedDate(today)))) return;
    const [from,end]=exclusions.find(([a,b])=>a<=(value||today)&&(value||today)<=b);
    const renderDate=s=>new Date(s+"T12:00:00Z").toLocaleDateString("en-US",{month:"short",day:"numeric",year:"numeric",timeZone:"America/New_York"});
    const tracker=id("official-tracker").cloneNode(false);
    tracker.removeAttribute("id");
    tracker.textContent="City tracker";
    note.replaceChildren("For reports filed "+renderDate(from)+" through "+renderDate(end)+", use the ",tracker,
      ". This study keeps those dates separate for evaluation.");
    if(paused) {
      request.value=text.value="";
      clearClaims();
      (current===filed ? current : current.closest(".when")).after(note);
    } else {
      id("source-line").after(note);
    }
    note.hidden=false;
  }
  direct.addEventListener("submit",event=>{
    event.preventDefault();
    if(!hasLookup || active!=="lookup")return;
    if(protectedDate(filed.value)){request.value="";clearClaims();alertUser("restricted");return;}
    const permission=id("permission").checked;
    const original=id("continuous").checked;
    if(!permission){alertUser("consent");return;}
    submit("/case",{reference:request.value,filed:filed.value,permission,original,useWords:original&&id("use-text").checked});
    clearClaims();
  });
  manual.addEventListener("submit",event=>{
    event.preventDefault();
    if(active!=="manual")return;
    const v=id("manual-date").value;
    if(protectedDate(v)){text.value="";alertUser("restricted");return;}
    submit("/manual",{service:id("manual-issue").value,filed:v,time:id("manual-time").value,status:id("manual-state").value,words:text.value});
  });
  function clearClaims(){
    id("permission").checked=false;id("use-text").checked=false;id("continuous").checked=false;
    id("use-text-label").hidden=true;
  }
  id("continuous").addEventListener("change",()=>{
    id("use-text-label").hidden=!id("continuous").checked;
    if(!id("continuous").checked)id("use-text").checked=false;
  });
  for(const el of [request,filed])el.addEventListener("input",clearClaims);
  for(const form of [direct,manual])form.addEventListener("input",event=>{
    cancel();
    if(event.target===filed||event.target===manualDate)dateAvailability();
  });
  id("ref-choice").addEventListener("click",()=>mode("lookup",true));
  id("self-choice").addEventListener("click",()=>mode("manual",true));
  id("case-again").addEventListener("click",()=>restart(true));
  for(const button of document.querySelectorAll("[data-day]")){
    button.addEventListener("click",()=>{cancel();clearClaims();filed.value=day(Number(button.dataset.day));dateAvailability();});
  }
  tryExample.addEventListener("click",()=>{
    examples.querySelector("button")?.focus({preventScroll:true});
    id("fiction").scrollIntoView({block:"center"});
  });
  toggle.addEventListener("click",()=>{expanded=!expanded;drawExamples();});
  window.addEventListener("pagehide",()=>restart());
  window.addEventListener("pageshow",event=>{if(event.persisted)restart();});
  window.addEventListener("hashchange",()=>{if(id("reported").hidden)restart();});
  document.addEventListener("visibilitychange",()=>{
    if(document.hidden)restart();
    else if(expiresAt && Date.now()>=expiresAt){restart();alertUser("stale");}
    else dateAvailability();
  });
  window.addEventListener("focus",dateAvailability);
  async function init() {
    try {
      const response=await fetch("./options",{cache:"no-store",credentials:"omit",mode:"same-origin",redirect:"error",referrerPolicy:"no-referrer"});
      const data=await response.json();
      if(!response.ok || !Array.isArray(data.services) || !Array.isArray(data.excluded) || !data.excluded.length)throw new Error();
      hasLookup=data.direct===true;
      invented=data.invented===true;
      exclusions=data.excluded;
      tryExample.hidden=invented;
      filed.max=data.today;
      id("manual-date").max=data.today;
      for(const item of data.services)id("manual-issue").append(new Option(item,item));
      id("entry-choices").hidden=!hasLookup;
      id("fiction").hidden=false;
      drawExamples();
      mode(hasLookup ? "lookup" : "manual");
    } catch {alertUser("offline");}
  }
  init();
})();
