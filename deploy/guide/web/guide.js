/* The trial accepts names of invented scenarios only. Never send typed user input. */
"use strict";
const menu = [
  [
    "street",
    "Streetlight out",
    "Open for 12 hours",
    "M5 22V6q0-4 4-4h6M11 7a4 4 0 0 1 8 0H11Zm1 3-1 3m4-3v4m3-4 1 3M2 22h6"
  ],
  [
    "road",
    "Pothole",
    "Filed 30 min ago",
    "M2 10l3-4 8-2 6 2 3 5-4 4-7 2-7-2-2-5Zm4 1 5 2 6-2M3 20l4-2m10 0 4 2"
  ],
  [
    "bin",
    "Missed trash pickup",
    "Just reported",
    "M4 7h16M9 7V4h6v3M6 7l1 14h10l1-14M10 11v6m4-6v6"
  ],
  [
    "park",
    "Park upkeep",
    "Closed",
    "M2 18h20M5 18v4m14-4v4M4 14h16V8H4v6Zm3 0v4m10-4v4M8 5V2m8 3V2"
  ],
  [
    "tree",
    "Fallen branch",
    "Transferred",
    "M4 21 18 3M9 15 6 9m6 2 6-1m-3-3V3m-5 16h11M18 16l3 3-3 3"
  ],
  [
    "sidewalk",
    "Broken sidewalk",
    "Reopened",
    "M4 21 8 3h8l4 18H4ZM6 12h12M9 18l4-3-3-3 4-4-3-2"
  ],
  [
    "rubbish",
    "Litter",
    "Open for hours",
    "m4 15 1-5 6 1 2 5-5 4-4-5Zm9-9 4-3 4 4-4 3-4-4ZM3 22h18m-5-7 3-2 2 3-3 3Z"
  ],
  [
    "prune",
    "Tree pruning",
    "Over a month",
    "M12 2 6 10h3l-5 6h16l-5-6h3l-6-8Zm0 14v6M8 22h8"
  ],
  [
    "sign",
    "Damaged light",
    "Unclear status",
    "M3 22h15M5 22l5-10-2-3 7-6h4m-5 4h6l-1-4M18 11v3m0 3v1"
  ],
  [
    "overflow",
    "Overflowing bin",
    "First few minutes",
    "M4 10h16M6 10l1 11h10l1-11M7 7 5 4l3-2 3 4m2 0 3-4 3 2-2 3m-7 7v4m4-4v4"
  ]
];
const el = id => document.getElementById(id);
const node = (tag, text = "", cls = "") => {
  const item = document.createElement(tag);
  item.textContent = text;
  item.className = cls;
  return item;
};
const info = {
  closed: ["Closed", "The City closed this report",
    "The work may still need attention. If the issue remains, read the closing note before filing again."],
  transferred: ["Transferred", "The request changed hands",
    "The original wait estimate no longer applies. Ask which team is handling it now."],
  reopened: ["Reopened", "The request was reopened",
    "An earlier estimate no longer applies. Ask when the new review began."],
  age: ["Open over 30 days", "Ask for a progress update",
    "This guide covers waits of up to 30 days. Ask 311 when the team last reviewed the report."],
  unknown: ["Unconfirmed", "The status is unclear",
    "Check the original report before relying on a wait estimate."],
  first: ["Just filed", "It’s too early to estimate",
    "Give the City a few minutes to process the report. Keep your confirmation."],
  high: ["Open", "No reliable estimate",
    "The estimate falls outside the range this guide can show reliably. Check for updates before filing again."]
};
const descriptions = {
  street: "One streetlight has gone dark by a crosswalk.",
  road: "Deep hole in the road along a crossing.",
  rubbish: "Litter and broken glass are on the sidewalk.",
  bin: "A trash bin was missed during the pickup.",
  park: "A park bench has a broken slat.",
  tree: "A fallen branch blocks the path.",
  sidewalk: "A slab of the sidewalk is raised.",
  prune: "Branches hang low over the sidewalk.",
  sign: "A light fixture is damaged.",
  overflow: "The bin is overflowing."
};
let current = 1;
let mode = "reported";
let generation = 0;
let pending = null;
let deferred = "";

function symbol(path) {
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
  const line = document.createElementNS(ns, "path");
  for (const [key, value] of Object.entries({
    viewBox:"0 0 24 24", fill:"none", stroke:"currentColor", "stroke-width":1.8,
    "stroke-linecap":"round", "stroke-linejoin":"round", "aria-hidden":"true"
  })) svg.setAttribute(key, value);
  line.setAttribute("d", path);
  svg.append(line);
  return svg;
}

function erase() {
  generation++;
  deferred="";
  if (pending) pending.abort();
  pending = null;
  el("extra").open = false;
  el("extra").hidden = el("result").hidden = true;
  for (const k of ["state","asof","headline","summary","caution","detail","next","announce","timeline"])
    el(k).replaceChildren();
}

function art(label) {
  const drawing = new Image();
  drawing.alt = "";
  drawing.width = 384;
  drawing.height = 240;
  drawing.src = "./art/" + label + ".png";
  el("picture").replaceChildren(drawing);
}

function history(what, when) {
  const row = node("div");
  row.append(node("dt", what), node("dd", when));
  el("timeline").append(row);
}

function announce(text) {
  if (el("selector").open) deferred=text;
  else el("announce").textContent=text;
}

function format(value, short = false) {
  const point = new Date(value);
  if (!Number.isFinite(point.valueOf())) throw new Error();
  const parts = {timeZone:"America/New_York", month:"short", day:"numeric", hour:"numeric",
                 minute:"2-digit", timeZoneName:"short"};
  if (!short) parts.year = "numeric";
  return new Intl.DateTimeFormat("en-US",parts).format(point).replace("12:00 PM","noon");
}

function display(data, label, move) {
  if (!data || data.source !== "example" || !Number.isInteger(data.elapsedMinutes) ||
      data.elapsedMinutes < 0 || !data.opened || !data.checked) throw new Error();
  const numerical = data.reason === "ready";
  const intake = data.moment === "intake";
  const m = data.elapsedMinutes;
  const explanation = [];
  if (numerical) {
    if (data.status !== "open" || !Number.isInteger(data.tenth) || data.tenth < 1 || data.tenth > 9 ||
        !["remaining", "intake"].includes(data.moment) || !data.until || !data.start ||
        (intake ? (m<5 || m>=60 || data.start!==data.opened || data.method!=="adaptive" || data.usedText!==true)
                : (m<60 || m>43200 || data.start!==data.checked || data.method!=="incumbent" || data.usedText!==false)) ||
        Date.parse(data.until)-Date.parse(data.start)!==604800000) throw new Error();
    el("state").textContent = "Open for " + (m<60 ? m+" minutes" : Math.floor(m/60)+" hours");
    el("headline").textContent = "About "+data.tenth+" in 10";
    el("summary").textContent = intake
      ? "similar requests open at five minutes may be marked closed within a week of filing."
      : "similar requests still open this long may be marked closed in the week after this check.";
    el("caution").textContent = intake
      ? "This estimate can’t tell you how much longer you’ll wait. Closure doesn’t guarantee a repair."
      : "Closed doesn’t always mean the work is done.";
    explanation.push(intake
      ? "The model combined this example’s wording, issue type, filing time and historical workload. The comparison covers the first week after filing."
      : "This comparison uses earlier reports of the same type still open at a similar age. It assumes no reopening or transfer.");
    explanation.push("The end of the comparison period is not a City deadline.");
  } else {
    if (!Object.hasOwn(info,data.reason) || data.tenth!==null || data.moment!==null ||
        data.method!==null || data.start!==null || data.until!==null || data.usedText) throw new Error();
    const [tag,heading,body] = info[data.reason];
    el("state").textContent=tag;
    el("headline").textContent=heading;
    el("summary").textContent=body;
    explanation.push("The guide has no reliable wait estimate for this situation.");
  }
  el("state").classList.toggle("held",!numerical);
  el("headline").classList.toggle("primary",numerical);
  el("caution").hidden=!numerical;
  el("asof").textContent=format(data.checked,true);
  el("detail").textContent="Invented report. "+descriptions[label]+" "+explanation.join(" ");
  history("Filed",format(data.opened));
  history("Example checked",format(data.checked));
  if (numerical) {
    history("Comparison ends",format(data.until));
    history("Model history through","Nov 22, 2026");
  }
  el("extra-name").textContent=numerical?"How to read this estimate":"About this example";
  el("next").textContent="Track a real report";
  el("next-action").href="https://311.boston.gov/";
  el("waiting").hidden=true;
  el("result").hidden=el("extra").hidden=false;
  const tracking = el("official-help").contains(document.activeElement);
  el("official-help").hidden=true;
  el("announce").replaceChildren();
  if (tracking) el("next-action").focus({preventScroll:true});
  const canFocus = move && !tracking && !el("selector").open &&
    (!document.activeElement || document.activeElement === document.body ||
     [el("waiting"),el("choose"),el("retry"),el("try-example")].includes(document.activeElement));
  if (canFocus) el("result").focus({preventScroll:true});
  else announce([
    el("issue").textContent, el("state").textContent, el("headline").textContent+" "+el("summary").textContent,
    el("caution").textContent, el("next").textContent
  ].filter(Boolean).map(text=>/[.!?]$/.test(text)?text:text+".").join(" "));
}

function selectSample() {
  erase();
  const [label, name, state, icon]=menu[current];
  art(label);
  el("issue").textContent=name;
  el("icon").replaceChildren(symbol(icon));
  el("sample-time").textContent=state;
  el("sample-description").textContent=descriptions[label];
  el("waiting").hidden=true;
  el("waiting").setAttribute("aria-busy","false");
  el("start-area").hidden=false;
  el("official-help").hidden=false;
}

async function ask(move=true) {
  selectSample();
  const ticket=generation, [label]=menu[current];
  const request=new AbortController();
  pending=request;
  el("start-area").hidden=true;
  el("waiting").hidden=false;
  el("waiting").setAttribute("aria-busy","true");
  el("progress").textContent="Checking the example…";
  el("announce").textContent="Checking the example…";
  el("explain").textContent="The model may take a moment to start.";
  el("retry").hidden=true;
  const slow=window.setTimeout(()=>{
    if (ticket!==generation || mode!=="reported") return;
    el("explain").textContent="The first check can take about 30 seconds while the model starts. You can still use the City tracker below.";
  },4500);
  const timer=window.setTimeout(()=>request.abort(),56000);
  try {
    const response=await fetch("./v1/example",{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({example:label}),
      credentials:"omit",cache:"no-store",mode:"same-origin",redirect:"error",
      referrerPolicy:"strict-origin",signal:request.signal
    });
    if (!response.ok) throw new Error();
    const data=await response.json();
    if (ticket!==generation || mode!=="reported") return;
    if (request.signal.aborted) throw new Error();
    display(data,label,move);
  } catch {
    if (ticket!==generation || mode!=="reported") return;
    erase();
    el("waiting").hidden=false;
    el("official-help").hidden=false;
    el("progress").textContent="The example is unavailable";
    el("explain").textContent="Try again in a moment. For a real report, use the City tracker below.";
    el("waiting").setAttribute("aria-busy","false");
    el("retry").hidden=false;
    if (!el("selector").open && (!document.activeElement || document.activeElement === document.body ||
        [el("waiting"),el("choose"),el("retry"),el("try-example")].includes(document.activeElement)))
      el("waiting").focus({preventScroll:true});
    else announce(el("progress").textContent);
  } finally {
    window.clearTimeout(timer);
    window.clearTimeout(slow);
    if (ticket===generation) {
      pending=null;
      el("waiting").setAttribute("aria-busy","false");
    }
  }
}

function openChoices() {
  const host=el("options");
  host.replaceChildren();
  menu.forEach(([label,name,state,path],index)=>{
    const choice=node("button","","sample");
    choice.type="button";
    choice.setAttribute("aria-pressed",String(index===current));
    const icon=node("span","","symbol");
    icon.append(symbol(path));
    const title=node("span",name);
    title.append(node("small",state));
    choice.append(icon,title);
    choice.addEventListener("click",()=>{
      current=index;
      el("selector").close();
      ask(true);
    });
    host.append(choice);
  });
  el("selector").showModal();
  host.children[current].focus();
}

el("choose").addEventListener("click",openChoices);
el("selector").addEventListener("close",()=>{
  if (deferred && !el("selector").open) {
    el("announce").textContent=deferred;
    deferred="";
  }
});
el("close").addEventListener("click",()=>el("selector").close());
el("retry").addEventListener("click",()=>ask(true));
el("try-example").addEventListener("click",()=>ask(true));
for (const key of ["reported","planning"]) el(key).addEventListener("click",()=>{
  if (mode===key) return;
  mode=key;
  const filed=mode==="reported";
  erase();
  el("reported").setAttribute("aria-pressed",String(filed));
  el("planning").setAttribute("aria-pressed",String(!filed));
  el("case-area").hidden=!filed;
  el("file-area").hidden=filed;
  el("official-help").hidden=false;
  el("question").textContent=filed?"What happens next?":"How long might it take?";
  el("intro").textContent=filed?"Try an invented report to see what the wait means and how to follow up.":"Start with the type of issue you want to report.";
  if (filed) selectSample();
  else {
    art("graffiti");
    el("before-title").focus({preventScroll:true});
  }
});
window.addEventListener("pagehide",()=>erase());
window.addEventListener("pageshow", e=>{if(e.persisted && mode==="reported") selectSample();});
selectSample();
el("case-area").hidden=el("switch").hidden=false;
