/* The resident pages in a real browser, against the real service code on an invented city.

   Run:   node tests/browser/pages.e2e.js --base http://127.0.0.1:8765 [--chrome <path>]
   The service must be the invented city with late answers for one issue type:
          python benchmarks/service/invented_city.py serve --port 8765 --slow "Pothole=2"
   tests/test_pages_in_a_browser.py starts both and runs this when B311_BROWSER_TESTS=1.

   No package is needed: the browser is driven over its debugging port with the WebSocket that
   Node 22 and later have built in. Each check runs in a fresh tab, at a phone's size.

   What it checks is what tests without a browser cannot: that the page is wired to its logic.
   A late answer is never drawn against a newer question, the request number stays out of the
   address and the browser's storage, nothing is wider than a phone's screen, and the keyboard
   reaches and works every control. */
"use strict";

const { spawn } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const args = process.argv.slice(2);
const option = (name, fallback) => { const i = args.indexOf(name); return i === -1 ? fallback : args[i + 1]; };
const BASE = option("--base", "http://127.0.0.1:8765");
const SLOW_SECONDS = Number(option("--slow-seconds", "2"));
const CANDIDATES = [option("--chrome", ""), process.env.CHROME || "", "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe", "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium",
  "/usr/bin/chromium-browser", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"];

function fail(message) { console.error("FAILED: " + message); process.exitCode = 1; throw new Error(message); }
function expect(condition, message) { if (!condition) { fail(message); } }

async function startBrowser() {
  const binary = CANDIDATES.find((candidate) => candidate && fs.existsSync(candidate));
  if (!binary) { console.error("no Chrome or Edge was found, so the pages were not checked"); process.exit(2); }
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "b311-browser-"));
  const child = spawn(binary, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check",
    "--disable-gpu", "--no-sandbox", "--disable-extensions", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  const address = await new Promise((resolve, reject) => {
    let seen = "";
    const timer = setTimeout(() => reject(new Error("the browser did not say where to reach it: " + seen.slice(-300))), 30000);
    child.stderr.on("data", (chunk) => {
      seen += chunk.toString();
      const found = /DevTools listening on (ws:\/\/\S+)/.exec(seen);
      if (found) { clearTimeout(timer); resolve(found[1]); }
    });
    child.on("exit", () => reject(new Error("the browser stopped before it could be reached")));
  });
  const socket = new WebSocket(address);
  await new Promise((resolve, reject) => { socket.addEventListener("open", resolve); socket.addEventListener("error", reject); });
  let nextId = 1;
  const waiting = new Map();
  const listeners = [];
  socket.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.id && waiting.has(message.id)) {
      const { resolve, reject } = waiting.get(message.id); waiting.delete(message.id);
      if (message.error) { reject(new Error(message.error.message)); } else { resolve(message.result); }
    } else { listeners.forEach((listener) => listener(message)); }
  });
  const send = (method, params, sessionId) => new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params: params || {}, sessionId }));
  });
  const close = () => { try { socket.close(); } catch (e) { /* already closed */ } child.kill(); try { fs.rmSync(profile, { recursive: true, force: true }); } catch (e) { /* in use: left for the system to clear */ } };
  return { send, listeners, close, name: path.basename(binary) };
}

// A fresh tab at a phone's size. Returns helpers bound to it.
async function openTab(browser, address) {
  const { targetId } = await browser.send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await browser.send("Target.attachToTarget", { targetId, flatten: true });
  const errors = [];
  browser.listeners.push((message) => {
    if (message.sessionId !== sessionId) { return; }
    if (message.method === "Runtime.exceptionThrown") { errors.push(message.params.exceptionDetails.text + " " + JSON.stringify(message.params.exceptionDetails.exception || {}).slice(0, 200)); }
    if (message.method === "Log.entryAdded" && message.params.entry.level === "error") { errors.push(message.params.entry.text + " " + (message.params.entry.url || "")); }
  });
  const send = (method, params) => browser.send(method, params, sessionId);
  await send("Page.enable"); await send("Runtime.enable"); await send("Log.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 375, height: 812, deviceScaleFactor: 2, mobile: true });
  const evaluate = async (expression) => {
    const result = await send("Runtime.evaluate", { expression: `(async () => { ${expression} })()`, awaitPromise: true, returnByValue: true });
    if (result.exceptionDetails) { fail("the page threw: " + JSON.stringify(result.exceptionDetails.exception || result.exceptionDetails).slice(0, 400)); }
    return result.result.value;
  };
  const key = async (name, code, keyCode) => {
    await send("Input.dispatchKeyEvent", { type: "keyDown", key: name, code: code || name, windowsVirtualKeyCode: keyCode, nativeVirtualKeyCode: keyCode });
    await send("Input.dispatchKeyEvent", { type: "keyUp", key: name, code: code || name, windowsVirtualKeyCode: keyCode, nativeVirtualKeyCode: keyCode });
  };
  await send("Page.navigate", { url: address });
  await evaluate(`for (let i = 0; i < 100 && document.getElementById("main").dataset.state !== "ready"; i++) { await new Promise(r => setTimeout(r, 100)); }`);
  return { send, evaluate, key, errors, close: () => browser.send("Target.closeTarget", { targetId }) };
}

const HELPERS = `
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const $ = (id) => document.getElementById(id);
  const text = (selector) => { const node = document.querySelector(selector); return node ? node.textContent.trim() : null; };
  const until = async (test, ms) => { for (let i = 0; i < (ms || 5000) / 50; i++) { if (test()) { return true; } await wait(50); } return false; };
  const chip = (name) => Array.from(document.querySelectorAll("#common-list button")).find((b) => b.textContent === name);
  const drawn = (box) => { const seen = []; const watch = new MutationObserver(() => { const h = box.querySelector(".headline"), e = box.querySelector(".eyebrow"); if (h && e) { const line = e.textContent + " => " + h.textContent; if (seen[seen.length - 1] !== line) { seen.push(line); } } }); watch.observe(box, { childList: true, subtree: true }); return seen; };
  const overflow = () => document.documentElement.scrollWidth > document.documentElement.clientWidth;
`;

const CHECKS = [
  ["the first screen is one question, ready to use, and nothing is wider than a phone", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} return { state: $("main").dataset.state, heading: text("#reported-title"), lookup: !$("lookup-form").hidden, describe: $("describe-form").hidden,
      planning: $("planning").hidden, overflow: overflow(), independent: document.querySelector(".brand-note").textContent.includes("An independent project") && document.body.textContent.includes("not run by or affiliated with the City of Boston"),
      fields: document.querySelectorAll("#reported input:not([type=hidden])").length, visibleFields: Array.from(document.querySelectorAll("input, select")).filter((e) => e.offsetParent !== null).length };`);
    expect(seen.state === "ready" && seen.heading === "Is my 311 request taking longer than usual?", "the main half is not the first screen: " + JSON.stringify(seen));
    expect(seen.lookup && seen.describe && seen.planning, "more than the request number is asked for on the first screen");
    expect(seen.visibleFields === 1, `the first screen shows ${seen.visibleFields} fields, and it should show one`);
    expect(!seen.overflow && seen.independent, "the page is wider than the screen or does not say it is independent");
  }],
  ["a request number gives one answer, and the number stays out of the address and the browser's storage", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} const before = location.href; $("reference-input").value = "bcs 9000 0103"; $("lookup-button").click();
      await until(() => document.querySelector("#reported-result .headline"));
      const stored = []; for (let i = 0; i < localStorage.length; i++) { stored.push(localStorage.key(i) + "=" + localStorage.getItem(localStorage.key(i))); }
      return { headline: text("#reported-result .headline"), eyebrow: text("#reported-result .eyebrow"), address: location.href, sameAddress: location.href === before,
        stored: stored.join(" "), session: sessionStorage.length, cookies: document.cookie, formHidden: $("reported-ask").hidden, answers: document.querySelectorAll(".answer").length,
        focus: document.activeElement.className, overflow: overflow(), history: history.length, status: text("#reported-result .status-line"),
        folded: !document.querySelector("#reported-result details.more").open, question: getComputedStyle($("reported-title")).position,
        visible: Array.from(document.querySelectorAll("#reported-result p, #reported-result h2, #reported-result li")).filter((n) => !n.closest("details") && n.offsetParent !== null).map((n) => n.textContent),
        buttons: Array.from(document.querySelectorAll("#reported-result .button")).length,
        official: Array.from(document.querySelectorAll(".next a")).map((a) => a.textContent + "|" + a.href + "|" + a.rel) };`);
    expect(seen.headline && seen.answers === 1 && seen.eyebrow.endsWith("BCS-90000103"), "no single answer was drawn: " + JSON.stringify(seen));
    expect(seen.sameAddress && !seen.address.includes("9000"), "the address changed or holds the number: " + seen.address);
    expect(!seen.stored.includes("9000") && seen.session === 0 && seen.cookies === "", "the number or something else was stored in the browser: " + seen.stored.slice(0, 200));
    expect(seen.formHidden && seen.focus.includes("answer"), "the answer did not replace the form and take the focus");
    expect(!seen.overflow && /^Open for \d+ days( as of [A-Z][a-z]+ \d+)?$/.test(seen.status) && seen.question === "absolute", "the answer is wider than the screen or does not say how long the request has been open: " + seen.status);
    expect(seen.folded && !seen.visible.some((line) => /month|%|closed by now|more days/.test(line)) && seen.visible.filter((line) => /in 10|Very few|More than half/.test(line)).length === 1,
           "the default screen holds more than one estimate: " + seen.visible.join(" | "));
    expect(seen.buttons === 1 && seen.official.length === 1 && seen.official[0] === "Track your request with Boston 311|https://311.boston.gov/|noopener noreferrer", "there is not one next action, the City's own: " + seen.official.join(" "));
    const again = await tab.evaluate(`${HELPERS} Array.from(document.querySelectorAll("button")).find((b) => b.textContent === "Check another request").click(); await wait(100);
      return { form: !$("reported-ask").hidden, field: $("reference-input").value, answers: document.querySelectorAll(".answer").length, focus: document.activeElement.id };`);
    expect(again.form && again.field === "" && again.answers === 0 && again.focus === "reference-input", "checking another request did not start from an empty field: " + JSON.stringify(again));
  }],
  ["something that is not a request number is caught at the field, and nothing is sent", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} const sent = () => performance.getEntriesByType("resource").filter((e) => e.name.includes("/lookups") && !e.name.includes("samples")).length; const before = sent();
      $("reference-input").value = "BCS-12"; $("lookup-button").click(); await wait(400);
      return { error: text("#reference-error"), invalid: $("reference-input").getAttribute("aria-invalid"), focus: document.activeElement.id, sent: sent() - before, answers: document.querySelectorAll(".answer, .problem").length };`);
    expect(seen.error && seen.error.includes("8 digits") && seen.invalid === "true" && seen.focus === "reference-input", "the field did not say what is wrong: " + JSON.stringify(seen));
    expect(seen.sent === 0 && seen.answers === 0, "something was sent or drawn for a number that is not one");
  }],
  ["a late answer is never drawn against a newer question", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} location.hash = "#planning"; await wait(200); const seenAnswers = drawn($("planning-result"));
      chip("Pothole").click(); await wait(300);
      const waiting = { status: text("#planning-status .busy"), answers: document.querySelectorAll("#planning-result .answer").length };
      const input = $("service-input"); input.focus(); input.value = "Litter"; input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true })); input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
      await until(() => document.querySelector("#planning-result .headline"));
      const second = text("#planning-result .eyebrow");
      await wait(${SLOW_SECONDS * 1000 + 1200});
      return { waiting, second, afterTheLateAnswer: text("#planning-result .eyebrow"), field: input.value, everDrawn: seenAnswers, answers: document.querySelectorAll(".answer").length };`);
    expect(seen.waiting.status && seen.waiting.answers === 0, "nothing said that the page was waiting: " + JSON.stringify(seen.waiting));
    expect(seen.second === "Litter & Debris" && seen.afterTheLateAnswer === seen.second && seen.field === "Litter & Debris", "the answer on the screen is not the newer question's: " + JSON.stringify(seen));
    expect(seen.everDrawn.length === 1 && seen.everDrawn[0].startsWith("Litter & Debris") && seen.answers === 1, "an answer for the older question was drawn at some point: " + seen.everDrawn.join(" / "));
  }],
  ["an answer goes the moment its field is edited, and comes back only for a new choice", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} location.hash = "#planning"; await wait(200); chip("Litter & Debris").click(); await until(() => document.querySelector("#planning-result .headline"));
      const shortcutsWhileShown = $("common").hidden; const input = $("service-input"); input.focus(); input.value = "Litter & Debri"; input.dispatchEvent(new Event("input", { bubbles: true }));
      return { shortcutsWhileShown, answersAfterEdit: document.querySelectorAll("#planning-result .answer").length, shortcutsBack: !$("common").hidden };`);
    expect(seen.shortcutsWhileShown && seen.answersAfterEdit === 0 && seen.shortcutsBack, "an answer stayed beside a field that no longer matches it: " + JSON.stringify(seen));
  }],
  ["moving to the other half drops what was on its way", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} location.hash = "#planning"; await wait(200); const one = drawn($("planning-result")), two = drawn($("reported-result"));
      chip("Pothole").click(); await wait(200); location.hash = "#reported"; await wait(${SLOW_SECONDS * 1000 + 1200});
      return { drawn: one.concat(two), answers: document.querySelectorAll(".answer").length, mode: $("mode-reported").getAttribute("aria-current"), planningHidden: $("planning").hidden, field: $("service-input").value };`);
    expect(seen.drawn.length === 0 && seen.answers === 0, "an answer was drawn after the resident had moved on: " + seen.drawn.join(" / "));
    expect(seen.mode === "page" && seen.planningHidden && seen.field === "", "the other half was not left clean: " + JSON.stringify(seen));
  }],
  ["an unusually long wait gets the City's own next steps with numbers a phone can call, and no figure", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} $("reference-input").value = "BCS-90000115"; $("lookup-button").click(); await until(() => document.querySelector("#reported-result .steps"));
      return { headline: text("#reported-result .headline"), body: text("#reported-result .sentences"), calls: Array.from(document.querySelectorAll(".steps a[href^='tel:']")).map((a) => a.textContent + "|" + a.getAttribute("href")),
        quotes: Array.from(document.querySelectorAll(".steps blockquote")).map((q) => q.textContent), source: document.querySelector(".steps .source a").href, overflow: overflow() };`);
    expect(seen.headline === "This has been open much longer than usual." && !/in 10|week|month|%/.test(seen.body) && !seen.overflow, "an unusually long wait was given a figure: " + JSON.stringify(seen));
    expect(seen.calls.join() === "3-1-1|tel:311,617-635-4500|tel:+16176354500" && seen.quotes[0] === "\u201cContact us by calling 3-1-1 or 617-635-4500\u201d" &&
           seen.source === "https://www.boston.gov/departments/boston-311", "the City's words were changed or cannot be called: " + JSON.stringify(seen));
  }],
  ["everything about the estimate that is not the answer waits under More details", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} $("reference-input").value = "BCS-90000103"; $("lookup-button").click(); await until(() => document.querySelector("#reported-result .headline"));
      const details = document.querySelector("#reported-result details.more"); details.querySelector("summary").click(); await wait(50);
      return { open: details.open, lines: Array.from(details.querySelectorAll(".block p")).map((p) => p.textContent), method: details.querySelector("a").getAttribute("href"), overflow: overflow() };`);
    expect(seen.open && !seen.overflow && seen.lines[0].endsWith("requests of this kind are closed by now.") && seen.lines[1] === "This is counted from past requests of the same kind. It is not a promise by the City." &&
           !seen.lines.some((line) => /month/.test(line)), "the details are not the contract's: " + JSON.stringify(seen));
    expect(seen.method === "/methodology", "the way to the method is missing: " + seen.method);
  }],
  ["without the number, the issue type and the day are enough, and the page says the status was not checked", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} $("no-number-button").click(); const input = $("described-service-input"); input.focus(); input.value = "Sidewalk"; input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true })); input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
      const day = new Date(Date.now() - 12 * 86400000).toISOString().slice(0, 10); $("reported-on").value = day; $("reported-on").dispatchEvent(new Event("input", { bubbles: true }));
      $("describe-button").click(); await until(() => document.querySelector("#reported-result .headline"));
      return { chosen: input.value, headline: text("#reported-result .headline"), folded: text("#reported-result details.more"), caveat: text("#reported-result .caveat"), overflow: overflow() };`);
    expect(seen.chosen === "Sidewalk Repair" && seen.headline, "the described request got no answer: " + JSON.stringify(seen));
    expect(seen.folded.includes("We did not check the City's records for this request.") && !seen.overflow, "the page does not say that the status was not checked: " + seen.folded);
    expect(seen.folded.includes("It is not a promise by the City."), "an estimate for an open request must say it is no promise: " + seen.folded);
  }],
  ["the time of day is asked for only when the hours matter, and an answer that needs it leads back to it", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} $("no-number-button").click(); const input = $("described-service-input"); input.focus(); input.value = "Missed"; input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true })); input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
      const boston = (back) => new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York" }).format(new Date(Date.now() - back * 86400000));
      const choose = (back) => { $("reported-on").value = boston(back); $("reported-on").dispatchEvent(new Event("input", { bubbles: true })); return !$("reported-at-field").hidden; };
      const offered = { threeDays: choose(3), yesterday: choose(1) };
      $("describe-button").click(); await until(() => document.querySelector("#reported-result .headline"));
      const first = { headline: text("#reported-result .headline"), way: Array.from(document.querySelectorAll(".next button")).map((b) => b.textContent).join() };
      const again = document.querySelector(".next button"); if (again) { again.click(); await wait(50); }
      const back = { focus: document.activeElement.id, service: $("described-service-input").value, day: $("reported-on").value === boston(1) };
      $("reported-at").value = "03:00"; $("describe-button").click(); await until(() => document.querySelector("#reported-result .headline"));
      return { offered, first, back, timed: text("#reported-result .status-line") + " / " + text("#reported-result .headline"), overflow: overflow() };`);
    expect(!seen.offered.threeDays && seen.offered.yesterday, "the time of day is asked for at the wrong moment: " + JSON.stringify(seen.offered));
    expect(seen.first.headline === "It is too early to compare this request with others." && seen.first.way === "Add about what time it was", "without a time: " + JSON.stringify(seen.first));
    expect(seen.back.focus === "reported-at" && seen.back.service === "Missed Waste Pick-up" && seen.back.day, "the way back lost what was entered: " + JSON.stringify(seen.back));
    expect(/^Open for (1 day|less than a day) \/ This /.test(seen.timed) && !seen.overflow, "with a time there is an answer: " + seen.timed);
  }],
  ["the keyboard alone reaches the field, chooses an issue type and gets an answer", async (tab) => {
    await tab.key("Tab", "Tab", 9);
    const first = await tab.evaluate(`return document.activeElement.textContent.trim();`);
    expect(first === "Skip to the main content", "the first stop of the keyboard is not the skip link: " + first);
    await tab.evaluate(`location.hash = "#planning"; await new Promise((r) => setTimeout(r, 200)); document.getElementById("service-input").focus();`);
    await tab.send("Input.insertText", { text: "street" });
    await tab.evaluate(`await new Promise((r) => setTimeout(r, 150));`);
    await tab.key("ArrowDown", "ArrowDown", 40);
    await tab.key("Enter", "Enter", 13);
    const seen = await tab.evaluate(`${HELPERS} await until(() => document.querySelector("#planning-result .headline"));
      return { field: $("service-input").value, expanded: $("service-input").getAttribute("aria-expanded"), headline: text("#planning-result .headline"), focus: document.activeElement.className };`);
    expect(seen.field === "Street Light Outage" && seen.expanded === "false" && seen.headline && seen.focus.includes("answer"), "the keyboard did not get an answer: " + JSON.stringify(seen));
  }],
];

(async () => {
  if (typeof WebSocket === "undefined") { console.error("this needs Node 22 or later (a built-in WebSocket)"); process.exit(2); }
  const browser = await startBrowser();
  let failed = 0;
  try {
    for (const [name, check] of CHECKS) {
      const tab = await openTab(browser, BASE + "/");
      try {
        await check(tab);
        expect(tab.errors.length === 0, "the page logged errors: " + tab.errors.join(" | "));
        console.log("ok      " + name);
      } catch (problem) {
        failed += 1;
        console.log("FAILED  " + name + "\n        " + problem.message);
      } finally { await tab.close(); }
    }
  } finally { browser.close(); }
  console.log(`${CHECKS.length - failed} of ${CHECKS.length} checks passed in ${browser.name}`);
  process.exit(failed ? 1 : 0);
})().catch((problem) => { console.error(problem); process.exit(1); });
