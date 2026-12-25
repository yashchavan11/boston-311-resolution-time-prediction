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
if (!/^http:\/\/127\.0\.0\.1:\d{4,5}$/.test(BASE)) { throw new Error("Use only a loopback invented fixture."); }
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
    "--disable-gpu", "--disable-extensions", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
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
  const drawn = (box) => { const seen = []; const watch = new MutationObserver(() => { const h = box.querySelector(".headline"), card = box.querySelector(".answer"); if (h && card) { const line = card.dataset.issue + " => " + h.textContent; if (seen[seen.length - 1] !== line) { seen.push(line); } } }); watch.observe(box, { childList: true, subtree: true }); return seen; };
  const overflow = () => document.documentElement.scrollWidth > document.documentElement.clientWidth;
`;

const CHECKS = [
  ["the phone offers three example buttons and never asks for a case number", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} await until(() => document.querySelector("#sample-list button"));
      return { visible: $("main").dataset.state === "ready" && !$("reported").hidden && $("planning").hidden,
        first: text("#page-question"), examples: document.querySelectorAll("#sample-list button").length, reference: !!$("reference-input"),
        manual: !$("no-number-button").hidden, preview: text("#site-notice"), overflow: overflow() };`);
    expect(seen.visible && seen.first === "Is this wait normal?" && seen.examples === 3 && !seen.reference && seen.manual,
           "the examples and the manual path must be visible");
    expect(!seen.overflow && seen.preview.includes("made-up"), "preview needs a visible notice and a phone layout");
  }],
  ["an invented example gives one answer without storing anything in the browser", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} const before = location.href;
      await until(() => document.querySelector('[data-sample="pothole"]'));
      document.querySelector('[data-sample="pothole"]').click();
      await until(() => document.querySelector("#reported-result .headline"));
      const card = document.querySelector("#reported-result .answer");
      return { answer: card.dataset.screen, headline: text(".headline"), status: text(".status-line"), stamp: text(".stamp"),
        action: document.querySelector(".next a").href, folded: !card.querySelector("details").open, onCard: document.activeElement === card,
        stored: localStorage.length + sessionStorage.length, same: location.href === before, overflow: overflow() };`);
    expect(seen.answer === "weekly_estimate" && seen.headline && seen.onCard && seen.folded, "the result must be focused with the details folded");
    expect(seen.action === "https://311.boston.gov/" && seen.stamp.endsWith("Boston time"), "the official link and as-of time must be visible");
    expect(seen.stored === 0 && seen.same && !seen.overflow, "nothing selected should persist");
    const reset = await tab.evaluate(`${HELPERS} document.querySelector(".again button").click();
      return !$("reported-ask").hidden && !document.querySelector(".answer") && document.activeElement.dataset.sample === "pothole";`);
    expect(reset, "start over must return focus and clear the previous answer");
  }],
  ["history restoration discards pending requests and old answers", async (tab) => {
    const clean = await tab.evaluate(`${HELPERS} await until(() => document.querySelector('[data-sample="reopened"]'));
      document.querySelector('[data-sample="reopened"]').click();
      await until(() => document.querySelector("#reported-result .headline"));
      const before = document.querySelector(".answer").dataset.screen;
      window.dispatchEvent(new PageTransitionEvent("pagehide", {persisted:true}));
      window.dispatchEvent(new PageTransitionEvent("pageshow", {persisted:true}));
      await until(() => document.querySelector("#sample-list button"));
      return before === "reopened" && !document.querySelector(".answer") && !$("reported-ask").hidden;`);
    expect(clean, "a previous request was left visible");
  }],
  ["a desktop can reach all examples without horizontal scrolling", async (tab) => {
    await tab.send("Emulation.setDeviceMetricsOverride", {width: 1366, height: 900, deviceScaleFactor: 1, mobile: false});
    const ok = await tab.evaluate(`${HELPERS} await until(() => document.querySelector("#other-samples button")); $("samples").open = true;
      const buttons = Array.from(document.querySelectorAll("#sample-list button, #other-samples button"));
      const labels = buttons.map(b => b.querySelector(".case-copy").firstChild.textContent);
      const icons = buttons.map(b => b.querySelector(".case-icon[aria-hidden=true] svg path").getAttribute("d"));
      return !overflow() && buttons.length === 17 && new Set(labels).size === 17 && new Set(icons).size === 17
        && getComputedStyle(document.querySelector(".harbor")).display !== "none";`);
    expect(ok, "the desktop examples or illustration are missing");
  }],
  ["a committed selection can be replaced without deleting it", async (tab) => {
    const ok = await tab.evaluate(`${HELPERS} location.hash = "#planning"; await wait(200);
      chip("Missed Waste Pick-up").click(); await until(() => document.querySelector("#planning-result .headline"));
      const input = $("service-input"); input.focus(); input.click();
      const all = $("service-list").querySelectorAll("[role=option]");
      const selected = input.selectionStart === 0 && input.selectionEnd === input.value.length;
      if (all.length !== 17 || !selected || $("service-list").hidden) return false;
      Array.from(all).find(item => item.textContent === "Street Light Outage").click();
      await until(() => document.querySelector("#planning-result .answer")?.dataset.issue === "Street Light Outage");
      document.querySelector("#planning .issue-toggle").click();
      return input.value === "" && document.activeElement === input && !$("service-list").hidden
        && !document.querySelector("#planning-result .answer") && !overflow();`);
    expect(ok, "a chosen service constrained the next search or left an earlier answer");
  }],
  ["a late answer is never drawn against a newer question", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} location.hash = "#planning"; await wait(200); const seenAnswers = drawn($("planning-result"));
      chip("Pothole").click(); await wait(300);
      const waiting = { status: text("#planning-status .busy"), answers: document.querySelectorAll("#planning-result .answer").length };
      const input = $("service-input"); input.focus(); input.value = "Litter"; input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true })); input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
      await until(() => document.querySelector("#planning-result .headline"));
      const second = document.querySelector("#planning-result .answer").dataset.issue;
      await wait(${SLOW_SECONDS * 1000 + 1200});
      return { waiting, second, afterTheLateAnswer: document.querySelector("#planning-result .answer").dataset.issue, field: input.value, everDrawn: seenAnswers, answers: document.querySelectorAll(".answer").length };`);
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
  ["an unusually long wait gets the City’s own follow-up page, and no forecast", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} await until(() => document.querySelector('[data-sample="delayed"]')); document.querySelector('[data-sample="delayed"]').click(); await until(() => document.querySelector("#reported-result .steps"));
      return { headline: text("#reported-result .headline"), body: text("#reported-result .sentences"), links: document.querySelectorAll(".steps a").length,
        quotes: Array.from(document.querySelectorAll(".steps blockquote")).map((q) => q.textContent), source: document.querySelector(".steps .source a").href, overflow: overflow() };`);
    expect(seen.headline === "This has been open much longer than usual." && !/in 10|week|month|%/.test(seen.body) && !seen.overflow, "an unusually long wait was given a figure: " + JSON.stringify(seen));
    expect(seen.links === 1 && seen.quotes.length === 1 && seen.quotes[0].includes("open 24 hours a day") &&
           seen.source === "https://www.boston.gov/departments/boston-311", "the official contact page or hours are missing");
  }],
  ["everything about the estimate that is not the answer waits under More details", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} await until(() => document.querySelector('[data-sample="pothole"]')); document.querySelector('[data-sample="pothole"]').click(); await until(() => document.querySelector("#reported-result .headline"));
      const details = document.querySelector("#reported-result details.more"); details.querySelector("summary").click(); await wait(50);
      return { open: details.open, lines: Array.from(details.querySelectorAll(".block p")).map((p) => p.textContent), method: details.querySelector("a").getAttribute("href"), overflow: overflow() };`);
    expect(seen.open && !seen.overflow && seen.lines[0].endsWith("requests of this kind are closed by now.") && seen.lines[1] === "This is counted from past requests of the same kind. It is not a promise by the City." &&
           !seen.lines.some((line) => /month/.test(line)), "the details are not the contract's: " + JSON.stringify(seen));
    expect(seen.method === "/methodology", "the way to the method is missing: " + seen.method);
  }],
  ["on the manual path, the issue type and the day are enough, and the page says the status was not checked", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} $("no-number-button").click(); const input = $("described-service-input");
      if (input.getAttribute("aria-expanded") !== "false") { throw new Error("Focusing the field must not hide the back button."); }
      input.focus(); input.value = "Sidewalk"; input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true })); input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
      const day = new Date(Date.now() - 12 * 86400000).toISOString().slice(0, 10); $("reported-on").value = day; $("reported-on").dispatchEvent(new Event("input", { bubbles: true }));
      $("describe-button").click(); await until(() => document.querySelector("#reported-result .headline"));
      return { chosen: input.value, headline: text("#reported-result .headline"), folded: text("#reported-result details.more"), caveat: text("#reported-result .caveat"), overflow: overflow() };`);
    expect(seen.chosen === "Sidewalk Repair" && seen.headline, "the described request got no answer: " + JSON.stringify(seen));
    expect(seen.folded.includes("We did not check the City's records for this request.") && !seen.overflow, "the page does not say that the status was not checked: " + seen.folded);
    expect(seen.folded.includes("It is not a promise by the City."), "an estimate for an open request must say it is no promise: " + seen.folded);
  }],
  ["a day spanning the 30-day limit offers a way to add the filing time", async (tab) => {
    const seen = await tab.evaluate(`${HELPERS} $("no-number-button").click(); const input = $("described-service-input");
      input.value = "Sidewalk Repair"; input.dispatchEvent(new Event("input", { bubbles: true }));
      const day = new Date($("reported-on").max + "T12:00:00Z");
      day.setUTCDate(day.getUTCDate() - 30);
      $("reported-on").value = day.toISOString().slice(0, 10);
      $("reported-on").dispatchEvent(new Event("input", { bubbles: true })); $("describe-button").click();
      await until(() => document.querySelector("#reported-result .headline"));
      const button = document.querySelector(".next button");
      if (!button) { return false; }
      button.click(); await wait(50);
      const correct = document.activeElement === $("reported-at") && input.value === "Sidewalk Repair";
      $("reported-at").value = "03:00"; $("describe-button").click();
      await until(() => document.querySelector("#reported-result .headline")); return correct && !overflow();`);
    expect(seen, "a date-only comparison did not preserve the form when adding the time");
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
