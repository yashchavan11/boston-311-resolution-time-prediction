/* Only invented time slots. No server, browser, network or stored case material. */
"use strict";
const assert = require("node:assert/strict");
const {test} = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const dir = path.resolve(__dirname, "../../b311/serving/static");
const html = fs.readFileSync(path.join(dir, "beta.html"), "utf8");
const css = fs.readFileSync(path.join(dir, "beta.css"), "utf8");
const script = fs.readFileSync(path.join(dir, "beta.js"), "utf8");
const policy = JSON.parse(fs.readFileSync(path.join(dir, "../display_checks.json"), "utf8"));
const {words, expectation, validate, decision, parse, originTime, bostonTime, issueChoices} = require(path.join(dir, "beta.js"));

const STEP = 300000;
const start = Date.parse("2026-12-25T06:00:00Z");
const iso = time => new Date(time).toISOString().replace(".000Z", "Z");
const labels = [...policy.typical_duration, ...policy.share_sentence, "Illegal Graffiti"];
function fixture(entries = 2, first = start, source = first - STEP) {
  const services = Object.fromEntries(labels.map(name => [name, Array.from({length: entries}, (_, i) =>
    name === "Illegal Graffiti" ? "x" : policy.typical_duration.includes(name) ? (i ? "d1" : "h0") : (i ? "f1-9" : "f7-4")
  )]));
  return {schema: 1, source_utc: iso(source), start_utc: iso(first), end_utc: iso(first + STEP * entries), services};
}

test("the catalog matches both reviewed display lists exactly, with a mandatory hold", () => {
  assert.equal(policy.typical_duration.length, 5);
  assert.equal(policy.share_sentence.length, 17);
  assert.deepEqual(issueChoices("", ""), labels.slice().sort((a, b) => a.localeCompare(b)));
  for (const name of labels) {
    const p = fixture();
    assert.equal(validate(p), true);
    p.services[name][1] = "w2";
    assert.equal(validate(p), policy.typical_duration.includes(name));
    p.services[name][1] = "f3-8";
    assert.equal(validate(p), name !== "Illegal Graffiti");
    p.services[name][1] = "x";
    assert.equal(validate(p), true);
  }
});

test("durations are only the reviewed steps, with singular forms and no numeric zero", () => {
  assert.equal(words("h0"), "Under an hour");
  assert.equal(words("h1"), "About an hour");
  for (let i = 2; i < 20; i++) { assert.equal(words("h" + i), "About " + i + " hours"); }
  assert.equal(words("d1"), "About a day");
  for (let i = 2; i < 14; i++) { assert.equal(words("d" + i), "About " + i + " days"); }
  assert.equal(words("w2"), "About 2 weeks");
  assert.match(words("x"), /reliable estimate/);
  assert.doesNotMatch(words("x"), /[0-9]/);
});

test("all approved frequencies have exact wording and horizon", () => {
  for (const [days, period] of [[1, "a day"], [3, "3 days"], [7, "a week"]]) {
    for (let i = 0; i <= 10; i++) {
      const share = i === 0 ? "Very few" : i === 5 ? "About half of" : i === 10 ? "Almost all" : "About " + i + " in 10";
      assert.equal(words("f" + days + "-" + i), share + " requests like this are closed within " + period + ".");
      const direction = i === 5 ? "About an even chance of closure" : i > 5 ? "Likely to close" : "Unlikely to close";
      assert.equal(expectation("f" + days + "-" + i), direction + " within " + period + " of filing");
    }
  }
});

test("no unknown token, numeric value or unsupported service can cause an estimate", () => {
  for (const unsafe of [null, true, 0, 1.5, {}, [], ["h1"], "x ", "h-1", "h00", "h20", "h21", "d0", "d01",
    "d14", "w1", "w3", "f0-9", "f7-01", "f7-11", "f7-1\n", "f14-2", "h1 ", "d+5", " f3-8", "F3-8"]) {
    const p = fixture();
    p.services["Needle Pickup"][1] = unsafe;
    assert.equal(validate(p), false);
    assert.equal(words(unsafe), words("x"));
    assert.equal(expectation(unsafe), words("x"));
    assert.equal(decision(p, "Pothole", start), "x");
  }
  for (const name of [undefined, 0, {}, "constructor", "__proto__", "Pothole ", "pothole", "Unreviewed", "Illegal Graffiti"]) {
    assert.equal(decision(fixture(), name, start), "x");
  }
});

test("reject a damaged release as a whole, including extra fields, labels, holes and hidden properties", () => {
  for (const change of [
    p => { p.schema = "1"; }, p => { p.schema = 2; }, p => { p.model = "extra"; },
    p => { delete p.source_utc; }, p => { delete p.services.Pothole; },
    p => { p.services.Other = ["x"]; }, p => { p.services["Illegal Graffiti"] = ["x", "h0"]; },
    p => { p.services.Pothole.push("x"); }, p => { delete p.services.Pothole[1]; },
    p => { p.services.Pothole.extra = true; }, p => { p.services.Pothole = "xx"; },
    p => { p.services.Other = {0: "x", 1: "x", length: 2}; }, p => { p.services.extra = ["x", "x"]; },
    p => { Object.defineProperty(p, "extra", {value: true}); }, p => { p.services = Object.create(p.services); },
    p => { Object.defineProperty(p.services, "Other", {get() { throw Error(); }}); }
  ]) {
    const p = fixture();
    change(p);
    assert.equal(validate(p), false);
    assert.equal(decision(p, "Pothole", start), "x");
  }
  for (const bad of [null, true, 0, -1, [], {}, "unavailable"]) { assert.equal(validate(bad), false); }
});

test("the wire reader refuses duplicates, non-JSON pages and oversized replies", () => {
  const p = fixture(), encoded = JSON.stringify(p);
  assert.deepEqual(parse(encoded), p);
  assert.deepEqual(parse(JSON.stringify(p, null, 2)), p);
  assert.equal(parse('{"schema":2,' + encoded.slice(1)), null);
  assert.equal(parse(encoded.replace('"Pothole":', '"Pothole":["x","x"],"Pothole":')), null);
  assert.equal(parse("<html>Missing</html>"), null);
  assert.equal(parse(" ".repeat(128 * 1024) + encoded), null);
  assert.equal(parse("{}"), null);
  assert.equal(parse(null), null);
});

test("dates require real UTC seconds, aligned bounds and a lifetime capped from the source", () => {
  const p = fixture();
  for (const value of ["2026-02-29T00:00:00Z", "2026-12-24T24:00:00Z", "2026-12-24T16:00:60Z",
    "2026-12-24T16:00:00+00:00", "2026-12-24T16:00:00.000Z", "2026-12-24 16:00:00", "yesterday", 0, undefined]) {
    assert.equal(validate({...p, source_utc: value}), false);
  }
  assert.equal(validate({...p, start_utc: iso(start + 1000)}), false);
  assert.equal(validate({...p, end_utc: iso(start + 2 * STEP - 1000)}), false);
  assert.equal(validate({...p, source_utc: iso(start + 1000)}), false);
  assert.equal(validate({...p, source_utc: iso(start - 1000)}), true);
  assert.equal(validate(fixture(0)), false);
  assert.equal(validate(fixture(432, start, start)), true);
  assert.equal(validate(fixture(432, start, start - 1000)), false);
  assert.equal(validate(fixture(433, start, start)), false);
  assert.equal(validate(fixture(270, start, Date.parse("2026-12-24T16:31:00Z"))), true);
});

test("include the first millisecond of a slot, exclude the first millisecond of the next", () => {
  const p = fixture();
  for (const invalid of [undefined, null, NaN, "now", Infinity, -Infinity, start - 1, start + 2 * STEP]) {
    assert.equal(decision(p, "Pothole", invalid), "x");
  }
  assert.equal(decision(p, "Pothole", start), "f7-4");
  assert.equal(decision(p, "Pothole", start + STEP - 1), "f7-4");
  assert.equal(decision(p, "Pothole", start + STEP), "f1-9");
  assert.equal(decision(p, "Pothole", start + 2 * STEP - 1), "f1-9");
});

test("Boston time changes do not create missing or duplicate slots", () => {
  for (const stamp of ["2026-03-08T06:55:00Z", "2026-11-01T05:55:00Z"]) {
    const instant = Date.parse(stamp);
    const p = fixture(2, instant);
    assert.equal(decision(p, "Needle Pickup", instant), "h0");
    assert.equal(decision(p, "Needle Pickup", instant + STEP), "d1");
  }
  assert.match(bostonTime("2026-11-01T05:30:00Z"), /1:30.*EDT/);
  assert.match(bostonTime("2026-11-01T06:30:00Z"), /1:30.*EST/);
  assert.match(bostonTime("2026-03-08T07:00:00Z"), /3:00.*EDT/);
  assert.match(bostonTime("2026-03-08T07:00:42Z"), /3:00:42.*EDT/);
});

test("both preserved and restamped HTTP dates are usable without applying Age twice", () => {
  const header = new Date(start).toUTCString();
  assert.equal(originTime(null, null, start), start);
  assert.equal(originTime(header, "120", start + 120000), start + 120000);
  assert.equal(originTime(header, "120", start), start);
  assert.equal(originTime(header, "600", start), start);
  assert.equal(originTime(new Date(start - 600000).toUTCString(), "600", start), start);
  assert.equal(originTime(header, null, start + 500), start);
  assert.ok(Number.isNaN(originTime(header, null, start - 1000)));
  assert.ok(Number.isNaN(originTime(header, "0", start + 45000)));
  assert.ok(Number.isNaN(originTime(header, "129600", start)));
  for (const [d, age, wall] of [
    [header, "1.5", start], ["invalid", null, start], [null, "30", start], [header, "-1", start],
    [header, "0", start + STEP + 1], [header, "0", start - STEP - 1], [header, null, NaN],
    [header, "12x", start], [header.replace("Fri", "Thu"), null, start]
  ]) {
    assert.equal(Number.isNaN(originTime(d, age, wall)), true);
  }
});

test("choosing again restores all options and editing filters without guessing an omitted category", () => {
  for (const item of labels) { assert.equal(issueChoices(item, item).length, labels.length); }
  assert.deepEqual(issueChoices("streetlight", ""), ["Street Light Outage"]);
  assert.deepEqual(issueChoices("garbage pickup", ""), ["Missed Waste Pick-up"]);
  assert.deepEqual(issueChoices("hole in road", ""), ["Pothole"]);
  assert.deepEqual(issueChoices("no-such-issue", ""), []);
});

test("this page works under a project subpath, without a form, user-specific request or third-party asset", () => {
  assert.match(html, /<script src="\.\/beta\.js" defer><\/script>/);
  assert.match(html, /href="\.\/beta\.css"/);
  assert.doesNotMatch(html, /<(form|iframe|style)\b|\s(on\w+|style|action)=|(?:src|href)="\/|<input[^>]+name=/i);
  assert.match(html, /<a id="official-tracker"[^>]*href="https:\/\/311\.boston\.gov\/"/);
  assert.match(html, /<meta name="referrer" content="no-referrer">/);
  assert.doesNotMatch(script, /localStorage|sessionStorage|document\.cookie|sendBeacon|XMLHttpRequest|innerHTML|insertAdjacentHTML|serviceWorker|\/api\/|location\.search/);
  assert.equal((script.match(/\bfetch\(/g) || []).length, 1);
  assert.doesNotMatch(css, /@import|url\(/);
  const ids = Array.from(html.matchAll(/\bid="([^"]+)"/g), match => match[1]);
  assert.equal(new Set(ids).size, ids.length);
  assert.equal((html.match(/<input\b/g) || []).length, 1);
});

// A deliberately small DOM for actual event handlers, with a fake local clock.
// No browser, timers outside this harness, or real transport are available.
class Element {
  constructor(tag) {
    this.tag = tag;
    this.hidden = false;
    this.children = [];
    this.value = "";
    this.attrs = {};
    this.listeners = {};
    const classes = new Set();
    this.classList = {
      add: name => classes.add(name), remove: name => classes.delete(name),
      toggle: (name, flag) => flag ? classes.add(name) : classes.delete(name)
    };
  }
  setAttribute(key, value) { this.attrs[key] = value; }
  removeAttribute(key) { delete this.attrs[key]; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) {
    this.children = [...children];
    if (this.record) { this.record(this.textContent); }
  }
  get firstElementChild() { return this.children[0]; }
  set textContent(value) { this.children = value ? [value] : []; }
  get textContent() { return this.children.map(x => typeof x === "string" ? x : x.textContent).join(""); }
  addEventListener(type, listener) { this.listeners[type] = listener; }
  fire(type, init) { return this.listeners[type]?.({preventDefault() {}, ...init}); }
  focus() {
    this.focused = true;
    if (this.ownerDocument) { this.ownerDocument.activeElement = this; }
    this.fire("focus");
  }
  select() { this.selected = true; }
  contains(item) { return this === item || this.children.includes(item); }
  scrollIntoView() {}
}

function page(current = start, hash = "#planning") {
  const nodes = new Map();
  for (const [, tag, id, attrs] of html.matchAll(/<([\w-]+)[^>]*?\sid="([^"]+)"([^>]*)>/g)) {
    const el = new Element(tag);
    el.id = id;
    el.hidden = attrs.includes("hidden");
    nodes.set(id, el);
  }
  function get(id) { return nodes.get(id); }
  get("issue-toggle").append(new Element("span"));
  const document = new Element("document"), window = new Element("window");
  const paints = [];
  for (const item of nodes.values()) { item.ownerDocument = document; }
  get("planning-result").record = value => paints.push(value);
  document.getElementById = get;
  document.createElement = tag => Object.assign(new Element(tag), {ownerDocument: document});
  document.createElementNS = (_, tag) => new Element(tag);
  window.location = {hash};
  const calls = [], queue = [], timers = new Map();
  let monotonic = 0, timer = 0;
  const clock = class extends Date { static now() { return current; } };
  window.setTimeout = (cb, wait) => { timers.set(++timer, {cb, at: monotonic + wait}); return timer; };
  window.clearTimeout = id => timers.delete(id);
  function advance(ms, runTimers = true) {
    current += ms;
    monotonic += ms;
    if (!runTimers) { return; }
    for (const [id, job] of Array.from(timers)) {
      if (job.at <= monotonic && timers.delete(id)) { job.cb(); }
    }
  }
  function fetch(path, options) {
    calls.push({path, options});
    return new Promise(resolve => queue.push(resolve));
  }
  async function headersOnly(payload = fixture(), date = new Date(current).toUTCString(), age = null, status = 200) {
    const headers = {get: name => ({Date: date, Age: age})[name] ?? null};
    assert.ok(queue.length);
    let finish;
    const body = new Promise(resolve => { finish = resolve; });
    queue.shift()({status, headers, text: () => body});
    await new Promise(resolve => setImmediate(resolve));
    return async () => {
      finish(JSON.stringify(payload));
      await new Promise(resolve => setImmediate(resolve));
    };
  }
  async function reply(...args) {
    const finish = await headersOnly(...args);
    await finish();
  }
  vm.runInNewContext(script, {window, document, performance: {now: () => monotonic}, Date: clock, fetch, AbortController});
  const input = get("service-input"), list = get("service-list");
  function type(value) { input.value = value; input.fire("input"); }
  function key(key) { input.fire("keydown", {key}); }
  function choose(name) { type(name); key("Enter"); }
  function visibility(hidden) { document.hidden = hidden; document.fire("visibilitychange"); }
  return {get, input, list, calls, reply, headersOnly, window, advance, key, type, choose, visibility,
    focused: () => document.activeElement, paints,
    answer: () => get("planning-result").textContent, message: () => get("availability").textContent};
}

test("keyboard browsing, swapping, editing, clearing and escaping never send choices", async () => {
  const p = page();
  await p.reply();
  assert.equal(p.get("common-list").children.length, 4);
  p.input.focus();
  assert.equal(p.list.hidden, true, "focus alone cannot cover the rest of the page");
  p.key("ArrowDown");
  assert.equal(p.list.hidden, false);
  assert.equal(p.input.attrs["aria-activedescendant"], "issue-0");
  p.key("End");
  assert.equal(p.input.attrs["aria-activedescendant"], "issue-" + (labels.length - 1));
  p.key("Home");
  p.key("Escape");
  assert.equal(p.input.attrs["aria-expanded"], "false");
  p.choose("Pothole");
  assert.match(p.answer(), /About 4 in 10.*within a week/);
  assert.match(p.answer(), /Boston time/);
  assert.match(p.answer(), /new filings/);
  const article = p.get("planning-result").firstElementChild;
  assert.equal(article.focused, true);
  assert.equal(article.attrs["aria-describedby"], "answer-context");
  assert.equal(article.attrs["aria-labelledby"], "answer-subject answer-title");
  p.input.fire("click");
  assert.ok(p.input.selected);
  assert.equal(p.list.children.length, labels.length);
  p.list.children.find(el => el.textContent === "Needle Pickup").fire("click");
  assert.match(p.answer(), /Under an hour/);
  assert.match(p.answer(), /an hour or more/);
  p.type("missed waste");
  assert.equal(p.answer(), "", "no answer from another issue remains on an edit");
  assert.match(p.get("service-feedback").textContent, /^1 issue type\./);
  p.key("Enter");
  assert.equal(p.input.value, "Missed Waste Pick-up");
  p.get("issue-toggle").fire("click");
  assert.equal(p.answer(), "");
  assert.equal(p.input.value, "");
  assert.equal(p.list.children.length, labels.length);
  p.choose("Illegal Graffiti");
  assert.match(p.answer(), /missed their last accuracy check/);
  assert.doesNotMatch(p.answer(), /About |Under an hour/);
  p.choose("Unlisted");
  assert.equal(p.answer(), "");
  assert.equal(p.calls.length, 1);
  assert.equal(p.calls[0].path, "./decisions.json");
  for (const [key, expected] of Object.entries({cache: "no-store", credentials: "omit", redirect: "error",
    mode: "same-origin", referrerPolicy: "no-referrer"})) {
    assert.equal(p.calls[0].options[key], expected);
  }
  assert.equal(p.calls[0].options.body, undefined);
});

test("time-bound answers update across a slot then vanish on expiry", async () => {
  const p = page();
  await p.reply();
  p.choose("Pothole");
  p.advance(STEP - 1);
  assert.match(p.answer(), /About 4 in 10/);
  p.advance(1);
  assert.match(p.answer(), /About 9 in 10/);
  p.advance(STEP);
  assert.equal(p.answer(), "");
  assert.match(p.message(), /expired/);
  assert.equal(p.get("official-filing").hidden, false);
  assert.equal(p.calls.length, 2);
  await p.reply(fixture(2, start + STEP * 2));
  assert.match(p.answer(), /About 4 in 10/);
});

test("the filing answer leads with time, keeps the exact frequency in details and never gives a number for a hold", async () => {
  const p = page();
  await p.reply();
  p.choose("Pothole");
  const result = () => p.get("planning-result").firstElementChild;
  const [subject, title, context, more] = result().children;
  assert.equal(subject.textContent, "Pothole");
  assert.equal(title.textContent, "Unlikely to close within a week of filing");
  assert.doesNotMatch(context.textContent, /in 10/);
  assert.equal(more.tag, "details");
  assert.equal(more.firstElementChild.tag, "summary");
  assert.equal(more.children[1].textContent, words("f7-4"));
  p.advance(STEP);
  assert.equal(result().children[1].textContent, "Likely to close within a day of filing");
  assert.equal(result().children[3].children[1].textContent, words("f1-9"));
  p.choose("Illegal Graffiti");
  assert.equal(result().children.length, 3);
  assert.doesNotMatch(p.answer(), /in 10|chance of closure|likely to close/i);
  p.choose("Needle Pickup");
  assert.equal(result().children[1].textContent, "About a day");
  assert.match(result().children[2].textContent, /about half/);
});

test("neither an early server clock nor a late client clock can extend the allowed window", async () => {
  const p = page(start + 500);
  await p.reply();
  p.choose("Pothole");
  assert.match(p.answer(), /About 4 in 10/);
  p.advance(STEP * 2 - 500);
  assert.equal(p.answer(), "");
  assert.match(p.message(), /expired/);
  const early = page(start - 1);
  await early.reply(fixture(), new Date(start).toUTCString());
  early.choose("Pothole");
  assert.equal(early.answer(), "");
});

test("a periodic file check also removes stale answers if the replacement cannot be verified", async () => {
  const p = page();
  await p.reply(fixture(8));
  p.choose("Pothole");
  p.advance(3 * STEP);
  assert.equal(p.calls.length, 2);
  await p.reply({schema: 1});
  assert.equal(p.answer(), "");
  assert.equal(p.get("retry").hidden, false);
  p.get("retry").fire("click");
  await p.reply(fixture(8));
  assert.match(p.answer(), /About 9 in 10/);
});

test("direct report, help and unknown bookmarks render a panel without waking the filing reader", async () => {
  for (const fragment of ["", "#reported", "#about", "#unknown"]) {
    const p = page(start, fragment);
    assert.equal(p.get("reported").hidden, false);
    assert.equal(p.get("planning").hidden, true);
    assert.equal(p.get("mode-reported").attrs["aria-current"], "page");
    if (fragment === "#about") { assert.equal(p.get("about").open, true); }
    p.visibility(true);
    p.visibility(false);
    p.window.fire("focus");
    p.advance(4 * STEP);
    assert.equal(p.calls.length, 0);
    p.window.location.hash = "#planning";
    p.window.fire("hashchange");
    assert.equal(p.calls.length, 1);
    assert.equal(p.calls[0].path, "./decisions.json");
    await p.reply(fixture(12));
    p.choose("Pothole");
    assert.ok(p.answer());
    assert.equal(p.calls.length, 1);
    p.window.location.hash = "#reported";
    p.window.fire("hashchange");
    p.advance(4 * STEP);
    assert.equal(p.calls.length, 1);
    assert.equal(p.answer(), "");
  }
});

test("leaving the filing view cancels a pending body and restarting cannot revive it", async () => {
  const p = page();
  const late = await p.headersOnly();
  p.window.location.hash = "#reported";
  p.window.fire("hashchange");
  assert.equal(p.calls[0].options.signal.aborted, true);
  p.window.location.hash = "#planning";
  p.window.fire("hashchange");
  assert.equal(p.calls.length, 2);
  await p.reply({});
  await late();
  p.choose("Pothole");
  assert.equal(p.answer(), "");
  assert.equal(p.get("retry").hidden, false);
});

test("Other remains an explicit City category with a broad-group warning, never a search fallback",async()=>{
  const p=page();
  await p.reply();
  p.type("not an issue in the directory");
  assert.equal(p.list.children.length,0);
  assert.equal(p.answer(),"");
  p.type("Other");
  assert.match(p.list.children[0].textContent,/City catch-all/);
  p.key("Enter");
  assert.match(p.answer(),/Boston uses Other/);
  assert.equal(p.calls.length,1);
  p.choose("Pothole");
  assert.doesNotMatch(p.answer(),/Boston uses Other/);
});

test("following in-page guidance never embeds an issue in navigation or triggers a fetch", async () => {
  const p = page();
  await p.reply();
  p.choose("Pothole");
  p.window.location.hash = "#about";
  p.window.fire("hashchange");
  assert.equal(p.get("about").open, true);
  p.window.location.hash = "#reported";
  p.window.fire("hashchange");
  assert.equal(p.answer(), "");
  assert.equal(p.input.value, "");
  assert.equal(p.get("mode-reported").attrs["aria-current"], "page");
  assert.equal(p.calls.length, 1);
});

test("an old response cannot reappear on a hidden page or a browser history restore", async () => {
  const p = page();
  p.choose("Pothole");
  p.visibility(true);
  assert.ok(p.calls[0].options.signal.aborted);
  p.visibility(false);
  await p.reply(); // stale first request, after a newer request has already started
  assert.equal(p.answer(), "");
  await p.reply();
  assert.match(p.answer(), /About 4 in 10/);
  p.visibility(true);
  assert.equal(p.answer(), "");
  p.visibility(false);
  p.advance(2 * STEP);
  await p.reply();
  assert.equal(p.answer(), "");
  p.window.fire("pagehide");
  p.window.fire("pageshow", {persisted: true});
  assert.equal(p.input.value, "");
  assert.equal(p.answer(), "");
  await p.reply();
  assert.equal(p.answer(), "");
});

test("a malformed payload, bad origin clock, transport error or early load leaves the official links usable", async () => {
  const valid = fixture();
  for (const setup of [
    p => p.reply({}), p => p.reply(valid, "bad clock"),
    p => p.reply(valid, new Date(start).toUTCString(), "bad"), p => p.reply(valid, null, null, 503),
    p => p.reply(fixture(2, start + STEP))
  ]) {
    const p = page();
    await setup(p);
    p.choose("Pothole");
    assert.equal(p.answer(), "");
    assert.match(p.message(), /Boston 311/);
    assert.equal(p.get("retry").hidden, false);
    p.window.location.hash = "#reported";
    p.window.fire("hashchange");
    assert.equal(p.get("reported").hidden, false);
    assert.equal(p.get("official-tracker").hidden, false);
    assert.equal(p.calls.length, 1);
  }
});

test("a pending refresh cannot delay expiry, even if its headers arrive first", async () => {
  // The next sync will start two seconds before the last slot ends.
  const p = page(start + STEP - 2000), board = fixture(4);
  await p.reply(board);
  p.choose("Pothole");
  p.advance(3 * STEP);
  assert.equal(p.calls.length, 2);
  const finish = await p.headersOnly(board);
  p.advance(1999);
  assert.match(p.answer(), /About 9 in 10/);
  p.advance(1);
  assert.equal(p.answer(), "");
  assert.match(p.message(), /expired/);
  assert.equal(p.focused(), p.get("availability"));
  p.paints.length = 0;
  await finish();
  assert.equal(p.answer(), "");
  assert.ok(p.paints.every(value => value === ""), "no stale paint during delivery");
  assert.equal(p.get("retry").hidden, false);
});

test("a replacement delivered after timeout cannot undo a successful retry", async () => {
  const p = page();
  p.choose("Pothole");
  const finishOld = await p.headersOnly();
  p.advance(12000);
  assert.ok(p.calls[0].options.signal.aborted);
  assert.equal(p.get("retry").hidden, false);
  p.get("retry").focus();
  p.get("retry").fire("click");
  assert.equal(p.focused(), p.get("availability"));
  const fresh = fixture();
  fresh.services.Pothole.fill("x");
  await p.reply(fresh);
  assert.match(p.answer(), /reliable estimate/);
  assert.equal(p.focused(), p.get("planning-result").firstElementChild);
  p.paints.length = 0;
  await finishOld();
  assert.deepEqual(p.paints, []);
  assert.match(p.answer(), /reliable estimate/);
});

test("an overdue body cannot win the event loop race against a delayed timeout", async () => {
  const p = page();
  p.choose("Pothole");
  const stale = await p.headersOnly();
  p.advance(12500, false);
  await stale();
  assert.equal(p.answer(), "");
  assert.ok(p.paints.every(value => value === ""));
  assert.equal(p.get("retry").hidden, false);
});

function dropSlots(previous, elapsed, shorten = 0) {
  const services = Object.fromEntries(Object.entries(previous.services).map(([name, row]) =>
    [name, row.slice(elapsed, row.length - shorten)]));
  return {...previous, services, start_utc: iso(Date.parse(previous.start_utc) + elapsed * STEP),
    end_utc: iso(Date.parse(previous.end_utc) - shorten * STEP)};
}

test("an older cached file cannot reopen a withdrawn estimate after tab suspension", async () => {
  for (const earlier of [
    fixture(6, start, start - 2 * STEP),
    fixture(5, start + STEP, start - 2 * STEP),
    fixture(6, start, start)
  ]) {
    const p = page(start + STEP);
    await p.reply(earlier);
    p.choose("Pothole");
    assert.match(p.answer(), /About/);
    const current = earlier.source_utc === iso(start) ? dropSlots(earlier, 1) : fixture(5, start + STEP, start);
    current.services.Pothole.fill("x");
    p.visibility(true);
    p.visibility(false);
    await p.reply(current);
    assert.match(p.answer(), /reliable estimate/);
    p.visibility(true);
    p.visibility(false);
    p.paints.length = 0;
    await p.reply(earlier);
    assert.ok(p.paints.every(value => value === ""), "an older release was drawn");
    assert.equal(p.answer(), "");
    assert.equal(p.get("retry").hidden, false);
    p.get("retry").fire("click");
    await p.reply(current);
    assert.match(p.answer(), /reliable estimate/);
  }
});

test("dropping elapsed slots preserves the absolute answer, cutoff and shortened expiry", async () => {
  const p = page(start + 2 * STEP - 1000), original = fixture(6);
  original.services.Pothole[2] = "f3-5";
  await p.reply(original);
  p.choose("Pothole");
  p.advance(999);
  assert.match(p.answer(), /About 9 in 10/);
  p.advance(1);
  const answer = p.answer();
  assert.match(answer, /About half.*3 days/);
  const next = dropSlots(original, 2, 1);
  next.services.Pothole[1] = "x";
  p.visibility(true);
  p.visibility(false);
  await p.reply(next);
  assert.equal(p.answer(), answer);
  p.advance(STEP);
  assert.match(p.answer(), /reliable estimate/);
  p.advance(2 * STEP - 1);
  assert.match(p.answer(), /About 9 in 10/);
  p.advance(1);
  assert.equal(p.answer(), "");
  assert.match(p.message(), /expired/);
});

test("a later start from the same source cannot revive a hold, replace a future answer or extend time", async () => {
  for (const [reason, change] of [
    ["withdrawn answer", b => { b.services.Pothole[0] = "f7-5"; }],
    ["another service", b => { b.services["Litter & Debris"][2] = "f1-3"; }],
    ["longer end", b => {
      b.end_utc = iso(Date.parse(b.end_utc) + STEP);
      for (const row of Object.values(b.services)) { row.push("x"); }
    }]
  ]) {
    const p = page(start + 2 * STEP), original = fixture(6);
    original.services.Pothole[2] = "x";
    await p.reply(original);
    p.choose("Pothole");
    assert.match(p.answer(), /reliable estimate/);
    const next = dropSlots(original, 2);
    change(next);
    assert.ok(validate(next), reason);
    p.visibility(true);
    p.visibility(false);
    p.paints.length = 0;
    await p.reply(next);
    assert.equal(p.answer(), "", reason);
    assert.ok(p.paints.every(value => value === ""), reason);
    p.get("retry").fire("click");
    await p.reply(dropSlots(original, 2));
    assert.equal(p.answer(), "", "a conflict must persist for the same source");
    p.get("retry").fire("click");
    await p.reply(fixture(4, start + 2 * STEP, start));
    assert.match(p.answer(), /About 4 in 10/);
  }
});

test("conflicting releases at the same time require a genuinely newer resolution", async () => {
  const p = page(start + STEP), original = fixture(5);
  original.services.Pothole.fill("x");
  await p.reply(original);
  p.choose("Pothole");
  p.visibility(true);
  p.visibility(false);
  await p.reply(fixture(5));
  assert.equal(p.answer(), "");
  p.get("retry").fire("click");
  await p.reply(original);
  assert.equal(p.answer(), "", "switching back to the first conflicting file must not reinstate it");
  p.get("retry").fire("click");
  await p.reply(dropSlots(original, 1));
  assert.equal(p.answer(), "", "moving the start cannot erase a conflict with the same source");
  p.get("retry").fire("click");
  await p.reply(fixture(4, start + STEP));
  assert.match(p.answer(), /About 4 in 10/);
});

test("preserved and rewritten Date headers produce the same filing answer for an aged cache", async () => {
  const local = start + STEP - 5000;
  for (const date of [local, local - 120000, local - 600000]) {
    const p = page(local);
    await p.reply(fixture(), new Date(date).toUTCString(), date === local - 600000 ? "600" : "120");
    p.choose("Pothole");
    assert.match(p.answer(), /About 4 in 10/);
    p.advance(5000);
    assert.match(p.answer(), /About 9 in 10/);
  }
});

test("no slot is claimed while two plausible clocks straddle a boundary", async () => {
  const local = start + STEP - 2000;
  const p = page(local);
  await p.reply(fixture(), new Date(local).toUTCString(), "3");
  p.choose("Pothole");
  assert.equal(p.answer(), "");
  assert.match(p.message(), /filing time/);
  assert.equal(p.get("retry").hidden, true);
  p.advance(1999);
  assert.equal(p.answer(), "");
  p.advance(1);
  assert.match(p.answer(), /About 9 in 10/);
  assert.equal(p.calls.length, 1);
  // A valid early header also cannot keep a number visible past expiration.
  p.input.focus();
  p.advance(STEP - 3000);
  assert.equal(p.answer(), "");
  assert.equal(p.focused(), p.input);
});
