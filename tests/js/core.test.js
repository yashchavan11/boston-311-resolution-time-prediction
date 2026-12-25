/* Tests for the page's logic (b311/serving/static/core.js). Run with:  node --test tests/js

   Only named invented examples are available. The answer on the screen
   always belongs to the question on the screen, under every ordering of slow answers, retries,
   repeated submissions, changed inputs and moves between the two halves of the product.

   The service is replaced by a stand-in whose answers arrive when the test says so, and time is
   a counter the test moves forward, so every ordering can be forced. */
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const core = require(path.join(__dirname, "..", "..", "b311", "serving", "static", "core.js"));
test("a static site needs the matching interface and a coherent mode", () => {
  const mode = {lookup: "off", open_requests: "off", open_requests_validated: null};
  const ordinary = {resident_interface: "filing-1", synthetic: false, data_origin: "city", features: mode, model_version: "release",
                    services: [{name:"Pothole",status:"supported"}], neighborhoods: [], common_services: ["Pothole"]};
  const demo = {...ordinary, synthetic: true, data_origin: "example", model_version: "invented-city",
                features: {lookup: "synthetic", open_requests: "counted", open_requests_validated: false}};
  for (const data of [ordinary, {...ordinary, data_origin:"example"}, demo, {...demo, features: mode}]) {
    assert.equal(core.validCatalog(data), true);
  }
  for (const data of [null, {}, {...ordinary, resident_interface: undefined}, {...ordinary, synthetic: "false"},
                      {...ordinary, data_origin: undefined}, {...demo, data_origin:"city"},
                      {...ordinary, features: demo.features}, {...demo, model_version: "release"},
                      {...demo, features: {...demo.features, open_requests_validated: true}},
                      {...ordinary, services: [null]}, {...ordinary, services: [ordinary.services[0], ordinary.services[0]]},
                      {...ordinary, neighborhoods: [""]}, {...ordinary, common_services: ["Held"]}]) {
    assert.equal(core.validCatalog(data), false);
  }
});

test("the browser only sends a named example and a question id", () => {
  const request = core.requestFor({ kind: "lookup", sample: "pothole", reference: "private" }, "id-test-a");
  assert.equal(request.method, "POST");
  assert.equal(request.path, "/lookups");
  assert.deepEqual(request.body, { sample: "pothole", request_id: "id-test-a" });
});

test("an unlisted input never becomes a reference lookup", () => {
  for (const value of ["", "123", "pending?x=1", "a.b", "new service", "x".repeat(33), "A", null, false, {}]) {
    assert.equal(core.validExample(value), false);
    assert.throws(() => core.requestFor({kind: "lookup", sample: value}, "id-test-b"));
  }
  assert.equal(core.validExample("just-filed"), true);
});

test("an example cannot be answered with a non-preview response", () => {
  const request = {kind: "lookup", sample: "just-filed"};
  const body = {request_id: "right-id", answer: {}};
  assert.equal(core.answerBelongs(request, "right-id", {status: 200, body}), false);
  assert.equal(core.answerBelongs(request, "right-id", {status: 200, body: {...body, synthetic: true}}), true);
});

test("service and date fields are encoded separately", () => {
  const described = core.requestFor({ kind: "described", service: "Litter & Debris", reportedOn: "2026-12-14" }, "id-examples");
  assert.equal(described.path, "/open-requests?service=Litter%20%26%20Debris&reported_on=2026-12-14&request_id=id-examples");
  const timed = { kind: "described", service: "Pothole", reportedOn: "2026-12-14", reportedAt: "08:30" };
  assert.equal(core.requestFor(timed, "id-examples").path, "/open-requests?service=Pothole&reported_on=2026-12-14&reported_at=08%3A30&request_id=id-examples");
  assert.ok(!core.sameQuestion(timed, { ...timed, reportedAt: "" }) && core.sameQuestion({ ...timed, reportedAt: undefined }, { ...timed, reportedAt: "" }), "another time is another question");
  const fresh = core.requestFor({ kind: "new", service: "Pothole", neighborhood: "South Boston" }, "x");
  assert.equal(fresh.path, "/predictions?service=Pothole&neighborhood=South%20Boston");
  assert.equal(core.requestFor({ kind: "new", service: "Pothole", neighborhood: "" }, "x").path, "/predictions?service=Pothole");
});

// ---- the stand-in service and clock ------------------------------------------------------------

function world() {
  const state = { now: 0, timers: [], nextTimer: 1, calls: [], ids: 0 };
  const transport = (request, signal) => new Promise((resolve, reject) => {
    const call = { request, signal, resolve, reject, aborted: false };
    if (signal) { signal.addEventListener("abort", () => { call.aborted = true; reject({ name: "AbortError" }); }); }
    state.calls.push(call);
  });
  const asker = core.createAsker({
    transport,
    setTimeout: (fn, ms) => { const id = state.nextTimer++; state.timers.push({ id, at: state.now + ms, fn }); return id; },
    clearTimeout: (id) => { state.timers = state.timers.filter((timer) => timer.id !== id); },
    now: () => state.now,
    newId: () => "request-id-" + (++state.ids),
    attemptMs: 15000, patienceMs: 100000, isOffline: () => state.offline === true,
  });
  const shown = [];           // everything the page would have drawn, in order
  const handlers = (label) => ({
    onWaiting: (info) => shown.push(["waiting", label, info.waking]),
    onReply: (reply, question) => shown.push(["answer", label, reply.status, question]),
    onFailed: (problem) => shown.push(["failed", label, problem.kind]),
  });
  const advance = async (ms) => {
    const end = state.now + ms;
    for (;;) {
      await settle();
      const due = state.timers.filter((timer) => timer.at <= end).sort((a, b) => a.at - b.at)[0];
      if (!due) { break; }
      state.timers = state.timers.filter((timer) => timer.id !== due.id);
      state.now = due.at;
      due.fn();
    }
    state.now = end;
    await settle();
  };
  return { state, asker, shown, handlers, advance };
}
const settle = () => new Promise((resolve) => setImmediate(resolve));
const answers = (shown) => shown.filter((entry) => entry[0] === "answer").map((entry) => entry[1]);

const pothole = { kind: "new", service: "Pothole", neighborhood: "" };
const streetLight = { kind: "new", service: "Street Light Outage", neighborhood: "" };
const okFor = (question, id) => {
  if (question.kind === "new") { return { status: 200, body: { request: { service: question.service, neighborhood: question.neighborhood || null }, answer: { headline: "About 5 days" } } }; }
  if (question.kind === "described") { return { status: 200, body: { synthetic: true, request_id: id, request: { issue: question.service, reported_on: question.reportedOn }, answer: {} } }; }
  return { status: 200, body: { synthetic: true, request_id: id, result: "found", answer: {} } };
};

// ---- the promise -------------------------------------------------------------------------------

test("a slow answer to an earlier question is never shown after a newer question was asked", async () => {
  const { state, asker, shown, handlers } = world();
  asker.ask(pothole, handlers("pothole"));
  asker.ask(streetLight, handlers("street light"));
  const [first, second] = state.calls;
  assert.equal(first.aborted, true, "the earlier request is stopped, not left running");
  second.resolve(okFor(streetLight));
  await settle();
  first.resolve(okFor(pothole));                    // the late answer still arrives, as it can on a slow connection
  await settle();
  assert.deepEqual(answers(shown), ["street light"]);
});

test("answers that arrive in the opposite order are sorted out the same way", async () => {
  const { state, asker, shown, handlers } = world();
  asker.ask(pothole, handlers("pothole"));
  asker.ask(streetLight, handlers("street light"));
  state.calls[0].resolve(okFor(pothole));           // the old one first
  await settle();
  assert.deepEqual(answers(shown), [], "nothing is drawn for the question that was replaced");
  state.calls[1].resolve(okFor(streetLight));
  await settle();
  assert.deepEqual(answers(shown), ["street light"]);
});

test("changing the form without asking again drops the answer that is on its way", async () => {
  const { state, asker, shown, handlers } = world();
  asker.ask(pothole, handlers("pothole"));
  asker.cancel();                                   // what the page does the moment an input changes
  state.calls[0].resolve(okFor(pothole));
  await settle();
  assert.deepEqual(answers(shown), []);
  assert.equal(state.calls[0].aborted, true);
  assert.equal(asker.busy(), false);
});

test("moving to the other half of the product drops the answer too, including one for a request number", async () => {
  const { state, asker, shown, handlers } = world();
  const lookup = { kind: "lookup", sample: "pothole" };
  asker.ask(lookup, handlers("lookup"));
  asker.cancel();                                   // the resident tapped "I'm about to report it"
  asker.ask(pothole, handlers("pothole"));
  state.calls[0].resolve(okFor(lookup, "request-id-1"));
  state.calls[1].resolve(okFor(pothole));
  await settle();
  assert.deepEqual(answers(shown), ["pothole"]);
});

test("a second request number replaces the first, whichever answer comes back first", async () => {
  const { state, asker, shown, handlers } = world();
  const one = { kind: "lookup", sample: "pothole" }, two = { kind: "lookup", sample: "delayed" };
  asker.ask(one, handlers("one"));
  asker.ask(two, handlers("two"));
  state.calls[1].resolve(okFor(two, "request-id-2"));
  state.calls[0].resolve(okFor(one, "request-id-1"));
  await settle();
  assert.deepEqual(answers(shown), ["two"]);
});

test("pressing the button again for the same question sends nothing new", async () => {
  const { state, asker, shown, handlers } = world();
  asker.ask(pothole, handlers("first press"));
  asker.ask({ kind: "new", service: "Pothole", neighborhood: "" }, handlers("second press"));
  asker.ask({ kind: "new", service: "Pothole" }, handlers("third press"));
  assert.equal(state.calls.length, 1);
  state.calls[0].resolve(okFor(pothole));
  await settle();
  assert.deepEqual(answers(shown), ["first press"]);
  asker.ask(pothole, handlers("asked again later"));
  assert.equal(state.calls.length, 2, "once answered, asking again is a new question");
});

test("a change of neighborhood is a different question", async () => {
  const { state, asker, shown, handlers } = world();
  const unselected = pothole, dorchester = { kind: "new", service: "Pothole", neighborhood: "Dorchester" };
  asker.ask(unselected, handlers("unselected"));
  asker.ask(dorchester, handlers("dorchester"));
  assert.equal(state.calls.length, 2);
  state.calls[0].resolve(okFor(unselected));
  state.calls[1].resolve(okFor(dorchester));
  await settle();
  assert.deepEqual(answers(shown), ["dorchester"]);
});

test("an answer for something else than what was asked is refused, not drawn", async () => {
  const { state, asker, shown, handlers } = world();
  asker.ask(pothole, handlers("pothole"));
  state.calls[0].resolve(okFor(streetLight));       // as if something between the page and the service mixed two answers up
  await settle();
  assert.deepEqual(shown.filter((entry) => entry[0] !== "waiting"), [["failed", "pothole", "mismatch"]]);

  const second = world();
  second.asker.ask({ kind: "lookup", sample: "pothole" }, second.handlers("lookup"));
  second.state.calls[0].resolve({ status: 200, body: { request_id: "somebody-elses-id", result: "found", answer: {} } });
  await settle();
  assert.deepEqual(second.shown.filter((entry) => entry[0] !== "waiting"), [["failed", "lookup", "mismatch"]]);

  const third = world();
  const described = { kind: "described", service: "Pothole", reportedOn: "2026-12-14" };
  third.asker.ask(described, third.handlers("described"));
  third.state.calls[0].resolve({ status: 200, body: { request_id: "request-id-1", request: { issue: "Pothole", reported_on: "2026-12-13" }, answer: {} } });
  await settle();
  assert.deepEqual(third.shown.filter((entry) => entry[0] !== "waiting"), [["failed", "described", "mismatch"]]);
});

test("a refusal by the service is handed on as it is", async () => {
  const { state, asker, shown, handlers } = world();
  asker.ask({ kind: "lookup", sample: "pothole" }, handlers("lookup"));
  state.calls[0].resolve({ status: 429, body: { error: { code: "rate_limited" } }, retryAfter: "20" });
  await settle();
  assert.deepEqual(shown.filter((entry) => entry[0] === "answer").map((entry) => entry[2]), [429]);
});

// ---- waiting for a sleeping service, and retries ------------------------------------------------

test("while the service wakes up the page keeps asking, and shows the answer when it comes", async () => {
  const { state, asker, shown, handlers, advance } = world();
  asker.ask(pothole, handlers("pothole"));
  state.calls[0].resolve({ status: 503, body: { error: { code: "not_ready" } } });
  await advance(3000);
  assert.equal(state.calls.length, 2, "it asked again after a pause");
  state.calls[1].reject({ kind: "not-json", status: 200 });            // the host's own waiting page
  await advance(4000);
  assert.equal(state.calls.length, 3);
  state.calls[2].resolve(okFor(pothole));
  await settle();
  assert.deepEqual(answers(shown), ["pothole"]);
  assert.ok(shown.some((entry) => entry[0] === "waiting" && entry[2] === true), "the page was told it is waiting for the service to wake");
});

test("a retry never outlives its question", async () => {
  const { state, asker, shown, handlers, advance } = world();
  asker.ask(pothole, handlers("pothole"));
  state.calls[0].resolve({ status: 502, body: null });
  await settle();
  assert.equal(state.timers.length, 1, "a retry is waiting");
  asker.ask(streetLight, handlers("street light"));                     // the resident picks something else meanwhile
  await advance(20000);
  const asked = state.calls.map((call) => call.request.path);
  assert.deepEqual(asked, ["/predictions?service=Pothole", "/predictions?service=Street%20Light%20Outage", "/predictions?service=Street%20Light%20Outage"],
                   "the pothole question is never sent again. The second question's own request ran out of time and was sent again");
  state.calls[2].resolve(okFor(streetLight));
  await settle();
  assert.deepEqual(answers(shown), ["street light"]);
});

test("a request that takes too long is stopped and tried again, and its late answer is ignored", async () => {
  const { state, asker, shown, handlers, advance } = world();
  asker.ask(pothole, handlers("pothole"));
  await advance(15000);
  assert.equal(state.calls[0].aborted, true);
  await advance(3000);
  assert.equal(state.calls.length, 2);
  state.calls[0].resolve(okFor(pothole));            // too late: this attempt was given up
  await settle();
  assert.deepEqual(answers(shown), []);
  state.calls[1].resolve(okFor(pothole));
  await settle();
  assert.deepEqual(answers(shown), ["pothole"]);
});

test("the waiting has an end, and the page is told once", async () => {
  const { state, asker, shown, handlers, advance } = world();
  asker.ask(pothole, handlers("pothole"));
  for (let i = 0; i < 40 && asker.busy(); i++) {
    const open = state.calls.filter((call) => !call.finished);
    open.forEach((call) => { call.finished = true; call.resolve({ status: 503, body: null }); });
    await advance(6000);
  }
  const failures = shown.filter((entry) => entry[0] === "failed");
  assert.deepEqual(failures, [["failed", "pothole", "starting"]]);
  assert.equal(asker.busy(), false);
  assert.equal(state.timers.length, 0, "nothing is left running");
  assert.ok(state.now >= 100000 && state.now < 130000);
});

test("without a connection the page says so at once", async () => {
  const { state, asker, shown, handlers } = world();
  asker.ask(pothole, handlers("pothole"));
  state.calls[0].reject({ kind: "offline" });
  await settle();
  assert.deepEqual(shown.filter((entry) => entry[0] === "failed"), [["failed", "pothole", "offline"]]);
});

test("a lookup that cannot be read right now is an answer, not a service that is still starting", async () => {
  const { state, asker, shown, handlers, advance } = world();
  asker.ask({ kind: "lookup", sample: "reopened" }, handlers("lookup"));
  state.calls[0].resolve({ status: 503, body: { error: { code: "lookup_unavailable" } }, retryAfter: "60" });
  await advance(10000);
  assert.equal(state.calls.length, 1, "it is not asked again by itself");
  assert.deepEqual(shown.filter((entry) => entry[0] === "answer").map((entry) => entry[2]), [503]);
});

test("after cancelling, nothing is left behind", async () => {
  const { state, asker, handlers, advance } = world();
  asker.ask(pothole, handlers("pothole"));
  state.calls[0].resolve({ status: 503, body: null });
  await settle();
  asker.cancel();
  assert.equal(state.timers.length, 0);
  await advance(60000);
  assert.equal(state.calls.length, 1);
  assert.equal(asker.pending(), null);
});

// ---- small things ------------------------------------------------------------------------------

test("the date in Boston does not depend on the visitor's own time zone", () => {
  assert.equal(core.bostonToday(new Date("2026-12-24T03:30:00Z")), "2026-12-23", "half past ten in the evening in Boston is still the 23rd");
  assert.equal(core.bostonToday(new Date("2026-12-24T05:30:00Z")), "2026-12-24");
  assert.equal(core.bostonToday(new Date("2026-07-01T03:30:00Z")), "2026-06-30", "summer time is four hours behind");
});

test("request ids are long enough for the service and differ from one another", () => {
  const ids = new Set(Array.from({ length: 200 }, () => core.randomId()));
  assert.equal(ids.size, 200);
  for (const id of ids) { assert.match(id, /^[A-Za-z0-9]{16}$/); }
});
