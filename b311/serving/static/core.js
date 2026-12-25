/* Boston 311 wait estimates: the parts of the page that decide things, with no page in them.

   Two things live here, both testable without a browser (tests/js/core.test.js):

   1. Named examples are the only lookups. There is no case-number input.

   2. createAsker: the one place that talks to the service. Its job is a single promise to
      the resident: THE ANSWER ON THE SCREEN ALWAYS BELONGS TO THE QUESTION ON THE SCREEN.
      An answer that arrives late, out of order, after a retry, after the form changed or
      after the resident moved to the other half of the product is dropped, never shown.

      How it keeps that promise:
      - There is at most one current question. Asking a new one, or calling cancel(),
        ends the one before: its request is aborted, its timers are cleared, and anything
        that still arrives for it is ignored because it is no longer the current one.
      - Asking the same question again while it is still on its way starts nothing new.
      - Every answer is checked against the question before it is handed on: the service
        repeats the issue type, neighborhood and day it answered for, and for a lookup or
        a described request it returns the random id that was sent with the question. An
        answer that does not match is reported as a failure, not displayed.
      - Retrying is done here, by the same rules, so a retry cannot outlive its question.
*/
(function (root, factory) {
  "use strict";
  var api = factory();
  if (typeof module === "object" && module.exports) { module.exports = api; } else { root.B311Core = api; }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function validExample(value) {
    return typeof value === "string" && /^[a-z]+(?:-[a-z]+)*$/.test(value) && value.length <= 32;
  }

  // Do not offer a form when the static page is paired with an older API,
  // or when a non-demo catalog advertises a private example capability.
  function validCatalog(data, requireExample) {
    if (!data || data.resident_interface !== "filing-1" || typeof data.synthetic !== "boolean" ||
        !["city", "example"].includes(data.data_origin) || (requireExample && data.data_origin !== "example") ||
        !data.features || !Array.isArray(data.services) || !data.services.length ||
        !Array.isArray(data.neighborhoods) || !Array.isArray(data.common_services)) { return false; }
    var flags = data.features;
    if (data.synthetic) {
      if (data.data_origin !== "example" || data.model_version !== "invented-city" || !["off", "counted"].includes(flags.open_requests) ||
          !["off", "synthetic"].includes(flags.lookup) ||
          flags.open_requests_validated !== (flags.open_requests === "counted" ? false : null)) { return false; }
    } else if (flags.open_requests !== "off" || flags.lookup !== "off" || flags.open_requests_validated !== null) { return false; }
    var names = new Set(), supported = new Set();
    function plain(value) { return typeof value === "string" && value.trim() !== "" && value.length <= 120; }
    return data.neighborhoods.every(plain) && data.services.every(function (entry) {
      if (!entry || !plain(entry.name) || names.has(entry.name) ||
          !["supported", "limited", "unsupported", "unavailable"].includes(entry.status)) { return false; }
      names.add(entry.name);
      if (entry.status === "supported") { supported.add(entry.name); }
      return true;
    }) && data.common_services.every(function (name) { return supported.has(name); });
  }

  // A regular filing-only service may also be exercising invented records.
  // Origin decides how to describe the evidence. The mode alone gates extra controls.
  function matchingEvidence(catalog, kind, body) {
    if (!catalog || !body || !body.answer || typeof body.synthetic !== "boolean" ||
        body.synthetic !== catalog.synthetic || !["city", "example"].includes(catalog.data_origin)) { return false; }
    if (kind !== "new") {
      return (kind === "described" || kind === "lookup") && body.synthetic && catalog.data_origin === "example" &&
        (body.data_origin === undefined || body.data_origin === "example");
    }
    if (body.data_origin !== catalog.data_origin || (body.synthetic && body.data_origin !== "example")) { return false; }
    var source = body.source;
    if (!source || typeof source.is_stale !== "boolean" || typeof source.updated_boston_time !== "string" ||
        !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$/.test(source.updated_boston_time)) { return false; }
    // Check the calendar parts without reinterpreting this Boston time in the visitor's zone.
    var stamp = new Date(source.updated_boston_time + "Z");
    if (!Number.isFinite(stamp.getTime()) || stamp.toISOString().slice(0, 19) !== source.updated_boston_time) { return false; }
    // Do not let a mismatched or superseded service issue a future-dated or expired estimate.
    if ((source.is_future || source.is_expired) && (body.estimate || body.answer.kind !== "no_estimate")) { return false; }
    return true;
  }

  // ---- questions ---------------------------------------------------------------------------
  // A question is a plain object: {kind: "new", service, neighborhood}
  //                               {kind: "described", service, reportedOn, reportedAt}
  //                               {kind: "lookup", sample}        (a named invented scenario)
  // Two more kinds fetch what the page itself needs, through the same patient asking:
  //                               {kind: "options"}   the lists of issue types and neighborhoods
  //                               {kind: "samples"}   invented request numbers to try, where the service offers them
  function sameQuestion(a, b) {
    if (!a || !b || a.kind !== b.kind) { return false; }
    if (a.kind === "new") { return a.service === b.service && (a.neighborhood || "") === (b.neighborhood || ""); }
    if (a.kind === "described") { return a.service === b.service && a.reportedOn === b.reportedOn && (a.reportedAt || "") === (b.reportedAt || ""); }
    if (a.kind === "lookup") { return a.sample === b.sample; }
    return a.kind === "options" || a.kind === "samples";
  }

  // Only a scenario key is sent for examples. Extra input fields are ignored.
  function requestFor(question, id) {
    if (question.kind === "options") { return { method: "GET", path: "/options" }; }
    if (question.kind === "samples") { return { method: "GET", path: "/lookups/samples" }; }
    if (question.kind === "new") {
      return { method: "GET", path: "/predictions?service=" + encodeURIComponent(question.service) +
               (question.neighborhood ? "&neighborhood=" + encodeURIComponent(question.neighborhood) : "") };
    }
    if (question.kind === "described") {
      return { method: "GET", path: "/open-requests?service=" + encodeURIComponent(question.service) +
               "&reported_on=" + encodeURIComponent(question.reportedOn) + (question.reportedAt ? "&reported_at=" + encodeURIComponent(question.reportedAt) : "") +
               "&request_id=" + encodeURIComponent(id) };
    }
    if (question.kind === "lookup") {
      if (!validExample(question.sample)) { throw new Error("Choose an invented example."); }
      return { method: "POST", path: "/lookups", body: { sample: question.sample, request_id: id } };
    }
    throw new Error("unknown kind of question");
  }

  // Does this answer belong to this question? Only answers with status 200 carry what was asked.
  function answerBelongs(question, id, reply) {
    if (!reply || reply.status !== 200) { return true; }            // a refusal says nothing about another question
    var body = reply.body;
    if (!body || typeof body !== "object") { return false; }
    if (question.kind === "options" || question.kind === "samples") { return true; }
    if (question.kind === "new") {
      var asked = body.request || {};
      return asked.service === question.service && (asked.neighborhood || "") === (question.neighborhood || "");
    }
    if (body.request_id !== id || body.synthetic !== true) { return false; }
    if (question.kind === "described") {
      var described = body.request || {};
      return described.issue === question.service && described.reported_on === question.reportedOn;
    }
    return true;
  }

  // A reply that means "the service itself is not up yet", as opposed to an answer. A sleeping host
  // answers nothing, or 502/503/504, or its own waiting page. The service's own "not ready" is the
  // same case. Its "lookup unavailable" is not: that is an answer about the lookup.
  function stillStarting(reply) {
    if (reply.status === 502 || reply.status === 504) { return true; }
    if (reply.status === 503) {
      var code = reply.body && reply.body.error && reply.body.error.code;
      return code !== "lookup_unavailable";
    }
    return false;
  }

  function createAsker(deps) {
    var transport = deps.transport;                      // (request, signal) -> Promise<{status, body, retryAfter}>, rejects with {kind}
    var later = deps.setTimeout || setTimeout, never = deps.clearTimeout || clearTimeout;
    var clock = deps.now || function () { return Date.now(); };
    var newId = deps.newId || randomId;
    var attemptMs = deps.attemptMs || 15000;             // how long one request may take
    var patienceMs = deps.patienceMs || 100000;          // how long to keep trying: a sleeping host needs about a minute
    var isOffline = deps.isOffline || function () { return typeof navigator !== "undefined" && navigator.onLine === false; };
    var current = null;
    var serial = 0;

    function finish(entry) {
      entry.done = true;
      if (entry.timer !== null) { never(entry.timer); entry.timer = null; }
      if (entry.limit !== null) { never(entry.limit); entry.limit = null; }
      if (entry.controller) { try { entry.controller.abort(); } catch (e) { /* nothing to stop */ } entry.controller = null; }
    }

    function cancel() {
      if (current) { finish(current); current = null; }
    }

    function isCurrent(entry) { return current === entry && !entry.done; }

    function attempt(entry, handlers) {
      entry.tries += 1;
      var controller = typeof AbortController !== "undefined" ? new AbortController() : null;
      entry.controller = controller;
      var settled = false;
      function settle() { settled = true; if (entry.limit !== null) { never(entry.limit); entry.limit = null; } entry.controller = null; }
      function failed(problem) {
        if (settled) { return; }
        settle();
        if (!isCurrent(entry)) { return; }
        var waited = clock() - entry.started;
        if (problem.kind === "offline" || waited > patienceMs) {
          finish(entry); current = null;
          handlers.onFailed({ kind: problem.kind, waitedSeconds: Math.round(waited / 1000) });
          return;
        }
        if (handlers.onWaiting) { handlers.onWaiting({ seconds: Math.round(waited / 1000), waking: true }); }
        entry.timer = later(function () { entry.timer = null; if (isCurrent(entry)) { attempt(entry, handlers); } }, Math.min(1500 + entry.tries * 1000, 6000));
      }
      entry.limit = later(function () {
        entry.limit = null;
        if (controller) { try { controller.abort(); } catch (e) { /* already over */ } }
        failed({ kind: "timeout" });
      }, attemptMs);
      var sent;
      try { sent = transport(requestFor(entry.question, entry.id), controller ? controller.signal : undefined); }
      catch (e) { sent = Promise.reject({ kind: "network" }); }
      Promise.resolve(sent).then(function (reply) {
        if (settled) { return; }
        if (!isCurrent(entry)) { settle(); return; }
        if (stillStarting(reply)) { failed({ kind: "starting", status: reply.status }); return; }
        settle();
        if (!answerBelongs(entry.question, entry.id, reply)) {
          finish(entry); current = null;
          handlers.onFailed({ kind: "mismatch", waitedSeconds: Math.round((clock() - entry.started) / 1000) });
          return;
        }
        entry.done = true; current = null;
        handlers.onReply(reply, entry.question);
      }, function (problem) {
        failed(problem && problem.kind ? problem : { kind: isOffline() ? "offline" : "network" });
      });
    }

    function ask(question, handlers) {
      if (current && !current.done && sameQuestion(current.question, question)) { return current.serial; }   // already on its way
      cancel();
      var entry = { serial: ++serial, question: question, id: newId(), started: clock(), tries: 0, done: false, timer: null, limit: null, controller: null };
      current = entry;
      if (handlers.onWaiting) { handlers.onWaiting({ seconds: 0, waking: false }); }
      attempt(entry, handlers);
      return entry.serial;
    }

    return {
      ask: ask,
      cancel: cancel,
      busy: function () { return current !== null && !current.done; },
      pending: function () { return current && !current.done ? current.question : null; }
    };
  }

  function randomId() {
    var letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    var out = "", i, values;
    if (typeof crypto !== "undefined" && crypto.getRandomValues) {
      values = new Uint8Array(16); crypto.getRandomValues(values);
      for (i = 0; i < values.length; i++) { out += letters[values[i] % letters.length]; }
    } else {
      for (i = 0; i < 16; i++) { out += letters[Math.floor(Math.random() * letters.length)]; }
    }
    return out;
  }

  // One request over the network. Resolves with {status, body, retryAfter}. Rejects with {kind}:
  // "offline", "network", or "not-json" (a host's own "starting up" page in place of an answer).
  function fetchTransport(base, fetchImpl) {
    var call = fetchImpl || (typeof fetch !== "undefined" ? fetch.bind(typeof self !== "undefined" ? self : undefined) : null);
    return function (request, signal) {
      var options = { method: request.method, headers: { Accept: "application/json" }, signal: signal, cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer" };
      if (request.body) { options.headers["Content-Type"] = "application/json"; options.body = JSON.stringify(request.body); }
      return call(base + request.path, options).then(function (response) {
        if ((response.headers.get("Content-Type") || "").indexOf("json") === -1) { throw { kind: "not-json", status: response.status }; }
        return response.json().then(function (body) { return { status: response.status, body: body, retryAfter: response.headers.get("Retry-After") }; });
      }, function () {
        throw { kind: typeof navigator !== "undefined" && navigator.onLine === false ? "offline" : "network" };
      });
    };
  }

  // Today's date in Boston, as 2026-12-24, whatever the visitor's own time zone is.
  function bostonToday(now) {
    try {
      var parts = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(now || new Date());
      var got = {};
      parts.forEach(function (part) { got[part.type] = part.value; });
      return got.year + "-" + got.month + "-" + got.day;
    } catch (e) {
      return (now || new Date()).toISOString().slice(0, 10);
    }
  }

  return {
    validExample: validExample, validCatalog: validCatalog, matchingEvidence: matchingEvidence,
    sameQuestion: sameQuestion, requestFor: requestFor,
    answerBelongs: answerBelongs, stillStarting: stillStarting, createAsker: createAsker, fetchTransport: fetchTransport,
    randomId: randomId, bostonToday: bostonToday
  };
});
