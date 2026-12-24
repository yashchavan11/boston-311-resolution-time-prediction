/* Boston 311 wait estimates: the parts of the page that decide things, with no page in them.

   Two things live here, both testable without a browser (tests/js/core.test.js):

   1. readReference: what a typed request number is. The service applies the same rule
      (b311/serving/lookup.py) and both are held to tests/data/reference_numbers.json.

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

  // ---- request numbers ---------------------------------------------------------------------
  // Dropped before reading: the kinds of space a keyboard or a pasted message may hold, "#",
  // every kind of hyphen or dash, and characters that take no room on the screen but come along
  // when a number is copied from a mail (soft hyphen, zero-width space and joiners, direction
  // marks, byte-order mark). Listed one by one, with digits 0 to 9 only, exactly as in the
  // service, so the two cannot disagree about what a space or a digit is.
  var IGNORED = /[ \t\n\r\u00a0\u2000-\u200a\u202f\u3000#\-\u2010-\u2015\u2212\u00ad\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]+/g;
  var NEW_NUMBER = /^(?:BCS)?([0-9]{6,8})$/;
  var NEW_ANY_LENGTH = /^BCS[0-9]*$/;
  var OLDER_NUMBER = /^[0-9]{12}$/;
  var MAX_TYPED = 40;

  function readReference(text) {
    if (typeof text !== "string") { return { ok: false, reason: "empty" }; }
    if (Array.from(text).length > MAX_TYPED) { return { ok: false, reason: "too_long" }; }
    var compact = text.replace(IGNORED, "").toUpperCase();
    if (!compact) { return { ok: false, reason: "empty" }; }
    if (OLDER_NUMBER.test(compact)) { return { ok: true, kind: "legacy", number: Number(compact), canonical: compact }; }
    var match = NEW_NUMBER.exec(compact);
    if (match) {
      var number = parseInt(match[1], 10);
      if (number === 0) { return { ok: false, reason: "not_a_reference" }; }
      return { ok: true, kind: "new_system", number: number, canonical: "BCS-" + ("00000000" + number).slice(-8) };
    }
    if (NEW_ANY_LENGTH.test(compact)) { return { ok: false, reason: "wrong_length" }; }
    return { ok: false, reason: "not_a_reference" };
  }

  // The example is an invented number, far above any the City has given out, so that it is nobody's request.
  var REFERENCE_HELP = {
    empty: "Enter your request number. It looks like BCS-91234567.",
    too_long: "That is too long for a request number. It looks like BCS-91234567.",
    wrong_length: "A request number has 8 digits after BCS, like BCS-91234567. Check for a missing or extra digit.",
    not_a_reference: "That does not look like a Boston 311 request number. It looks like BCS-91234567."
  };
  function referenceHelp(reason) { return REFERENCE_HELP[reason] || REFERENCE_HELP.not_a_reference; }

  // ---- questions ---------------------------------------------------------------------------
  // A question is a plain object: {kind: "new", service, neighborhood}
  //                               {kind: "described", service, reportedOn, reportedAt}
  //                               {kind: "lookup", reference}      (reference: the canonical form)
  // Two more kinds fetch what the page itself needs, through the same patient asking:
  //                               {kind: "options"}   the lists of issue types and neighborhoods
  //                               {kind: "samples"}   invented request numbers to try, where the service offers them
  function sameQuestion(a, b) {
    if (!a || !b || a.kind !== b.kind) { return false; }
    if (a.kind === "new") { return a.service === b.service && (a.neighborhood || "") === (b.neighborhood || ""); }
    if (a.kind === "described") { return a.service === b.service && a.reportedOn === b.reportedOn && (a.reportedAt || "") === (b.reportedAt || ""); }
    if (a.kind === "lookup") { return a.reference === b.reference; }
    return a.kind === "options" || a.kind === "samples";
  }

  // What to send for a question. The reference number goes in the body of a POST and nowhere else:
  // never in an address, where a host's log, a proxy or the browser's history would keep it.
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
      return { method: "POST", path: "/lookups", body: { reference: question.reference, request_id: id } };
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
    if (body.request_id !== id) { return false; }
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
    var letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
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
    readReference: readReference, referenceHelp: referenceHelp, sameQuestion: sameQuestion, requestFor: requestFor,
    answerBelongs: answerBelongs, stillStarting: stillStarting, createAsker: createAsker, fetchTransport: fetchTransport,
    randomId: randomId, bostonToday: bostonToday
  };
});
