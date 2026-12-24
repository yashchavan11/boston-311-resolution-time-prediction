/* Boston 311 wait estimates: the page.

   Two halves. "I already reported it" is the main one: a request number, or failing that the
   issue type and the day it was reported. "I haven't reported it yet" asks for the issue type.
   Each shows one main line that the service wrote (b311/serving/display.py). This script lays
   that out and decides nothing about its wording.

   The rule that matters most here: the answer on the screen always belongs to the question on
   the screen. All talking to the service goes through one asker (core.js), and this script
   removes an answer the moment the thing it answers changes:
   - a request number's answer replaces the form, so there is no form beside it to edit;
   - typing in the issue field, or changing the neighborhood, removes the answer at once;
   - moving to the other half removes everything and stops what is on its way;
   - "Try again" asks the question that is current now, never an earlier one.

   All text from the service is inserted with textContent, never as HTML. The request number is
   kept in this page's memory only: never in the address, never in the browser's storage. */
(function () {
  "use strict";

  var Core = window.B311Core;
  var CONFIG = window.B311_CONFIG || {};
  var transport = CONFIG.transport || Core.fetchTransport((CONFIG.apiBase || "") + "/api/v1");
  var asker = Core.createAsker({ transport: transport });           // the one question a resident is waiting on
  var lists = Core.createAsker({ transport: transport });           // the page's own needs: the lists of issue types
  var extras = Core.createAsker({ transport: transport });          // and the sample numbers, where offered
  var OPTIONS_KEY = "b311-options-v2";
  var TRACKER = "https://311.boston.gov/";

  var main = document.getElementById("main");
  var modeLinks = { reported: document.getElementById("mode-reported"), planning: document.getElementById("mode-planning") };
  var sections = { reported: document.getElementById("reported"), planning: document.getElementById("planning") };
  var statusBox = { reported: document.getElementById("reported-status"), planning: document.getElementById("planning-status") };
  var resultBox = { reported: document.getElementById("reported-result"), planning: document.getElementById("planning-result") };
  var reportedAsk = document.getElementById("reported-ask");
  var lookupForm = document.getElementById("lookup-form");
  var referenceInput = document.getElementById("reference-input");
  var referenceError = document.getElementById("reference-error");
  var noNumber = document.getElementById("no-number");
  var noNumberButton = document.getElementById("no-number-button");
  var describeForm = document.getElementById("describe-form");
  var reportedOn = document.getElementById("reported-on");
  var reportedOnError = document.getElementById("reported-on-error");
  var reportedOff = document.getElementById("reported-off");
  var samples = document.getElementById("samples");
  var planningForm = document.getElementById("planning-form");
  var common = document.getElementById("common");

  var options = null;                 // what the service offers: issue types, neighborhoods, and which parts are switched on
  var mode = "reported";
  var planning = { service: "", neighborhood: "" };
  var lastAsked = { reported: null, planning: null };      // the question each half last asked, for "Try again"

  // ---- small tools ---------------------------------------------------------------------------
  function el(tag, text, className) {
    var node = document.createElement(tag);
    if (text !== undefined && text !== null) { node.textContent = text; }
    if (className) { node.className = className; }
    return node;
  }
  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }
  function features() { return (options && options.features) || { open_requests: "off", lookup: "off" }; }
  function findService(name) {
    var wanted = String(name || "").trim().toLowerCase(), list = (options && options.services) || [];
    for (var i = 0; i < list.length; i++) { if (list[i].name.toLowerCase() === wanted) { return list[i]; } }
    return null;
  }
  function fieldError(box, input, message) {
    box.textContent = message || ""; box.hidden = !message;
    if (message) { input.setAttribute("aria-invalid", "true"); } else { input.removeAttribute("aria-invalid"); }
  }
  function officialLink(label, url, secondary) {
    var link = el("a", label, "button" + (secondary ? " secondary" : ""));
    link.href = url; link.rel = "noopener noreferrer";
    return link;
  }

  // A copy that is not the public site (a staging copy, a preview) says so at the top.
  if (CONFIG.notice) {
    var notice = document.getElementById("site-notice");
    notice.textContent = CONFIG.notice; notice.hidden = false;
  }

  // ---- the issue-type field: type to search, choose from the list ----------------------------
  function combo(prefix, onChoose, onEdit) {
    var input = document.getElementById(prefix + "-input");
    var list = document.getElementById(prefix + "-list");
    var error = document.getElementById(prefix + "-error");
    var visible = [], active = -1, chosen = "";

    function matches(query) {
      var q = query.trim().toLowerCase(), all = (options && options.services) || [];
      var ranked = all.filter(function (s) { return !q || s.name.toLowerCase().indexOf(q) !== -1; });
      ranked.sort(function (a, b) {
        var as = a.name.toLowerCase().indexOf(q) === 0 ? 0 : 1, bs = b.name.toLowerCase().indexOf(q) === 0 ? 0 : 1;
        return as !== bs ? as - bs : a.name.localeCompare(b.name);
      });
      return ranked;
    }
    function setActive(i) {
      var items = list.querySelectorAll('[role="option"]');
      for (var k = 0; k < items.length; k++) { items[k].setAttribute("aria-selected", k === i ? "true" : "false"); }
      active = i;
      if (i >= 0 && items[i]) { input.setAttribute("aria-activedescendant", items[i].id); items[i].scrollIntoView({ block: "nearest" }); }
      else { input.removeAttribute("aria-activedescendant"); }
    }
    function open() {
      visible = matches(input.value);
      clear(list);
      if (!visible.length) {
        var none = el("li", "No matching issue type. Try a shorter word.", "empty");
        none.setAttribute("role", "presentation");
        list.appendChild(none);
      }
      visible.forEach(function (service, i) {
        var option = el("li", service.name);
        option.id = prefix + "-option-" + i;
        option.setAttribute("role", "option"); option.setAttribute("aria-selected", "false");
        if (service.status !== "supported") { option.appendChild(el("span", "no estimate yet", "tag")); }
        option.addEventListener("mousedown", function (event) { event.preventDefault(); choose(i); });
        list.appendChild(option);
      });
      list.hidden = false; input.setAttribute("aria-expanded", "true");
      setActive(-1);
    }
    function close() {
      list.hidden = true; input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant"); active = -1;
    }
    function choose(i) {
      if (i < 0 || i >= visible.length) { return; }
      set(visible[i].name); close();
      onChoose(chosen);
    }
    function set(name) { chosen = name; input.value = name; fieldError(error, input, ""); }
    // Enter, or leaving the field, with a name typed out in full counts as choosing it.
    function settle(announce) {
      var service = findService(input.value);
      if (service) {
        var changed = service.name !== chosen;
        set(service.name); close();
        if (changed || announce) { onChoose(chosen); }
        return true;
      }
      return false;
    }
    input.addEventListener("input", function () {
      fieldError(error, input, "");
      if (chosen && input.value !== chosen) { chosen = ""; onEdit(); }      // the answer on the screen no longer matches this field
      open();
    });
    input.addEventListener("focus", function () { if (options) { open(); } });
    input.addEventListener("blur", function () { setTimeout(close, 120); });
    input.addEventListener("keydown", function (event) {
      var isOpen = !list.hidden;
      if (event.key === "ArrowDown") {
        event.preventDefault();
        if (!isOpen) { open(); }
        if (visible.length) { setActive(Math.min(active + 1, visible.length - 1)); }
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        if (isOpen && visible.length) { setActive(Math.max(active - 1, 0)); }
      } else if (event.key === "Home" && isOpen && visible.length) { event.preventDefault(); setActive(0);
      } else if (event.key === "End" && isOpen && visible.length) { event.preventDefault(); setActive(visible.length - 1);
      } else if (event.key === "Enter" && isOpen && active >= 0) { event.preventDefault(); choose(active);
      } else if (event.key === "Escape" && isOpen) { event.preventDefault(); close(); }
    });
    return {
      input: input,
      value: function () { return chosen; },
      set: set,
      settle: settle,
      reset: function () { chosen = ""; input.value = ""; fieldError(error, input, ""); close(); },
      fail: function (message) { fieldError(error, input, message); input.focus(); },
      close: close
    };
  }

  var planningCombo = combo("service", function (name) { askPlanning(name, ""); }, function () { forget("planning"); showShortcuts(true); });
  var describedCombo = combo("described-service", function () { /* asked when the form is sent */ }, function () { /* nothing is shown yet */ });

  // ---- one half at a time ---------------------------------------------------------------------
  function setBusy(view, text) {
    var line = statusBox[view].querySelector(".busy");
    if (line && statusBox[view].querySelector(".cancel")) { line.textContent = text; return; }     // only the words change while waiting
    clear(statusBox[view]);
    statusBox[view].appendChild(el("p", text, "busy"));
    var stop = el("button", "Cancel", "link cancel");
    stop.type = "button";
    stop.addEventListener("click", function () { forget(view); restoreForm(view, true); });
    statusBox[view].appendChild(stop);
  }
  // Said to a screen reader without moving its focus: used when an answer is redrawn under a control still in use.
  function announce(view, text) {
    clear(statusBox[view]);
    statusBox[view].appendChild(el("p", text, "sr-only"));
  }
  // Stop whatever is on its way for this half and take its answer off the screen.
  function forget(view) {
    asker.cancel();
    clear(statusBox[view]); clear(resultBox[view]);
    main.removeAttribute("aria-busy");
  }
  function restoreForm(view, focus) {
    if (view === "reported") {
      reportedAsk.hidden = false;
      if (focus) { (lookupForm.hidden ? describedCombo.input : referenceInput).focus(); }
    } else if (focus) { planningCombo.input.focus(); }
  }
  function resetReported() {
    lookupForm.reset(); describeForm.reset(); describedCombo.reset();
    fieldError(referenceError, referenceInput, ""); fieldError(reportedOnError, reportedOn, "");
    setDescribeOpen(false);
    reportedAsk.hidden = false;
  }
  function resetPlanning() { planningForm.reset(); planningCombo.reset(); planning = { service: "", neighborhood: "" }; showShortcuts(true); }
  // The often-reported issue types are shortcuts for an empty field. Once one is chosen they make way for the answer.
  function showShortcuts(show) { common.hidden = !show || !(options && (options.common_services || []).length); }

  function showMode(next, focus) {
    if (options) {                       // before the lists have arrived nothing can have been asked, and the waiting text must stay
      forget("reported"); forget("planning");
      lastAsked = { reported: null, planning: null };
      resetReported(); resetPlanning();
    }
    mode = next === "planning" ? "planning" : "reported";
    Object.keys(sections).forEach(function (name) {
      sections[name].hidden = name !== mode;
      if (name === mode) { modeLinks[name].setAttribute("aria-current", "page"); } else { modeLinks[name].removeAttribute("aria-current"); }
    });
    if (focus) { document.getElementById(mode + "-title").focus(); }
  }
  function modeFromAddress() { return window.location.hash === "#planning" ? "planning" : "reported"; }
  window.addEventListener("hashchange", function () { if (modeFromAddress() !== mode) { showMode(modeFromAddress(), true); } });

  // Which parts of "I already reported it" this deployment offers.
  function setDescribeOpen(open) {
    var lookupOn = features().lookup !== "off", describeOn = features().open_requests !== "off";
    var show = describeOn && (open || !lookupOn);
    describeForm.hidden = !show;
    noNumberButton.setAttribute("aria-expanded", show ? "true" : "false");
    noNumber.hidden = !(lookupOn && describeOn) || show;
  }
  function applyFeatures() {
    var lookupOn = features().lookup !== "off", describeOn = features().open_requests !== "off";
    lookupForm.hidden = !lookupOn;
    reportedOff.hidden = lookupOn || describeOn;
    samples.hidden = features().lookup !== "synthetic";
    setDescribeOpen(!describeForm.hidden && describeOn);
    var today = CONFIG.today || Core.bostonToday();          // a recorded preview holds its clock still and says which day it is
    reportedOn.max = today;
    reportedOn.min = CONFIG.earliestDay || (parseInt(today.slice(0, 4), 10) - 2) + today.slice(4);
  }

  // ---- the lists the page needs ----------------------------------------------------------------
  function useOptions(data) {
    options = data;
    main.setAttribute("data-state", "ready");
    main.setAttribute("data-issue-types", String((data.services || []).length));
    applyFeatures();
    var listed = document.getElementById("common-list");
    clear(listed);
    (data.common_services || []).forEach(function (name) {
      var item = el("li"), button = el("button", name);
      button.type = "button";
      button.addEventListener("click", function () { planningCombo.set(name); planningCombo.close(); askPlanning(name, ""); });
      item.appendChild(button); listed.appendChild(item);
    });
    showShortcuts(!planning.service);
    if (data.data_cutoff_boston_time) {
      document.getElementById("footer-data").textContent = "Data: City of Boston 311 Service Requests, Analyze Boston, Open Data Commons Public Domain Dedication and License. " +
        "City records current to " + momentText(data.data_cutoff_boston_time) + " (Boston time). No account, address or contact details are asked for or stored.";
    }
    if (features().lookup === "synthetic") { loadSamples(); }
    if (toRestore) { restore(toRestore); }
  }
  function remembered() {
    // The public lists from the last visit, kept in this browser so the page is usable before the service answers.
    // Nothing a visitor typed or chose is ever kept.
    try { return JSON.parse(window.localStorage.getItem(OPTIONS_KEY)); } catch (e) { return null; }
  }
  function remember(data) {
    try {
      window.localStorage.setItem(OPTIONS_KEY, JSON.stringify({
        services: data.services.map(function (s) { return { name: s.name, status: s.status }; }), neighborhoods: data.neighborhoods,
        common_services: data.common_services || [], features: data.features || null, data_cutoff_boston_time: data.data_cutoff_boston_time || null }));
    } catch (e) { /* private browsing or storage full: the page works without it */ }
  }
  function loadOptions() {
    var kept = remembered();
    if (kept && kept.services && kept.services.length && kept.features) { useOptions(kept); }
    else { main.setAttribute("data-state", "loading"); setLoading("Getting things ready…"); }
    lists.ask({ kind: "options" }, {
      onWaiting: function (info) { if (!options && info.waking) { main.setAttribute("data-state", "waking"); setLoading(wakingText(info.seconds)); } },
      onReply: function (reply) {
        if (reply.status !== 200 || !reply.body || !reply.body.services) { if (!options) { loadFailed({ kind: "refused" }); } return; }
        var first = !options;
        if (first) { clearLoading(); }
        useOptions(reply.body); remember(reply.body);
      },
      onFailed: function (problem) { if (!options) { loadFailed(problem); } }
    });
  }
  function setLoading(text) {
    ["reported", "planning"].forEach(function (view) { clear(statusBox[view]); statusBox[view].appendChild(el("p", text, "busy")); });
    reportedAsk.hidden = true; planningForm.hidden = true;
  }
  function clearLoading() {
    ["reported", "planning"].forEach(function (view) { clear(statusBox[view]); clear(resultBox[view]); });
    reportedAsk.hidden = false; planningForm.hidden = false;
  }
  function loadFailed(problem) {
    main.setAttribute("data-state", "failed");
    ["reported", "planning"].forEach(function (view) {
      clear(statusBox[view]);
      drawProblem(view, "The estimate service is not answering", [failureText(problem)], function () { clear(resultBox.reported); clear(resultBox.planning); loadOptions(); },
                  [officialLink("Go to Boston 311", TRACKER, true)]);
    });
  }
  function loadSamples() {
    extras.ask({ kind: "samples" }, {
      onReply: function (reply) {
        var listed = document.getElementById("sample-list");
        clear(listed);
        if (reply.status !== 200 || !reply.body || !reply.body.samples) { samples.hidden = true; return; }
        reply.body.samples.forEach(function (sample) {
          var item = el("li"), button = el("button");
          button.type = "button";
          button.appendChild(el("span", sample.reference, "number")); button.appendChild(el("span", sample.shows, "shows"));
          button.addEventListener("click", function () { referenceInput.value = sample.reference; submitLookup(); });
          item.appendChild(button); listed.appendChild(item);
        });
      },
      onFailed: function () { samples.hidden = true; }
    });
  }

  // ---- words for waiting and for trouble ------------------------------------------------------
  function wakingText(seconds) {
    return "The estimate service is waking up. It sleeps when nobody has used it for a while and takes about a minute to start. Waiting: " +
      (seconds < 5 ? "a few seconds" : "about " + (Math.round(seconds / 5) * 5) + " seconds") + ".";
  }
  function failureText(problem) {
    if (problem.kind === "offline") { return "You appear to be offline. Check your connection, then try again."; }
    if (problem.kind === "mismatch") { return "The answer that came back was for a different question, so it is not shown. Please try again."; }
    return "The estimate service did not answer" + (problem.waitedSeconds ? " after " + problem.waitedSeconds + " seconds" : "") + ". It may be down. You can try again, or use the City's own service.";
  }
  function momentText(iso) {
    // The service sends Boston wall-clock time without an offset. Format the parts directly.
    var m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(iso || "");
    if (!m) { return iso || ""; }
    var months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    var hour = parseInt(m[4], 10);
    return months[parseInt(m[2], 10) - 1] + " " + parseInt(m[3], 10) + ", " + (hour % 12 === 0 ? 12 : hour % 12) + ":" + m[5] + " " + (hour >= 12 ? "PM" : "AM");
  }

  // ---- asking ----------------------------------------------------------------------------------
  function ask(view, question, context) {
    lastAsked[view] = { question: question, context: context };
    clear(resultBox[view]);
    if (view === "reported") { reportedAsk.hidden = true; }
    main.setAttribute("aria-busy", "true");
    var working = question.kind === "lookup" ? "Looking up that request…" : "Working out the estimate…";
    asker.ask(question, {
      onWaiting: function (info) { setBusy(view, info.waking ? wakingText(info.seconds) : working); },
      onReply: function (reply, answered) { main.removeAttribute("aria-busy"); clear(statusBox[view]); handleReply(view, answered, context, reply); },
      onFailed: function (problem) {
        main.removeAttribute("aria-busy"); clear(statusBox[view]);
        drawProblem(view, problem.kind === "offline" ? "No connection" : "That did not work", [failureText(problem)], function () { askAgain(view); },
                    [officialLink("Go to Boston 311", TRACKER, true)]);
      }
    });
  }
  function askAgain(view) { if (lastAsked[view]) { ask(view, lastAsked[view].question, lastAsked[view].context); } }

  function handleReply(view, question, context, reply) {
    var body = reply.body || {}, error = body.error || {};
    if (reply.status === 200 && body.answer) { drawAnswer(view, body, context, question); return; }
    if (reply.status === 422 && question.kind === "lookup") {
      restoreForm(view, false);
      fieldError(referenceError, referenceInput, Core.referenceHelp(error.reason));
      referenceInput.focus(); return;
    }
    if (reply.status === 422 && error.field === "service") {
      restoreForm(view, false);
      (question.kind === "described" ? describedCombo : planningCombo).fail("Choose an issue type from the list.");
      return;
    }
    if (reply.status === 422 && error.field === "reported_on") {
      restoreForm(view, false);
      fieldError(reportedOnError, reportedOn, "Choose the day you reported it. It cannot be in the future or more than two years ago.");
      reportedOn.focus(); return;
    }
    if (reply.status === 429) {
      drawProblem(view, "Too many tries", ["Too many requests came from this connection. Please wait" + (reply.retryAfter ? " about " + reply.retryAfter + " seconds" : " a moment") + ", then try again."],
                  function () { askAgain(view); }, []);
      return;
    }
    if (reply.status === 503 && error.code === "lookup_unavailable") {
      var extra = features().open_requests !== "off" ? [describeButton()] : [];
      drawProblem(view, "The lookup is not available right now", ["Nothing is known about your request either way. You can try again in a minute, or use the City's own tracker."],
                  function () { askAgain(view); }, extra.concat([officialLink("Go to Boston 311", TRACKER, true)]));
      return;
    }
    if (reply.status === 404 && error.code === "not_enabled") {
      drawProblem(view, "Not available here", ["This copy of the site does not offer that yet."], null, [officialLink("Go to Boston 311", TRACKER, true)]);
      return;
    }
    drawProblem(view, "That did not work", [error.message || "The service could not answer."], reply.status >= 500 ? function () { askAgain(view); } : null,
                [officialLink("Go to Boston 311", TRACKER, true)]);
  }

  function askPlanning(service, neighborhood, fromNeighborhoodField) {
    planning = { service: service, neighborhood: neighborhood || "" };
    showShortcuts(false);
    ask("planning", { kind: "new", service: service, neighborhood: neighborhood || "" },
        { eyebrow: service + (neighborhood ? " in " + neighborhood : ", anywhere in Boston"), keepFocusOnNeighborhood: !!fromNeighborhoodField });
  }
  function submitLookup() {
    var read = Core.readReference(referenceInput.value);
    if (!read.ok) { fieldError(referenceError, referenceInput, Core.referenceHelp(read.reason)); referenceInput.focus(); return; }
    fieldError(referenceError, referenceInput, "");
    referenceInput.value = read.canonical;
    ask("reported", { kind: "lookup", reference: read.canonical }, { eyebrow: "Request " + read.canonical });
  }
  function describeButton() {
    var button = el("button", "Tell us what you reported instead", "secondary");
    button.type = "button";
    button.addEventListener("click", function () {
      forget("reported"); reportedAsk.hidden = false; setDescribeOpen(true); describedCombo.input.focus();
    });
    return button;
  }

  // The only thing this page ever writes to its own address: the name of the other half of the product.
  function goPlanning() { window.location.hash = "#planning"; }
  function planningButton(label, secondary) {
    var button = el("button", label, secondary ? "secondary" : "");
    button.type = "button";
    button.addEventListener("click", goPlanning);
    return button;
  }

  lookupForm.addEventListener("submit", function (event) { event.preventDefault(); submitLookup(); });
  referenceInput.addEventListener("input", function () { fieldError(referenceError, referenceInput, ""); });
  noNumberButton.addEventListener("click", function () { setDescribeOpen(true); describedCombo.input.focus(); });
  reportedOn.addEventListener("input", function () { fieldError(reportedOnError, reportedOn, ""); });
  describeForm.addEventListener("submit", function (event) {
    event.preventDefault();
    describedCombo.close();
    if (!describedCombo.value() && !describedCombo.settle(false)) { describedCombo.fail("Choose what you reported from the list."); return; }
    var day = reportedOn.value, today = CONFIG.today || Core.bostonToday();
    if (!/^\d{4}-\d{2}-\d{2}$/.test(day) || day > today) {
      fieldError(reportedOnError, reportedOn, day > today ? "That day is in the future. Choose the day you reported it." : "Choose the day you reported it.");
      reportedOn.focus(); return;
    }
    ask("reported", { kind: "described", service: describedCombo.value(), reportedOn: day }, { eyebrow: describedCombo.value() });
  });
  planningForm.addEventListener("submit", function (event) {
    event.preventDefault();
    planningCombo.close();
    if (planningCombo.value()) { askPlanning(planningCombo.value(), planning.neighborhood); return; }
    if (!planningCombo.settle(true)) { planningCombo.fail(planningCombo.input.value.trim() ? "That issue type is not in the list. Choose one of the suggestions." : "Choose an issue type from the list."); }
  });

  // ---- drawing ---------------------------------------------------------------------------------
  function drawProblem(view, title, lines, retry, others) {
    clear(resultBox[view]);
    var box = el("div", null, "problem");
    box.setAttribute("role", "alert"); box.tabIndex = -1;
    box.appendChild(el("h2", title));
    lines.forEach(function (line) { box.appendChild(el("p", line)); });
    var actions = el("div", null, "actions");
    if (retry) {
      var again = el("button", "Try again");
      again.type = "button"; again.addEventListener("click", retry);
      actions.appendChild(again);
    }
    (others || []).forEach(function (node) { actions.appendChild(node); });
    if (actions.firstChild) { box.appendChild(actions); }
    resultBox[view].appendChild(box);
    if (view === "reported") { appendStartOver(resultBox[view]); }
    // The control that was pressed may be gone by now (the form is hidden while a request number is looked up), so the
    // focus goes to the message. Not while the page is still starting: nothing was pressed then.
    if (options && view === mode) { box.focus({ preventScroll: true }); }
  }
  function appendStartOver(parent) {
    var holder = el("p", null, "again"), button = el("button", "Check another request", "link");
    button.type = "button";
    button.addEventListener("click", function () { forget("reported"); lastAsked.reported = null; resetReported(); (lookupForm.hidden ? describedCombo.input : referenceInput).focus(); });
    holder.appendChild(button); parent.appendChild(holder);
  }

  function drawDetails(blocks) {
    var details = el("details", null, "more");
    details.appendChild(el("summary", "More detail"));
    blocks.forEach(function (block) {
      var part = el("div", null, "block");
      part.appendChild(el("h3", block.title));
      if (block.type === "text") { part.appendChild(el("p", block.text)); }
      else {
        var rows = el("ul", null, "rows");
        (block.rows || []).forEach(function (row) {
          var item = el("li");
          if (block.type === "chances") {
            item.appendChild(el("span", row.label)); item.appendChild(el("span", row.text, "value"));
            if (row.note) { item.appendChild(el("span", row.note, "note")); }
          } else { item.appendChild(el("span", row[0])); item.appendChild(el("span", row[1], "value")); }
          rows.appendChild(item);
        });
        part.appendChild(rows);
      }
      details.appendChild(part);
    });
    return details;
  }

  function drawAnswer(view, body, context, question) {
    var answer = body.answer, box = resultBox[view];
    clear(box);
    var card = el("article", null, "answer tone-" + answer.tone + " kind-" + answer.kind);
    card.tabIndex = -1;
    card.setAttribute("aria-label", "Answer");
    var request = body.request && body.request.issue ? body.request : null;
    var eyebrow = context.eyebrow;
    if (question.kind === "lookup" && request) { eyebrow = request.issue + " · " + question.reference; }
    card.appendChild(el("p", eyebrow, "eyebrow"));
    card.appendChild(el("h2", answer.headline, "headline" + (answer.headline.length > 26 ? " sentence" : "")));
    if (answer.assessment) { card.appendChild(el("p", answer.assessment, "assessment")); }
    var sentences = el("div", null, "sentences");
    (answer.sentences || []).forEach(function (sentence) { sentences.appendChild(el("p", sentence)); });
    card.appendChild(sentences);
    (answer.caveats || []).forEach(function (caveat) { card.appendChild(el("p", caveat, "caveat")); });

    // "I haven't reported it yet": the neighborhood is offered only where it would change the line above.
    if (question.kind === "new" && body.refine && body.refine.neighborhood) {
      if (body.refine.neighborhood.offered || question.neighborhood) { card.appendChild(neighborhoodChoice(question)); }
      else if (answer.kind === "new_request") { card.appendChild(el("p", "This estimate is the same in every neighborhood.", "same-everywhere")); }
    }

    if (request && request.facts && request.facts.length) {
      var facts = el("dl", null, "facts");
      request.facts.forEach(function (row) {
        var line = el("div"); line.appendChild(el("dt", row[0])); line.appendChild(el("dd", row[1])); facts.appendChild(line);
      });
      card.appendChild(facts);
    }

    var next = el("div", null, "next");
    (body.next || []).forEach(function (step, i) {
      if (step.url) { next.appendChild(officialLink(step.label, step.url, i > 0)); }
      else if (step.action === "describe" && features().open_requests !== "off") { next.appendChild(describeButton()); }
      else if (step.action === "planning") { next.appendChild(planningButton(step.label, i > 0)); }
    });
    if (next.firstChild) { card.appendChild(next); }
    if (body.next_note) { card.appendChild(el("p", body.next_note, "next-note")); }
    if (answer.details && answer.details.length) { card.appendChild(drawDetails(answer.details)); }

    box.appendChild(card);
    if (view === "reported") { appendStartOver(box); }
    var select = context.keepFocusOnNeighborhood ? card.querySelector("#neighborhood-select") : null;
    if (select) {
      // The neighborhood was changed with the keyboard, which may go on to the next one. Keep the focus where it was
      // and say the new answer aloud instead of moving to it.
      select.focus({ preventScroll: true });
      announce(view, "Updated. " + answer.headline + ".");
    } else {
      card.focus({ preventScroll: true });
      if (card.scrollIntoView) { card.scrollIntoView({ block: "nearest" }); }
    }
  }

  function neighborhoodChoice(question) {
    var holder = el("div", null, "refine"), label = el("label", "Narrow it to a neighborhood (optional)"), select = el("select");
    select.id = "neighborhood-select"; label.htmlFor = select.id;
    var anywhere = el("option", "Anywhere in Boston"); anywhere.value = ""; select.appendChild(anywhere);
    ((options && options.neighborhoods) || []).forEach(function (name) { var option = el("option", name); option.value = name; select.appendChild(option); });
    select.value = question.neighborhood || "";
    // A new neighborhood is a new question. The old answer goes at once and the new one is asked for.
    select.addEventListener("change", function () { askPlanning(question.service, select.value, true); });
    holder.appendChild(label); holder.appendChild(select);
    return holder;
  }

  // ---- for a host that reloads the page under the visitor (a preview that is republished) ------
  // What may be kept across such a reload: which half was open, and the issue type and neighborhood chosen for a
  // request not yet made. Never a request number, and never anything about a request that exists.
  var toRestore = null;
  function restore(kept) {
    if (!kept || kept.mode !== "planning") { return; }
    if (!options) { toRestore = kept; return; }
    toRestore = null;
    if (mode !== "planning") { goPlanning(); showMode("planning", false); }
    if (kept.service && findService(kept.service)) { planningCombo.set(kept.service); askPlanning(kept.service, kept.neighborhood || ""); }
  }
  window.B311_PAGE = {
    snapshot: function () { return { mode: mode, service: planning.service, neighborhood: planning.neighborhood }; },
    restore: restore,
    again: function () { askAgain(mode); }       // ask the question on the screen once more: a preview uses it after switching between two wordings
  };

  // ---- start -----------------------------------------------------------------------------------
  // A browser may put back what was typed before a reload. The page starts from nothing instead,
  // so that what the fields show and what this script believes are the same thing.
  resetReported(); resetPlanning();
  showMode(modeFromAddress(), false);
  loadOptions();
})();
