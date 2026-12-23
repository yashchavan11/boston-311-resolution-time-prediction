/* Boston 311 closure estimate: page logic.
   All text from the server is inserted with textContent, never as HTML. */
(function () {
  "use strict";

  // The API may live on another host than this page (window.B311_CONFIG, static/config.js), and that host may be asleep.
  var API = ((window.B311_CONFIG && window.B311_CONFIG.apiBase) || "") + "/api/v1";
  var EXAMPLE = { service: "Street Light Outage", neighborhood: "Dorchester" };
  var ATTEMPT_MS = 15000;        // how long one request may take
  var PATIENCE_MS = 100000;      // how long to keep trying: a sleeping host needs about a minute to start
  var OPTIONS_KEY = "b311-options-v1";

  var form = document.getElementById("estimate-form");
  var input = document.getElementById("service-input");
  var list = document.getElementById("service-list");
  var serviceError = document.getElementById("service-error");
  var nbhd = document.getElementById("neighborhood-select");
  var submit = document.getElementById("submit-button");
  var exampleButton = document.getElementById("example-button");
  var statusBox = document.getElementById("status");
  var result = document.getElementById("result");
  var staleBanner = document.getElementById("stale-banner");
  var whenText = document.getElementById("when-text");

  var services = [];      // [{name, status, horizons, ...}]
  var visible = [];       // options currently shown in the list
  var active = -1;        // index of the highlighted option
  var lastRequest = null;

  function el(tag, text, className) {
    var node = document.createElement(tag);
    if (text !== undefined && text !== null) { node.textContent = text; }
    if (className) { node.className = className; }
    return node;
  }

  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }

  // A copy of the site that is not the public one (a staging copy) says so at the top of the page.
  var siteNotice = window.B311_CONFIG && window.B311_CONFIG.notice;
  if (siteNotice) {
    var noticeBar = el("p", siteNotice, "banner banner-warn");
    noticeBar.setAttribute("role", "note");
    document.getElementById("main").insertBefore(noticeBar, document.getElementById("main").firstChild);
  }

  // ---- time -------------------------------------------------------------
  function bostonNowText() {
    try {
      return new Intl.DateTimeFormat("en-US", {
        timeZone: "America/New_York", weekday: "short", day: "numeric", month: "short", hour: "numeric", minute: "2-digit"
      }).format(new Date());
    } catch (e) { return "now"; }
  }
  function tick() { whenText.textContent = "now, " + bostonNowText(); }
  tick(); setInterval(tick, 30000);

  function formatDateTime(isoLocal) {
    // The server sends Boston wall-clock time without an offset. Format the parts directly.
    var m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(isoLocal || "");
    if (!m) { return isoLocal || ""; }
    var months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    var hour = parseInt(m[4], 10), suffix = hour >= 12 ? "pm" : "am";
    var h12 = hour % 12 === 0 ? 12 : hour % 12;
    return parseInt(m[3], 10) + " " + months[parseInt(m[2], 10) - 1] + " " + m[1] + ", " + h12 + ":" + m[5] + " " + suffix;
  }

  // ---- wording ----------------------------------------------------------
  function inTen(p) {
    if (p >= 0.95) { return "Almost all"; }
    if (p <= 0.05) { return "Very few"; }
    var n = Math.round(p * 10);
    if (n <= 0) { n = 1; }
    if (n >= 10) { n = 9; }
    return "About " + n + " in 10";
  }
  function duration(days) {
    if (days === null || days === undefined) { return null; }
    var hours = days * 24;
    if (hours < 1) { return "under an hour"; }
    if (hours < 20) { var h = Math.round(hours); return "about " + h + (h === 1 ? " hour" : " hours"); }
    if (days < 1.25) { return "about a day"; }
    if (days < 10) { var d = Math.round(days * 2) / 2; return "about " + d + " days"; }
    return "about " + Math.round(days) + " days";
  }
  function horizonLabel(days) { return "Within " + days + (days === 1 ? " day" : " days"); }
  function percent(p) { return Math.round(p * 100) + "%"; }

  // ---- status region ----------------------------------------------------
  function setStatus(text, busy) {
    clear(statusBox);
    if (!text) { return; }
    statusBox.appendChild(el("p", text, busy ? "busy" : ""));
  }
  function showProblem(message, retry) {
    clear(statusBox);
    var box = el("div", null, "problem");
    box.setAttribute("role", "alert");
    box.appendChild(el("p", message));
    if (retry) {
      var button = el("button", "Try again");
      button.type = "button";
      button.addEventListener("click", retry);
      box.appendChild(button);
    }
    statusBox.appendChild(box);
  }

  // ---- combobox ---------------------------------------------------------
  function matches(query) {
    var q = query.trim().toLowerCase();
    var ranked = services.filter(function (s) { return !q || s.name.toLowerCase().indexOf(q) !== -1; });
    ranked.sort(function (a, b) {
      var as = a.name.toLowerCase().indexOf(q) === 0 ? 0 : 1, bs = b.name.toLowerCase().indexOf(q) === 0 ? 0 : 1;
      if (as !== bs) { return as - bs; }
      return a.name.localeCompare(b.name);
    });
    return ranked;
  }
  function openList() {
    visible = matches(input.value);
    clear(list);
    if (!visible.length) {
      var none = el("li", "No matching issue type. Try a shorter word.", "empty");
      none.setAttribute("role", "presentation");
      list.appendChild(none);
    }
    visible.forEach(function (service, i) {
      var option = el("li", service.name);
      option.id = "service-option-" + i;
      option.setAttribute("role", "option");
      option.setAttribute("aria-selected", "false");
      if (service.status === "limited") { option.appendChild(el("span", "recent counts only", "tag")); }
      if (service.status === "unsupported") { option.appendChild(el("span", "no estimate yet", "tag")); }
      option.addEventListener("mousedown", function (event) { event.preventDefault(); choose(i); });
      list.appendChild(option);
    });
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    setActive(-1);
  }
  function closeList() {
    list.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
    active = -1;
  }
  function setActive(i) {
    var options = list.querySelectorAll('[role="option"]');
    for (var k = 0; k < options.length; k++) { options[k].setAttribute("aria-selected", k === i ? "true" : "false"); }
    active = i;
    if (i >= 0 && options[i]) {
      input.setAttribute("aria-activedescendant", options[i].id);
      options[i].scrollIntoView({ block: "nearest" });
    } else {
      input.removeAttribute("aria-activedescendant");
    }
  }
  function choose(i) {
    if (i < 0 || i >= visible.length) { return; }
    input.value = visible[i].name;
    clearServiceError();
    closeList();
  }
  input.addEventListener("input", function () { clearServiceError(); openList(); });
  input.addEventListener("focus", function () { if (services.length) { openList(); } });
  input.addEventListener("blur", function () { setTimeout(closeList, 100); });
  input.addEventListener("keydown", function (event) {
    var open = !list.hidden;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (!open) { openList(); }
      if (visible.length) { setActive(Math.min(active + 1, visible.length - 1)); }
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      if (open && visible.length) { setActive(Math.max(active - 1, 0)); }
    } else if (event.key === "Home" && open && visible.length) {
      event.preventDefault(); setActive(0);
    } else if (event.key === "End" && open && visible.length) {
      event.preventDefault(); setActive(visible.length - 1);
    } else if (event.key === "Enter" && open && active >= 0) {
      event.preventDefault(); choose(active);
    } else if (event.key === "Escape" && open) {
      event.preventDefault(); closeList();
    }
  });

  function findService(name) {
    var wanted = name.trim().toLowerCase();
    for (var i = 0; i < services.length; i++) { if (services[i].name.toLowerCase() === wanted) { return services[i]; } }
    return null;
  }
  function showServiceError(message) {
    serviceError.textContent = message; serviceError.hidden = false; input.setAttribute("aria-invalid", "true");
  }
  function clearServiceError() {
    serviceError.textContent = ""; serviceError.hidden = true; input.removeAttribute("aria-invalid");
  }

  // ---- talking to the API ------------------------------------------------
  // One request with a time limit. Resolves with {status, body, retryAfter}. Rejects with {kind}:
  // "offline", "timeout", "network", or "not-json" (a host's own "starting up" page instead of an answer).
  function request(url) {
    return new Promise(function (resolve, reject) {
      var controller = window.AbortController ? new AbortController() : null;
      var done = false;
      var timer = setTimeout(function () { if (done) { return; } done = true; if (controller) { controller.abort(); } reject({ kind: "timeout" }); }, ATTEMPT_MS);
      fetch(url, { headers: { Accept: "application/json" }, signal: controller ? controller.signal : undefined })
        .then(function (response) {
          if ((response.headers.get("Content-Type") || "").indexOf("json") === -1) { throw { kind: "not-json", status: response.status }; }
          return response.json().then(function (body) {
            if (done) { return; }
            done = true; clearTimeout(timer);
            resolve({ status: response.status, body: body, retryAfter: response.headers.get("Retry-After") });
          });
        })
        .catch(function (problem) {
          if (done) { return; }
          done = true; clearTimeout(timer);
          reject(problem && problem.kind ? problem : { kind: navigator.onLine === false ? "offline" : "network" });
        });
    });
  }

  // Keep asking while the service is starting. A sleeping host answers nothing, or 502/503, or its own waiting page.
  // ``waiting(seconds)`` is called before each new try. Gives up after PATIENCE_MS, or at once when the device is offline.
  function patiently(url, waiting) {
    var started = Date.now(), tries = 0;
    function again() {
      tries += 1;
      return request(url).then(function (reply) {
        if (reply.status === 502 || reply.status === 503 || reply.status === 504) { throw { kind: "starting", status: reply.status }; }
        return reply;
      }).catch(function (problem) {
        var elapsed = Date.now() - started;
        if (problem.kind === "offline" || elapsed > PATIENCE_MS) { problem.waitedSeconds = Math.round(elapsed / 1000); throw problem; }
        waiting(Math.round(elapsed / 1000));
        return new Promise(function (resolve) { setTimeout(resolve, Math.min(1500 + tries * 1000, 6000)); }).then(again);
      });
    }
    return again();
  }

  function wakingText(seconds) {
    return "The estimate service is waking up. It sleeps when nobody has used it for a while and takes about a minute to start. Waiting: " +
      (seconds < 5 ? "a few seconds" : "about " + (Math.round(seconds / 5) * 5) + " seconds") + ".";
  }
  function failureText(problem) {
    if (problem.kind === "offline") { return "You appear to be offline. Check your connection, then try again."; }
    return "The estimate service did not answer" + (problem.waitedSeconds ? " after " + problem.waitedSeconds + " seconds" : "") +
      ". It may be down. You can try again, or use the City's own service below.";
  }

  // ---- loading the options ---------------------------------------------
  function useOptions(data) {
    services = data.services || [];
    while (nbhd.options.length > 1) { nbhd.remove(1); }
    (data.neighborhoods || []).forEach(function (name) {
      var option = el("option", name); option.value = name; nbhd.appendChild(option);
    });
    var example = findService(EXAMPLE.service);
    exampleButton.hidden = !(example && example.status === "supported" && (data.neighborhoods || []).indexOf(EXAMPLE.neighborhood) !== -1);
    submit.disabled = false;
  }
  function remembered() {
    // The list of issue types from the last visit, kept in this browser so the form appears at once. It is a public list,
    // not anything the visitor chose.
    try { return JSON.parse(window.localStorage.getItem(OPTIONS_KEY)); } catch (e) { return null; }
  }
  function remember(data) {
    try {
      window.localStorage.setItem(OPTIONS_KEY, JSON.stringify({ services: data.services.map(function (s) { return { name: s.name, status: s.status }; }),
                                                               neighborhoods: data.neighborhoods }));
    } catch (e) { /* private browsing or storage full: the page works without it */ }
  }
  function loadOptions() {
    var kept = remembered();
    if (kept && kept.services && kept.services.length) { useOptions(kept); setStatus(""); }
    else { submit.disabled = true; setStatus("Loading the list of issue types…", true); }
    patiently(API + "/options", function (seconds) { if (!services.length) { setStatus(wakingText(seconds), true); } })
      .then(function (reply) {
        if (reply.status !== 200) { throw { kind: "refused", status: reply.status }; }
        useOptions(reply.body); remember(reply.body);
        if (!lastRequest) { setStatus(""); }
      })
      .catch(function (problem) {
        if (services.length) { return; }          // the form still works from the remembered list; asking for an estimate will say what is wrong
        showProblem(problem.kind === "refused" ? "The list of issue types could not be loaded." : failureText(problem), loadOptions);
      });
  }

  // ---- asking for an estimate ------------------------------------------
  function ask(serviceName, neighborhood) {
    var mine = { service: serviceName, neighborhood: neighborhood };
    lastRequest = mine;
    result.hidden = true;
    submit.disabled = true;
    form.setAttribute("aria-busy", "true");
    setStatus("Working out the estimate…", true);
    var url = API + "/predictions?service=" + encodeURIComponent(serviceName);
    if (neighborhood) { url += "&neighborhood=" + encodeURIComponent(neighborhood); }
    function finished() { submit.disabled = false; form.removeAttribute("aria-busy"); }
    patiently(url, function (seconds) { if (lastRequest === mine) { setStatus(wakingText(seconds), true); } })
      .then(function (reply) {
        if (lastRequest !== mine) { return; }      // the visitor asked for something else in the meantime
        finished();
        if (reply.status === 200) { render(reply.body); return; }
        var message = (reply.body && reply.body.error && reply.body.error.message) || "The estimate could not be produced.";
        if (reply.status === 429) {
          message = "Too many requests from this connection. Please wait" + (reply.retryAfter ? " about " + reply.retryAfter + " seconds" : " a moment") + " and try again.";
        }
        if (reply.status === 422 && reply.body.error && reply.body.error.field === "service") {
          setStatus(""); showServiceError("Choose an issue type from the list."); input.focus(); return;
        }
        showProblem(message, reply.status >= 500 || reply.status === 429 ? retryLast : null);
      })
      .catch(function (problem) {
        if (lastRequest !== mine) { return; }
        finished();
        showProblem(failureText(problem), retryLast);
      });
  }
  function retryLast() { if (lastRequest) { ask(lastRequest.service, lastRequest.neighborhood); } }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    closeList();
    var service = findService(input.value);
    if (!input.value.trim()) { showServiceError("Enter an issue type, then choose one from the list."); input.focus(); return; }
    if (!service) { showServiceError("That issue type is not in the list. Choose one of the suggestions."); input.focus(); openList(); return; }
    input.value = service.name;
    ask(service.name, nbhd.value);
  });
  exampleButton.addEventListener("click", function () {
    input.value = EXAMPLE.service; nbhd.value = EXAMPLE.neighborhood; clearServiceError();
    ask(EXAMPLE.service, EXAMPLE.neighborhood);
  });

  // ---- showing the answer ------------------------------------------------
  function render(data) {
    setStatus("");
    var headline = document.getElementById("headline");
    var horizons = document.getElementById("horizons");
    var horizonsBlock = document.getElementById("horizons-block");
    var typical = document.getElementById("typical-block");
    var kindsBlock = document.getElementById("kinds-block");
    var notesBlock = document.getElementById("notes-block");
    var notes = document.getElementById("notes");
    var evidence = document.getElementById("evidence-list");
    var sofarBlock = document.getElementById("sofar-block");
    var sofar = document.getElementById("sofar");
    clear(horizons); clear(typical); clear(notes); clear(evidence); clear(sofar);
    sofarBlock.hidden = true;

    var where = data.request.neighborhood ? " in " + data.request.neighborhood : " in Boston";
    document.getElementById("result-heading").textContent = data.request.service + where;

    if (data.data_is_stale) {
      staleBanner.textContent = "The City data behind these estimates was last updated " + formatDateTime(data.data_cutoff_boston_time) + ", which is older than usual. Recent changes are not reflected.";
      staleBanner.hidden = false;
    } else { staleBanner.hidden = true; }

    if (!data.estimate) {
      horizonsBlock.hidden = true;
      var seen = data.what_happened_so_far || [];
      if (data.status === "limited" && seen.length) {
        headline.textContent = data.held_back_after_accuracy_check
          ? "No forecast is shown for this issue type, because its forecasts missed the last accuracy check. Here is what has happened to recent cases."
          : "This issue type is too new for a forecast. Here is what has happened to recent cases so far.";
        seen.forEach(function (count) {
          sofar.appendChild(el("li", count.closed.toLocaleString("en-US") + " of the " + count.of.toLocaleString("en-US") + " recent cases that are at least " +
            count.days + (count.days === 1 ? " day" : " days") + " old were closed within " + count.days + (count.days === 1 ? " day." : " days.")));
        });
        sofarBlock.hidden = false;
      } else if (data.status === "unavailable") {
        headline.textContent = "No forecast is shown right now because the City's data has not updated for several days.";
      } else {
        headline.textContent = "There is not enough evidence to give an estimate for this issue type yet.";
      }
    } else {
      var points = data.estimate.closed_within;
      var pick = points[points.length - 1];
      points.forEach(function (point) { if (point.days === 7) { pick = point; } });
      headline.textContent = inTen(pick.probability) + " cases like this are closed within " + pick.days + (pick.days === 1 ? " day." : " days.");
      horizonsBlock.hidden = false;
      points.forEach(function (point) {
        var item = el("li");
        item.appendChild(el("span", horizonLabel(point.days)));
        var meter = document.createElement("meter");
        meter.min = 0; meter.max = 1; meter.value = point.probability;
        meter.setAttribute("aria-label", horizonLabel(point.days) + ": " + percent(point.probability) + (point.validation ? ". " + point.validation : ""));
        meter.textContent = percent(point.probability);
        item.appendChild(meter);
        item.appendChild(el("span", percent(point.probability), "pct"));
        // A figure that has not been checked on reserved cases says so right under its own bar.
        if (point.validation) { item.appendChild(el("span", point.validation, "caveat")); }
        horizons.appendChild(item);
      });
      var typicalText = duration(data.estimate.typical_days);
      if (typicalText) { typical.appendChild(el("p", "Typical time until closed: " + typicalText + ".")); }
      var low = duration(data.estimate.range_days.low), high = duration(data.estimate.range_days.high);
      var longest = data.estimate.longest_horizon_days;
      if (low && high) {
        typical.appendChild(el("p", "About 8 in 10 similar cases close between " + low.replace("about ", "") + " and " + high.replace("about ", "") + "."));
      } else if (low) {
        typical.appendChild(el("p", "Most take longer than " + low.replace("about ", "") + ", and more than 1 in 10 were still open after " + longest + " days."));
      }
    }

    var kinds = data.closure_kinds;
    if (kinds && kinds.closed_cases) {
      var parts = [];
      if (kinds.resolved >= 0.005) { parts.push(percent(kinds.resolved) + " were marked Resolved"); }
      if (kinds.noted >= 0.005) { parts.push(percent(kinds.noted) + " were marked Noted, which means acknowledged with no work recorded"); }
      if (kinds.transferred >= 0.005) { parts.push(percent(kinds.transferred) + " were passed to another team, which this estimate does not count as closed"); }
      if (kinds.not_stated >= 0.005) { parts.push(percent(kinds.not_stated) + " gave no reason"); }
      document.getElementById("kinds-text").textContent = "Of " + kinds.closed_cases.toLocaleString("en-US") + " recent cases the City marked as closed: " + parts.join("; ") + ".";
      kindsBlock.hidden = false;
    } else { kindsBlock.hidden = true; }

    // A label already shown under its own bar is not repeated in the list of notes.
    var underBars = ((data.estimate && data.estimate.closed_within) || []).map(function (point) { return point.validation; });
    var shownNotes = (data.notes || []).filter(function (note) { return underBars.indexOf(note) === -1; });
    shownNotes.forEach(function (note) { notes.appendChild(el("li", note)); });
    notesBlock.hidden = !shownNotes.length;

    function row(label, value) {
      if (value === null || value === undefined || value === "") { return; }
      evidence.appendChild(el("dt", label)); evidence.appendChild(el("dd", String(value)));
    }
    var ev = data.evidence || {};
    row("Cases of this type on record", ev.cases_on_record !== undefined ? Number(ev.cases_on_record).toLocaleString("en-US") : null);
    row("In the City's new system since", ev.on_record_since);
    row("Opened in the last 28 days", ev.opened_last_28_days);
    row("Open right now", ev.open_now);
    row("City data current to", formatDateTime(data.data_cutoff_boston_time) + " (Boston time)");
    row("Model version", data.model_version);
    row("Estimate made", formatDateTime(data.answered_at_boston_time) + " (Boston time)");

    result.hidden = false;
    result.focus();
  }

  loadOptions();
})();
