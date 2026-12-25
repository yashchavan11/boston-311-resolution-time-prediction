/* A question is either a named example, an open issue with a filing date,
   or a new filing. Nothing selected here is persisted. The server owns
   eligibility, clocks and every estimate. */
(function () {
  "use strict";

  // Keep the name, accessible description and polite update in sync with
  // the visible result. Exclude the folded details and the separate actions.
  function describeAnswer(view, card) {
    var subject = card.querySelector(".eyebrow");
    var headline = card.querySelector(".headline");
    var context = Array.from(card.querySelectorAll(".status-line, .sentences p, .caveat, .stamp"));
    var labels = [];
    if (subject) { subject.id = view + "-subject"; labels.push(subject); }
    headline.id = view + "-headline";
    labels.push(headline);
    card.setAttribute("aria-labelledby", labels.map(function (node) { return node.id; }).join(" "));
    if (context.length) {
      var ids = context.map(function (node, i) {
        node.id = view + "-context-" + i;
        return node.id;
      });
      card.setAttribute("aria-describedby", ids.join(" "));
    }
    return labels.concat(context).map(function (node) {
      var text = node.textContent.trim();
      return text + (/[.?!]$/.test(text) ? "" : ".");
    }).join(" ");
  }

  function canRefine(places, refinement, selected) {
    return !!(Array.isArray(places) && places.length && refinement && (refinement.offered || selected));
  }

  function evidenceCopy(data, config) {
    var example = data ? data.data_origin === "example" : config.fixture === true || config.recorded === true;
    var banner = config.notice || "";
    if (example && !/made-up|invented/i.test(banner)) {
      banner = "Preview with made-up requests and estimates" + (banner ? " · " + banner : "");
    }
    return {
      example: example,
      banner: banner,
      footer: example ? "This demo uses invented data. It never checks or files a real request."
        : data ? "Source · Analyze Boston 311 records" : "We don’t file requests or check real case numbers."
    };
  }

  function filingEvidence(body) {
    // Always read the update on this answer. The initial catalog may predate a refresh or rollback.
    var source = body.source;
    if (source.is_future) {
      return { warning: "We can’t verify the update time for these records.", stamp: "", generated: "" };
    }
    var example = body.data_origin === "example";
    var stamp = (example ? "Example records through " : "City records through ") + momentText(source.updated_boston_time) + " Boston time";
    var stale = source.is_stale && !source.is_expired;
    return {
      warning: stale ? "These records are older than usual. Recent changes may be missing." : "",
      stamp: stamp,
      generated: body.answered_at_boston_time && body.answer.kind === "new_request" ?
        "Estimate calculated " + momentText(body.answered_at_boston_time) + " Boston time." : ""
    };
  }

  function filingDetails(details, info, example) {
    var blocks = [];
    details.forEach(function (block) {
      if (info.warning && (block.text === "The City's records behind this are older than usual." ||
                           block.text === "These example records are older than usual.")) { return; }
      if (example && block.type === "text" && block.text.indexOf("This estimate comes from the City's public records") === 0) {
        blocks.push({ type: "text", text: "This example uses invented records. It cannot predict a real request." });
      } else { blocks.push(block); }
    });
    if (info.generated) {
      var index = blocks.findIndex(function (block) { return block.type === "link"; });
      blocks.splice(index === -1 ? blocks.length : index, 0, {type: "text", text: info.generated});
    }
    return blocks;
  }

  // These helpers can be tested with invented text nodes without loading a page.
  if (typeof window === "undefined" && typeof module === "object" && module.exports) {
    module.exports = { describeAnswer: describeAnswer, canRefine: canRefine, evidenceCopy: evidenceCopy,
                       filingEvidence: filingEvidence, filingDetails: filingDetails };
    return;
  }

  var Core = window.B311Core;
  var CONFIG = window.B311_CONFIG || {};
  var transport = CONFIG.transport || Core.fetchTransport((CONFIG.apiBase || "") + "/api/v1");
  var asker = Core.createAsker({ transport: transport });           // the one question a resident is waiting on
  var lists = Core.createAsker({ transport: transport });           // the page's own needs: the lists of issue types
  var extras = Core.createAsker({ transport: transport });          // and the sample numbers, where offered
  var TRACKER = "https://311.boston.gov/";
  var METHODOLOGY = document.getElementById("method-link").getAttribute("href");      // the page about the method: a preview keeps it at another address

  var main = document.getElementById("main");
  var modeLinks = { reported: document.getElementById("mode-reported"), planning: document.getElementById("mode-planning") };
  var sections = { reported: document.getElementById("reported"), planning: document.getElementById("planning") };
  var statusBox = { reported: document.getElementById("reported-status"), planning: document.getElementById("planning-status") };
  var resultBox = { reported: document.getElementById("reported-result"), planning: document.getElementById("planning-result") };
  var reportedAsk = document.getElementById("reported-ask");
  var sampleArea = document.getElementById("sample-area");
  var sampleList = document.getElementById("sample-list");
  var otherSamples = document.getElementById("other-samples");
  var sampleError = document.getElementById("sample-error");
  var backExamples = document.getElementById("back-examples");
  var title = document.getElementById("reported-title");
  var intro = document.getElementById("page-question");
  var lede = document.getElementById("intro-text");
  var notice = document.getElementById("site-notice");
  var noNumber = document.getElementById("no-number");
  var noNumberButton = document.getElementById("no-number-button");
  var describeForm = document.getElementById("describe-form");
  var reportedOn = document.getElementById("reported-on");
  var reportedOnError = document.getElementById("reported-on-error");
  var reportedAtField = document.getElementById("reported-at-field");
  var reportedAt = document.getElementById("reported-at");
  var reportedAtError = document.getElementById("reported-at-error");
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
    var copy = label.replace(/Boston 311/g, "Boston\u00a0311");
    var link = el("a", copy, "button" + (secondary ? " secondary" : ""));
    link.setAttribute("aria-label", label);
    if (!secondary) {
      var arrow = el("span", "↗", "action-arrow");
      arrow.setAttribute("aria-hidden", "true");
      link.appendChild(arrow);
    }
    // This preview never constructs a link from a visitor's input.
    link.href = url === "https://www.boston.gov/departments/boston-311" ? url : TRACKER;
    link.rel = "noopener noreferrer"; link.referrerPolicy = "no-referrer";
    return link;
  }

  function introduction() {
    var reported = mode === "reported";
    var enabled = features().open_requests === "counted" || features().lookup === "synthetic";
    intro.textContent = !reported ? "How long might it take?" : enabled ? "Is this wait normal?" : "Already filed a request?";
    var evidence = evidenceCopy(options, CONFIG);
    lede.textContent = !reported ? (evidence.example
      ? "Explore a made-up estimate for a new request. A closed case doesn’t always mean the issue was fixed."
      : "See when the City might mark a new request closed. Closing the case doesn’t always mean the issue was fixed.")
      : enabled ? "Compare your wait with similar 311 requests that were still open after the same amount of time."
      : "The City’s tracker has the latest status. You can also estimate a wait here before you file.";
    notice.textContent = evidence.banner;
    notice.hidden = !evidence.banner;
    document.getElementById("footer-data").textContent = evidence.footer;
  }

  // ---- the issue-type field: type to search, choose from the list ----------------------------
  function combo(prefix, onChoose, onEdit) {
    var input = document.getElementById(prefix + "-input");
    var list = document.getElementById(prefix + "-list");
    var error = document.getElementById(prefix + "-error");
    var feedback = document.getElementById(prefix + "-feedback");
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
      feedback.textContent = visible.length ? visible.length + (visible.length === 1 ? " issue type." : " issue types.") + " Use the arrow keys, then Enter." : "No matching issue type.";
      if (!visible.length) {
        var none = el("li", "No matching issue type. Try a shorter word.", "empty");
        none.setAttribute("role", "presentation");
        list.appendChild(none);
      }
      visible.forEach(function (service, i) {
        var option = el("li", service.name);
        option.id = prefix + "-option-" + i;
        option.setAttribute("role", "option"); option.setAttribute("aria-selected", "false");
        if (prefix === "service" && service.status !== "supported") { option.appendChild(el("span", "no estimate available", "tag")); }
        option.addEventListener("mousedown", function (event) { event.preventDefault(); });
        option.addEventListener("click", function () { choose(i); });
        list.appendChild(option);
      });
      list.hidden = false; input.setAttribute("aria-expanded", "true");
      setActive(-1);
    }
    function close() {
      feedback.textContent = ""; list.hidden = true; input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant"); active = -1;
    }
    function choose(i) {
      if (i < 0 || i >= visible.length) { return; }
      set(visible[i].name); close();
      onChoose(chosen);
    }
    function set(name) { chosen = name; input.value = name; fieldError(error, input, ""); }
    // Enter also accepts a fully typed catalog match.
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
    input.addEventListener("click", function () { if (options && list.hidden) { open(); } });
    input.addEventListener("blur", function () {
      setTimeout(function () { if (document.activeElement !== input) { close(); } }, 120);
    });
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
  var describedCombo = combo("described-service", function () { manualEdited(); }, manualEdited);
  function manualEdited() {
    if (lastAsked.reported) { forget("reported"); reportedAsk.hidden = false; }
  }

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
    asker.cancel(); lastAsked[view] = null;
    main.classList.remove("has-result");
    sections[view].classList.remove("answered");
    clear(statusBox[view]); clear(resultBox[view]);
    resultBox[view].removeAttribute("aria-busy");
  }
  function restoreForm(view, focus) {
    main.classList.remove("has-result");
    sections[view].classList.remove("answered");
    if (view === "reported") {
      reportedAsk.hidden = false;
      if (focus) { (describeForm.hidden ? sampleList.querySelector("button") || title : describedCombo.input).focus(); }
    } else if (focus) { planningCombo.input.focus(); }
  }
  function resetReported() {
    describeForm.reset(); describedCombo.reset();
    fieldError(reportedOnError, reportedOn, "");
    samples.open = false;
    showTimeField();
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
    introduction();
    if (focus) {
      var target = options ? document.getElementById(mode + "-title") : modeLinks[mode];
      target.focus({ preventScroll: true });
      window.scrollTo(0, 0);
    }
  }
  function modeFromAddress() { return window.location.hash === "#planning" ? "planning" : "reported"; }
  window.addEventListener("hashchange", function () {
    if (["", "#reported", "#planning"].includes(window.location.hash)) { showMode(modeFromAddress(), true); }
  });
  Object.keys(modeLinks).forEach(function (name) {
    modeLinks[name].addEventListener("click", function (event) {
      if (name === mode) { event.preventDefault(); showMode(name, true); }
    });
  });

  function setDescribeOpen(open) {
    var examples = features().lookup === "synthetic" && !!(options && options.synthetic);
    var describeOn = features().open_requests === "counted" && !!(options && options.synthetic);
    var show = describeOn && (open || !examples);
    sampleArea.hidden = !examples || show;
    describeForm.hidden = !show;
    noNumber.hidden = show || !describeOn;
    noNumberButton.setAttribute("aria-expanded", String(show));
    backExamples.hidden = !examples || !show;
    reportedOff.hidden = examples || describeOn;
    title.textContent = show ? "Compare an open request" : examples ? "Try an example" : "Check your status";
  }

  function loadOptions() {
    main.removeAttribute("data-issue-types");
    main.removeAttribute("data-resident-interface");
    main.setAttribute("data-state", "loading"); setLoading("Getting things ready…");
    lists.ask({ kind: "options" }, {
      onWaiting: function (info) { if (info.waking) { main.setAttribute("data-state", "waking"); setLoading(wakingText(info.seconds)); } },
      onReply: function (reply) {
        if (reply.status !== 200 || !Core.validCatalog(reply.body, CONFIG.fixture === true || CONFIG.recorded === true)) {
          loadFailed({ kind: "mismatch" }); return;
        }
        var data = options = reply.body;
        ["reported", "planning"].forEach(function (view) { clear(statusBox[view]); clear(resultBox[view]); });
        reportedAsk.hidden = false; planningForm.hidden = false;
        main.setAttribute("data-state", "ready");
        main.setAttribute("data-resident-interface", data.resident_interface);
        main.setAttribute("data-issue-types", String(data.services.length));
        setDescribeOpen(false);
        introduction();
        reportedOn.max = today();
        reportedOn.min = CONFIG.earliestDay || relativeDate(730);
        if (CONFIG.recorded) {
          reportedAt.step = "3600";
          document.getElementById("reported-at-hint").textContent = "This saved demo has whole hours for today and yesterday only.";
        }
        var listed = document.getElementById("common-list");
        clear(listed);
        (data.common_services || []).forEach(function (name) {
          var item = el("li"), button = el("button", name);
          button.type = "button";
          button.addEventListener("click", function () { planningCombo.set(name); planningCombo.close(); askPlanning(name, ""); });
          item.appendChild(button); listed.appendChild(item);
        });
        showShortcuts(true);
        if (!sampleArea.hidden) { loadSamples(); }
      },
      onFailed: loadFailed
    });
  }
  function setLoading(text) {
    ["reported", "planning"].forEach(function (view) { clear(statusBox[view]); statusBox[view].appendChild(el("p", text, "busy")); });
    // The official tracker needs no API, even while the estimate host sleeps.
    setDescribeOpen(false);
    reportedAsk.hidden = false; planningForm.hidden = true;
  }
  function loadFailed(problem) {
    main.setAttribute("data-state", "failed");
    ["reported", "planning"].forEach(function (view) {
      clear(statusBox[view]);
      drawProblem(view, "Estimates are unavailable", [failureText(problem)], function () { clear(resultBox.reported); clear(resultBox.planning); loadOptions(); },
                  view === "reported" ? [] : [officialLink("Go to Boston 311", TRACKER, true)]);
    });
  }

  function icon(key) {
    var paths = {
      pothole: "M7 3 3 21M17 3l4 18M12 3v4m0 10v4M6 12l3-2 4 1 3-1 2 3-4 2-4-1-3 1z",
      delayed: "M7 20V4h6a5 5 0 1 1 0 10H7M3 6v12a3 3 0 0 0 3 3h12a3 3 0 0 0 3-3V6a3 3 0 0 0-3-3H6a3 3 0 0 0-3 3z",
      reopened: "M4 4v6h6M4 10a8 8 0 1 1 2 8M12 8v5l3 2"
    };
    var holder = el("span", null, "case-icon");
    var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    var path = document.createElementNS(svg.namespaceURI, "path");
    holder.setAttribute("aria-hidden", "true");
    svg.setAttribute("viewBox", "0 0 24 24");
    path.setAttribute("d", paths[key]);
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.8");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    path.setAttribute("fill", "none");
    svg.appendChild(path); holder.appendChild(svg);
    return holder;
  }

  function loadSamples() {
    clear(sampleList); clear(otherSamples);
    sampleError.hidden = true;
    var featured = { pothole: "Reported 2 days ago", delayed: "Still open after 2 days", reopened: "Closed and opened again" };
    function failed() {
      sampleError.className = "error";
      sampleError.hidden = false;
      sampleError.textContent = "Examples are unavailable. You can still enter an issue and a date.";
    }
    extras.ask({ kind: "samples" }, {
      onWaiting: function () { sampleError.className = "hint"; sampleError.hidden = false; sampleError.textContent = "Getting examples…"; },
      onReply: function (reply) {
        if (reply.status !== 200 || !reply.body || reply.body.synthetic !== true || !Array.isArray(reply.body.samples)) { failed(); return; }
        sampleError.hidden = true;
        function add(sample, feature) {
          if (!Core.validExample(sample.id)) { return; }
          var item = el("li"), button = el("button");
          button.type = "button"; button.dataset.sample = sample.id;
          var copy = el("span", sample.issue, "case-copy");
          if (feature) { button.appendChild(icon(sample.id)); }
          copy.appendChild(el("small", feature || sample.shows));
          button.appendChild(copy);
          var arrow = el("span", "→", "sample-arrow");
          arrow.setAttribute("aria-hidden", "true");
          button.appendChild(arrow);
          button.addEventListener("click", function () {
            ask("reported", {kind: "lookup", sample: sample.id}, {eyebrow: sample.issue});
          });
          item.appendChild(button);
          (feature ? sampleList : otherSamples).appendChild(item);
        }
        Object.keys(featured).forEach(function (key) {
          var sample = reply.body.samples.find(function (s) { return s.id === key; });
          if (sample) { add(sample, featured[key]); }
        });
        reply.body.samples.filter(function (s) { return !Object.hasOwn(featured, s.id); }).forEach(function (s) { add(s); });
        samples.hidden = !otherSamples.firstChild;
      },
      onFailed: failed
    });
  }

  // ---- words for waiting and for trouble ------------------------------------------------------
  function wakingText(seconds) {
    return "The estimate service is waking up. This can take about a minute." +
      (seconds < 5 ? "" : " You’ve waited about " + (Math.round(seconds / 5) * 5) + " seconds.");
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
    return months[parseInt(m[2], 10) - 1] + " " + parseInt(m[3], 10) + ", " + m[1] + " at " +
      (hour % 12 === 0 ? 12 : hour % 12) + ":" + m[5] + " " + (hour >= 12 ? "PM" : "AM");
  }

  // ---- asking ----------------------------------------------------------------------------------
  function ask(view, question, context) {
    lastAsked[view] = { question: question, context: context };
    clear(resultBox[view]);
    sections[view].classList.add("answered");           // for a request already made, the answer takes the place of the question
    if (view === "reported") { reportedAsk.hidden = true; }
    resultBox[view].setAttribute("aria-busy", "true");
    var working = question.kind === "lookup" ? "Loading the example…" : "Working out the estimate…";
    asker.ask(question, {
      onWaiting: function (info) { setBusy(view, info.waking ? wakingText(info.seconds) : working); },
      onReply: function (reply, answered) { resultBox[view].removeAttribute("aria-busy"); clear(statusBox[view]); handleReply(view, answered, context, reply); },
      onFailed: function (problem) {
        resultBox[view].removeAttribute("aria-busy"); clear(statusBox[view]);
        drawProblem(view, problem.kind === "offline" ? "No connection" : "That did not work", [failureText(problem)], function () { askAgain(view); },
                    [officialLink("Go to Boston 311", TRACKER, true)]);
      }
    });
  }
  function askAgain(view) { if (lastAsked[view]) { ask(view, lastAsked[view].question, lastAsked[view].context); } }

  function handleReply(view, question, context, reply) {
    var body = reply.body || {}, error = body.error || {};
    if (reply.status === 200) {
      if (Core.matchingEvidence(options, question.kind, body)) {
        drawAnswer(view, body, context, question);
      } else {
        drawProblem(view, "We couldn’t verify this answer", ["The source changed or its update time is missing. Reload the choices and try again."],
                    start, [officialLink("Go to Boston 311", TRACKER, true)]);
      }
      return;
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
    if (reply.status === 422 && error.field === "reported_at") {
      restoreForm(view, false);
      fieldError(reportedAtError, reportedAt, "Choose a past Boston time. If the clocks changed at that hour, leave it blank.");
      reportedAt.focus(); return;
    }
    if (reply.status === 429) {
      drawProblem(view, "Too many tries", ["Too many requests came from this connection. Please wait" + (reply.retryAfter ? " about " + reply.retryAfter + " seconds" : " a moment") + ", then try again."],
                  function () { askAgain(view); }, []);
      return;
    }
    if (reply.status === 503 && error.code === "lookup_unavailable") {
      var extra = features().open_requests !== "off" ? [describeButton()] : [];
      drawProblem(view, "The lookup is not available right now", ["This example shows a temporary outage. You can try entering the details instead."],
                  function () { askAgain(view); }, extra.concat([officialLink("Track your request with Boston 311", TRACKER, true)]));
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
        { eyebrow: service + (neighborhood ? " in " + neighborhood : ""), keepFocusOnNeighborhood: !!fromNeighborhoodField });
  }
  function describeButton(label, style) {
    var button = el("button", label || "Enter the issue type and the day instead", style || "secondary");
    button.type = "button";
    button.addEventListener("click", function () {
      forget("reported"); reportedAsk.hidden = false; setDescribeOpen(true); describedCombo.input.focus();
    });
    return button;
  }

  // For a request described without a time where the hour matters: back to the form as it was, at the time field.
  function addTimeButton(label) {
    var button = el("button", label, "link");
    button.type = "button";
    button.addEventListener("click", function () { forget("reported"); reportedAsk.hidden = false; setDescribeOpen(true); reportedAt.focus(); });
    return button;
  }

  noNumberButton.addEventListener("click", function () {
    forget("reported"); setDescribeOpen(true); describedCombo.input.focus();
  });
  backExamples.addEventListener("click", function () {
    forget("reported"); resetReported();
    (sampleList.querySelector("button") || title).focus();
  });
  function today() { return CONFIG.today || (options && options.today_boston) || Core.bostonToday(); }
  function relativeDate(days) {
    var date = new Date(today() + "T12:00:00Z");
    date.setUTCDate(date.getUTCDate() - days);
    return date.toISOString().slice(0, 10);
  }
  function showTimeField() {
    var day = reportedOn.value;
    var allowed = !!day && day <= today() && day >= (CONFIG.recorded ? relativeDate(1) : reportedOn.min);
    reportedAtField.hidden = !allowed;
    if (!allowed) { reportedAt.value = ""; }
    fieldError(reportedAtError, reportedAt, "");
    document.querySelectorAll("[data-back]").forEach(function (button) {
      button.setAttribute("aria-pressed", String(relativeDate(Number(button.dataset.back)) === day));
    });
  }
  function dateChanged() {
    manualEdited();
    fieldError(reportedOnError, reportedOn, "");
    reportedAt.value = "";
    showTimeField();
  }
  document.querySelectorAll("[data-back]").forEach(function (button) {
    button.addEventListener("click", function () { reportedOn.value = relativeDate(Number(button.dataset.back)); dateChanged(); });
  });
  reportedOn.addEventListener("input", dateChanged);
  reportedAt.addEventListener("input", function () { manualEdited(); fieldError(reportedAtError, reportedAt, ""); });
  describeForm.addEventListener("submit", function (event) {
    event.preventDefault();
    describedCombo.close();
    if (!describedCombo.settle(false)) { describedCombo.fail("Choose what you reported from the list."); return; }
    var day = reportedOn.value;
    if (!/^\d{4}-\d{2}-\d{2}$/.test(day) || day > today() || day < reportedOn.min) {
      fieldError(reportedOnError, reportedOn, day > today() ? "That day is in the future." : day && day < reportedOn.min ?
                 "Choose a date on or after " + reportedOn.min + "." : "Choose the day you reported it.");
      reportedOn.focus(); return;
    }
    var time = reportedAtField.hidden ? "" : reportedAt.value.slice(0, 5);
    if (reportedAt.validity.badInput || (CONFIG.recorded && time && !time.endsWith(":00"))) {
      fieldError(reportedAtError, reportedAt, CONFIG.recorded ? "Choose a whole hour in the saved demo." : "Enter a time or leave it blank.");
      reportedAt.focus(); return;
    }
    ask("reported", { kind: "described", service: describedCombo.value(), reportedOn: day, reportedAt: time }, { eyebrow: describedCombo.value() });
  });
  planningForm.addEventListener("submit", function (event) {
    event.preventDefault();
    planningCombo.close();
    if (planningCombo.value() && planningCombo.input.value === planningCombo.value()) { askPlanning(planningCombo.value(), planning.neighborhood); return; }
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
    if (options && view === "reported") { appendStartOver(resultBox[view]); }
    // The control that was pressed may be gone by now (the example list is hidden while waiting), so the
    // focus goes to the message. Not while the page is still starting: nothing was pressed then.
    if (options && view === mode) { box.focus({ preventScroll: true }); }
  }
  function appendStartOver(parent) {
    var holder = el("p", null, "again"), button = el("button", "Check another request", "link");
    button.type = "button";
    button.addEventListener("click", function () { forget("reported"); lastAsked.reported = null; resetReported(); restoreForm("reported", true); });
    holder.appendChild(button); parent.appendChild(holder);
  }

  // "More details": everything that is not on the default screen, in the order the service gave it.
  function drawDetails(blocks, first) {
    var details = el("details", null, "more");
    details.appendChild(el("summary", "More details"));
    if (first) { details.appendChild(first); }
    blocks.forEach(function (block) {
      var part = el("div", null, "block");
      if (block.type === "text") { part.appendChild(el("p", block.text)); }
      else if (block.type === "link") {
        var link = el("a", block.label);
        link.href = METHODOLOGY;
        part.appendChild(el("p")).appendChild(link);
      } else {
        part.appendChild(el("h3", block.title));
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

  // Use only the general official link for contact information.
  function drawSteps(steps) {
    var box = el("div", null, "steps");
    box.appendChild(el("p", steps.intro));
    steps.quotes.forEach(function (words) {
      box.appendChild(el("blockquote", "“" + words + "”"));
    });
    var source = el("p", null, "source"), link = el("a", steps.source.label);
    link.href = "https://www.boston.gov/departments/boston-311"; link.rel = "noopener noreferrer";
    source.appendChild(link); box.appendChild(source);
    return box;
  }

  function drawAnswer(view, body, context, question) {
    var answer = body.answer, box = resultBox[view];
    clear(box);
    var card = el("article", null, "answer tone-" + answer.tone + " kind-" + answer.kind);
    card.tabIndex = -1;
    card.dataset.screen = (answer.contract && answer.contract.screen) || answer.kind;
    main.classList.add("has-result");
    var request = body.request && body.request.issue ? body.request : null;
    var about = request ? request.issue : question.kind === "lookup" ? "Example request" : context.eyebrow;
    // The one thing to take in at a glance: what this is about, how long it has been open, and the primary answer. Its
    // tint says at a distance what the words say up close, and never says anything the words do not.
    var top = el("div", null, "answer-top");
    if (question.kind !== "new") {
      top.appendChild(el("p", about, "eyebrow"));
    } else {
      card.dataset.issue = question.service;
      if (question.neighborhood) { top.appendChild(el("p", question.neighborhood, "eyebrow")); }
    }
    if (answer.status_line) { top.appendChild(el("p", answer.status_line, "status-line")); }
    var headline = el("h2", answer.headline, "headline" + (answer.headline.length > 26 ? " sentence" : ""));
    top.appendChild(headline);
    card.appendChild(top);
    var sentences = el("div", null, "sentences");
    (answer.sentences || []).forEach(function (sentence) { sentences.appendChild(el("p", sentence)); });
    if (sentences.firstChild) { card.appendChild(sentences); }
    (answer.caveats || []).forEach(function (caveat) { card.appendChild(el("p", caveat, "caveat")); });
    var source = body.source || {};
    var when = question.kind === "lookup" ? source.updated_boston_time : body.answered_at_boston_time;
    var detailBlocks = answer.details || [];
    if (question.kind === "new") {
      var info = filingEvidence(body);
      if (info.warning) { card.appendChild(el("p", info.warning, "caveat data-warning")); }
      if (info.stamp) { card.appendChild(el("p", info.stamp, "stamp")); }
      detailBlocks = filingDetails(detailBlocks, info, body.data_origin === "example");
    } else if (when && !source.is_future) {
      var reason = question.kind === "described" ? "Open as you entered it" : "Example status";
      card.appendChild(el("p", reason + " · " + momentText(when) + " Boston time", "stamp"));
    }
    var spoken = describeAnswer(view, card);
    if (answer.steps) { card.appendChild(drawSteps(answer.steps)); }

    // One next action, the same place on every answer. Where a number could not be used, the way round it is a quiet link below.
    var next = el("div", null, "next");
    if (body.next && body.next.url) { next.appendChild(officialLink(body.next.label, body.next.url, false)); }
    if (body.alternative && features().open_requests !== "off") {
      if (body.alternative.action === "describe") { next.appendChild(describeButton(body.alternative.label, "link")); }
      if (body.alternative.action === "time" && !reportedAtField.hidden) { next.appendChild(addTimeButton(body.alternative.label)); }
    }
    if (next.firstChild) { card.appendChild(next); }

    // "I haven't reported it yet": a neighborhood can be chosen under "More details", and only where it would change the
    // line above. Choosing one asks again, and the details stay open so that the next choice is at hand.
    var choice = null;
    if (question.kind === "new" && body.refine && canRefine(options.neighborhoods, body.refine.neighborhood, question.neighborhood)) {
      choice = neighborhoodChoice(question);
    }
    if (choice || detailBlocks.length) {
      var details = drawDetails(detailBlocks, choice);
      if (context.keepFocusOnNeighborhood) { details.open = true; }
      card.appendChild(details);
    }

    box.appendChild(card);
    if (view === "reported") { appendStartOver(box); }
    var select = context.keepFocusOnNeighborhood ? card.querySelector("#neighborhood-select") : null;
    if (select) {
      // The neighborhood was changed with the keyboard, which may go on to the next one. Keep the focus where it was
      // and say the new answer aloud instead of moving to it.
      select.focus({ preventScroll: true });
      announce(view, "Updated. " + spoken);
    } else {
      card.focus({ preventScroll: true });
      if (card.scrollIntoView) {
        var boxRect = card.getBoundingClientRect();
        if (boxRect.top < 0 || boxRect.bottom > window.innerHeight) { card.scrollIntoView({ block: "start" }); }
      }
    }
  }

  function neighborhoodChoice(question) {
    var holder = el("div", null, "refine"), label = el("label", "Choose a neighborhood (optional)"), select = el("select");
    select.id = "neighborhood-select"; label.htmlFor = select.id;
    var unselected = el("option", "No neighborhood selected"); unselected.value = ""; select.appendChild(unselected);
    ((options && options.neighborhoods) || []).forEach(function (name) { var option = el("option", name); option.value = name; select.appendChild(option); });
    select.value = question.neighborhood || "";
    // A new neighborhood is a new question. The old answer goes at once and the new one is asked for.
    select.addEventListener("change", function () { askPlanning(question.service, select.value, true); });
    holder.appendChild(label); holder.appendChild(select);
    return holder;
  }

  function clearVisit() {
    lists.cancel(); extras.cancel();
    forget("reported"); forget("planning");
    resetReported(); resetPlanning();
    clear(sampleList); clear(otherSamples);
    options = null;
    reportedAsk.hidden = true;
    planningForm.hidden = true;
  }
  // A page restored from the browser history must not show a previous
  // choice, a result for yesterday, or flags that have since been switched off.
  window.addEventListener("pagehide", clearVisit);
  window.addEventListener("pageshow", function (event) {
    if (event.persisted) { start(); }
  });
  window.addEventListener("offline", function () {
    if (CONFIG.recorded && CONFIG.transport) { return; }  // Saved examples remain available off the network.
    if (asker.busy()) {
      asker.cancel();
      resultBox[mode].removeAttribute("aria-busy");
      clear(statusBox[mode]);
      drawProblem(mode, "No connection", [failureText({kind: "offline"})], function () { askAgain(mode); },
                  [officialLink("Go to Boston 311", TRACKER, true)]);
    }
  });

  function start() {
    clearVisit();
    showMode(modeFromAddress(), false);
    loadOptions();
  }
  start();
})();
