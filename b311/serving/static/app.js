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

  // A selection is a value to replace. Only a new edit acts as a filter.
  function issueChoices(all, text, selected) {
    var query = text === selected ? "" : text.trim().toLowerCase();
    var words = query.replace(/[^a-z0-9]+/g, "");
    var aliases = {
      "Missed Waste Pick-up": "missed trash garbage collection",
      "Street Light Outage": "broken street lamp lights",
      "Fallen Tree or Branches": "downed tree",
      "Pruning Request": "tree trimming",
      "Illegal Dumping or Disposal": "dumped garbage",
      "Pothole": "hole in road",
      "Litter & Debris": "litter and debris",
      "Abandoned Vehicles": "abandoned car"
    };
    function rank(service) {
      if (!query) { return 0; }
      var name = service.name.toLowerCase();
      if (name.startsWith(query)) { return 0; }
      if (name.includes(query) || (words && name.replace(/[^a-z0-9]+/g, "").includes(words))) { return 1; }
      return Object.hasOwn(aliases, service.name) && aliases[service.name].includes(query) ? 2 : -1;
    }
    return all.filter(function (service) { return rank(service) >= 0; }).sort(function (a, b) {
      return rank(a) - rank(b) || a.name.localeCompare(b.name);
    });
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

  // Icons follow the actual issue, even when a small fixture substitutes a
  // different service. The cards remain readable without the artwork.
  function issueArt(name) {
    var shapes = {
      "Pothole": ["mint", "M7 3 3 21M17 3l4 18M12 3v4m0 10v4M6 12l3-2 4 1 3-1 2 3-4 2-4-1-3 1z"],
      "Illegal Parking": ["gold", "M6 3h12q3 0 3 3v12q0 3-3 3H6q-3 0-3-3V6q0-3 3-3ZM10 17V7h3.5a3 3 0 1 1 0 6H10"],
      "Street Light Outage": ["sky", "M4 21h8M8 21V7a4 4 0 0 1 8 0v1m-4 4a4 4 0 0 1 8 0zM16 15v2m-4-2-1 1m9-1 1 1"],
      "Missed Waste Pick-up": ["sky", "M2 5h12v12H8m-4 0H2V5m12 4h4l4 5v3h-2m-4 0h-2M8 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0m12 0a2 2 0 1 1-4 0 2 2 0 1 1 4 0M6 9l4 4m0-4-4 4"],
      "Fallen Tree or Branches": ["mint", "M3 21h18M4 18l8-7M6 16v-5m3 2h5M9 10a3.5 3.5 0 0 1 3-6 4 4 0 0 1 7 3 4 4 0 0 1-1 8l-3 .2"],
      "Construction Debris": ["clay", "M2.5 20h19M5 17l4-13h2l4 13H5Zm2-6h6m-5-3h4m4 5 2-2 3 4-2 2Z"],
      "Sidewalk Repair": ["sky", "M8 3h8l5 18H3zM7 8h10m-12 6h14M12 3v5m0 6v7m-1-12-1 2 3 1-1 2"],
      "Improper Trash Storage": ["clay", "M4 7h16M6 7l1 14h10l1-14m-9 0V4h6v3m-3 3v5m0 2.5v.2"],
      "Overflowing Trash": ["gold", "M4 9h16M6 9l1.5 12h9L18 9M8 8 6 5l3-2 2 3 4-4 3 3-2 3m-6 5 .4 4m3.6-4-.4 4"],
      "Litter & Debris": ["gold", "M2 19h20M6 16 4 8l4-1 3 8-5 1Zm-2-8-.5-3 3-.8L8 7m6 5 2-3 3 1 2 4-3 2-4-1zM13 5l2-1m5 2 1-2"],
      "Park Groundskeeping": ["mint", "M4 10h12v5H4zm-2 5h16M5 15v5m10-5v5M9 9V6m11 14v-8m-4-5a4 4 0 1 1 4 5"],
      "Pruning Request": ["mint", "M9 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0Zm12 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM8 15 19 3M16 15 5 3"],
      "Bridge Maintenance": ["sky", "M2 14h20M6 20V4m12 16V4M2 10l4-5q6 10 12 0l4 5M10 10v4m4-4v4M2 20h2m6 0h4m6 0h2"],
      "Illegal Graffiti": ["lilac", "M10 10h9v10H9V10zm-1 0 2-4h6l2 4m-6-4V3h3v3m-6 7h8M7 4H4M7 6 3 8M7 2 4 1"],
      "Needle Pickup": ["lilac", "M3 21l5-5m-2-2 4 4 8-8-4-4-8 8Zm6-10 8 8m-4-4 4-4m-2-2 4 4M9 11l2 2m1-5 2 2"],
      "Abandoned Vehicles": ["clay", "M3 17V11l3-6h12l3 6v6H3Zm0-6h18M6 14h2m8 0h2M5 17v3m14-3v3M12 5v6"],
      "Illegal Dumping or Disposal": ["clay", "M8 8 6 3l4 1 3-1-2 5M7 8h5m-4 0C2 12 1 20 6 20h7m-2-12 3 3m1 2h6v7h-6zm0 0 3 3 3-3"],
      "pending": ["gold", "M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0M12 7v5l3 2"],
      "missing": ["lilac", "M3 10a7 7 0 1 1 14 0 7 7 0 1 1-14 0m12 5 6 6M7 10h6"],
      "unknown": ["sky", "M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0M9 9a3 3 0 1 1 4 3q-1 .5-1 2m0 3v.1"],
      "removed": ["clay", "M14 3H5v18h14V8l-5-5v5h5M9 12l6 6m0-6-6 6"],
      "old-file": ["gold", "M4 6h16v15H4zM8 3v5m8-5v5M4 11h16M9 16h6"],
      "expired": ["clay", "M5 3h14M5 21h14M7 3v4l5 5-5 5v4M17 3v4l-5 5 5 5v4"],
      "offline": ["sky", "M3 3l18 18M3 8q1.5-1.5 3-2m5-1q5-1 10 3M6 12q2-2 5-2m-2 6q3-2 6 0m-3 4h.1"]
    };
    return Object.hasOwn(shapes, name) ? shapes[name] : ["mint", "M5 4h14v16H5zM9 9h6m-6 4h6m-6 4h3"];
  }

  function exampleGroups(entries) {
    var special = {
      pending: ["Just submitted", "Waiting for the report to appear"],
      missing: ["Report missing", "No matching request in the latest file"],
      removed: ["No longer listed", "A previously listed report disappeared"],
      unknown: ["Unclear status", "The status can’t be interpreted"],
      "old-file": ["Delayed update", "The last update was 3 days ago"],
      expired: ["Expired records", "Too old for an estimate"],
      offline: ["Service unavailable", "The status check is offline"]
    };
    var main = ["pothole", "delayed", "reopened"], seen = new Set(), keys = new Set();
    var featured = [], issues = [], exceptions = [];
    function add(entry) {
      if (!entry || typeof entry.id !== "string" || !/^[a-z]+(?:-[a-z]+)*$/.test(entry.id) ||
          entry.id.length > 32 || keys.has(entry.id) || typeof entry.issue !== "string" || !entry.issue.trim() ||
          typeof entry.shows !== "string" || !entry.shows.trim()) { return; }
      keys.add(entry.id);
      if (Object.hasOwn(special, entry.id)) {
        exceptions.push({id: entry.id, icon: entry.id, title: special[entry.id][0], note: special[entry.id][1]});
        return;
      }
      var key = entry.issue.trim().toLowerCase();
      if (seen.has(key)) { return; }
      seen.add(key);
      var primary = main.includes(entry.id);
      var note = entry.id === "reopened" ? "Closed and opened again" : entry.id === "delayed" ? "Still open after 2 days" : entry.shows;
      (primary ? featured : issues).push({id: entry.id, icon: entry.issue, title: entry.issue, note: note});
    }
    main.forEach(function (id) { add(entries.find(function (e) { return e && e.id === id; })); });
    entries.forEach(add);
    issues.sort(function (a, b) { return a.title.localeCompare(b.title); });
    return {featured: featured, issues: issues, exceptions: exceptions};
  }

  // These helpers can be tested with invented text nodes without loading a page.
  if (typeof document === "undefined" && typeof module === "object" && module.exports) {
    module.exports = { describeAnswer: describeAnswer, canRefine: canRefine, issueChoices: issueChoices, evidenceCopy: evidenceCopy,
                       filingEvidence: filingEvidence, filingDetails: filingDetails, issueArt: issueArt, exampleGroups: exampleGroups };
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
  var specialSamples = document.getElementById("special-samples");
  var statuses = document.getElementById("status-examples");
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
      : enabled ? "Try an experimental comparison with made-up reports that were still open after the same wait."
      : "Use the City’s tracker for your case. For a new issue, you can check the likely wait before you file.";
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
    var toggle = el("button", null, "issue-toggle");
    toggle.type = "button";
    toggle.setAttribute("aria-controls", list.id);
    var symbol = el("span");
    symbol.setAttribute("aria-hidden", "true");
    toggle.appendChild(symbol);
    input.parentNode.insertBefore(toggle, list);
    function updateToggle() {
      var populated = input.value.length > 0;
      toggle.setAttribute("aria-label", populated ? "Clear issue and show all choices" : "Browse all issue types");
      toggle.classList.toggle("clear-issue", populated);
      symbol.textContent = populated ? "×" : "";
    }
    updateToggle();

    function matches(query) {
      return issueChoices((options && options.services) || [], query, chosen);
    }
    function setActive(i) {
      var items = list.querySelectorAll('[role="option"]');
      for (var k = 0; k < items.length; k++) { items[k].setAttribute("aria-selected", k === i ? "true" : "false"); }
      active = i;
      if (i >= 0 && items[i]) { input.setAttribute("aria-activedescendant", items[i].id); items[i].scrollIntoView({ block: "nearest" }); }
      else { input.removeAttribute("aria-activedescendant"); }
    }
    function open() {
      if (!options) { return; }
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
        if (service.name === chosen) {
          option.setAttribute("aria-current", "true");
          var check = el("span", "✓", "current-issue");
          check.setAttribute("aria-hidden", "true"); option.appendChild(check);
        }
        if (prefix === "service" && service.status !== "supported") { option.appendChild(el("span", "no estimate available", "tag")); }
        option.addEventListener("mousedown", function (event) { event.preventDefault(); });
        option.addEventListener("click", function () { choose(i); });
        list.appendChild(option);
      });
      list.hidden = false; input.setAttribute("aria-expanded", "true");
      list.scrollTop = 0;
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
    function set(name) { chosen = name; input.value = name; input.scrollLeft = 0; updateToggle(); fieldError(error, input, ""); }
    // Enter also accepts a fully typed catalog match.
    function settle(announce) {
      var service = findService(input.value);
      if (!service && input.value.trim()) {
        var candidates = matches(input.value);
        if (candidates.length === 1) { service = candidates[0]; }
      }
      if (service) {
        var changed = service.name !== chosen;
        set(service.name); close();
        if (changed || announce) { onChoose(chosen); }
        return true;
      }
      return false;
    }
    input.addEventListener("input", function () {
      updateToggle();
      fieldError(error, input, "");
      if (chosen && input.value !== chosen) { chosen = ""; onEdit(); }      // the answer on the screen no longer matches this field
      open();
    });
    function selectCommitted() {
      if (chosen && input.value === chosen) { input.select(); }
    }
    input.addEventListener("focus", selectCommitted);
    input.addEventListener("click", function () {
      if (options && list.hidden) { selectCommitted(); open(); }
    });
    toggle.addEventListener("mousedown", function (event) { event.preventDefault(); });
    toggle.addEventListener("click", function () {
      var clearValue = !!input.value;
      if (clearValue) { set(""); onEdit(); }
      input.focus();
      if (clearValue || list.hidden) { open(); } else { close(); }
    });
    input.addEventListener("blur", function () {
      setTimeout(function () { if (document.activeElement !== input) { close(); } }, 120);
    });
    input.addEventListener("keydown", function (event) {
      var isOpen = !list.hidden;
      if (event.isComposing) { return; }
      if (event.key === "ArrowDown") {
        event.preventDefault();
        if (!isOpen) { open(); }
        if (visible.length) { setActive(Math.min(active + 1, visible.length - 1)); }
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        if (!isOpen) { open(); }
        if (visible.length) { setActive(active === -1 ? visible.length - 1 : Math.max(active - 1, 0)); }
      } else if (event.key === "Home" && isOpen && visible.length) { event.preventDefault(); setActive(0);
      } else if (event.key === "End" && isOpen && visible.length) { event.preventDefault(); setActive(visible.length - 1);
      } else if (event.key === "Enter" && isOpen && active >= 0) { event.preventDefault(); choose(active);
      } else if (event.key === "Enter" && isOpen && visible.length === 1 && input.value.trim()) { event.preventDefault(); choose(0);
      } else if (event.key === "Escape" && isOpen) { event.preventDefault(); close(); }
    });
    return {
      input: input,
      value: function () { return chosen; },
      set: set,
      settle: settle,
      reset: function () { set(""); close(); },
      fail: function (message) { fieldError(error, input, message); input.focus(); },
      close: close
    };
  }

  var planningCombo = combo("service", function (name) { askPlanning(name, ""); }, function () { forget("planning"); showShortcuts(true); });
  var describedCombo = combo("described-service", describeIssueChanged, describeIssueChanged);
  function describeIssueChanged() {
    manualEdited();
    showTimeField();
  }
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
    reportedOff.querySelectorAll("details[open]").forEach(function (item) { item.open = false; });
    describeForm.reset(); describedCombo.reset();
    fieldError(reportedOnError, reportedOn, "");
    samples.open = false;
    statuses.open = false;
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
    samples.hidden = !examples || show || !(otherSamples.firstChild || specialSamples.firstChild);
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
          document.getElementById("reported-at-hint").textContent = "Use a whole hour, such as 9 AM. Leave it blank if you’re unsure.";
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
    var art = issueArt(key);
    var holder = el("span", null, "case-icon " + art[0]);
    var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    var path = document.createElementNS(svg.namespaceURI, "path");
    holder.setAttribute("aria-hidden", "true");
    svg.setAttribute("viewBox", "0 0 24 24");
    path.setAttribute("d", art[1]);
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.8");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    path.setAttribute("fill", "none");
    svg.appendChild(path); holder.appendChild(svg);
    return holder;
  }

  function loadSamples() {
    clear(sampleList); clear(otherSamples); clear(specialSamples);
    samples.hidden = true; statuses.hidden = true; sampleError.hidden = true;
    function failed() {
      sampleError.className = "error";
      sampleError.hidden = false;
      sampleError.textContent = features().open_requests === "counted"
        ? "Examples are unavailable. You can still enter an issue and a date."
        : "Examples are unavailable. Try again later or check with Boston 311.";
    }
    extras.ask({ kind: "samples" }, {
      onWaiting: function () { sampleError.className = "hint"; sampleError.hidden = false; sampleError.textContent = "Getting examples…"; },
      onReply: function (reply) {
        if (reply.status !== 200 || !reply.body || reply.body.synthetic !== true || !Array.isArray(reply.body.samples)) { failed(); return; }
        var groups = exampleGroups(reply.body.samples);
        if (!groups.featured.length && !groups.issues.length) { failed(); return; }
        sampleError.hidden = true;
        function fill(menu, entries) {
          entries.forEach(function (sample) {
            if (!Core.validExample(sample.id)) { return; }
            var item = el("li"), button = el("button");
            button.type = "button"; button.dataset.sample = sample.id;
            var copy = el("span", sample.title, "case-copy");
            button.appendChild(icon(sample.icon));
            copy.appendChild(el("small", sample.note));
            button.appendChild(copy);
            var arrow = el("span", "→", "sample-arrow");
            arrow.setAttribute("aria-hidden", "true");
            button.appendChild(arrow);
            button.addEventListener("click", function () {
              ask("reported", {kind: "lookup", sample: sample.id}, {eyebrow: sample.title, origin: button});
            });
            item.appendChild(button); menu.appendChild(item);
          });
        }
        fill(sampleList, groups.featured);
        fill(otherSamples, groups.issues);
        fill(specialSamples, groups.exceptions);
        statuses.hidden = !specialSamples.firstChild;
        samples.hidden = sampleArea.hidden || !(otherSamples.firstChild || specialSamples.firstChild);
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
      var manual = features().open_requests === "counted";
      var extra = manual ? [describeButton()] : [];
      var message = "This example shows a temporary outage. " + (manual ? "Enter an issue and date or try another example." : "Try another example.");
      drawProblem(view, "The lookup is not available right now", [message], null,
                  extra.concat([officialLink("Track your request with Boston 311", TRACKER, true)]));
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
  function today() { return CONFIG.today || Core.bostonToday(); }
  function refreshBounds() {
    if (!options || CONFIG.recorded || reportedOn.max === today()) { return; }
    reportedOn.max = today();
    reportedOn.min = relativeDate(730);
    showTimeField();
  }
  window.addEventListener("focus", refreshBounds);
  reportedOn.addEventListener("focus", refreshBounds);
  function relativeDate(days) {
    var date = new Date(today() + "T12:00:00Z");
    date.setUTCDate(date.getUTCDate() - days);
    return date.toISOString().slice(0, 10);
  }
  function showTimeField() {
    var day = reportedOn.value;
    var allowed = !!day && day <= today() && day >= reportedOn.min &&
      (!CONFIG.recorded || (typeof CONFIG.hasRecordedHours === "function" && CONFIG.hasRecordedHours(describedCombo.value(), day)));
    reportedAtField.hidden = !allowed;
    reportedAt.max = CONFIG.recorded && day === today() && CONFIG.recordedAtBostonTime
      ? CONFIG.recordedAtBostonTime.slice(11, 13) + ":00" : "";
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
    button.addEventListener("click", function () { refreshBounds(); reportedOn.value = relativeDate(Number(button.dataset.back)); dateChanged(); });
  });
  reportedOn.addEventListener("input", dateChanged);
  reportedAt.addEventListener("input", function () { manualEdited(); fieldError(reportedAtError, reportedAt, ""); });
  describeForm.addEventListener("submit", function (event) {
    event.preventDefault();
    refreshBounds(); describedCombo.close();
    if (!describedCombo.settle(false)) { describedCombo.fail("Choose what you reported from the list."); return; }
    var day = reportedOn.value;
    if (!/^\d{4}-\d{2}-\d{2}$/.test(day) || day > today() || day < reportedOn.min) {
      fieldError(reportedOnError, reportedOn, day > today() ? "That day is in the future." : day && day < reportedOn.min ?
                 "Choose a date on or after " + reportedOn.min + "." : "Choose the day you reported it.");
      reportedOn.focus(); return;
    }
    var time = reportedAtField.hidden ? "" : reportedAt.value.slice(0, 5);
    if (reportedAt.validity.badInput || reportedAt.validity.rangeOverflow || (CONFIG.recorded && time && !time.endsWith(":00"))) {
      fieldError(reportedAtError, reportedAt, reportedAt.validity.rangeOverflow ? "Choose an hour no later than " + reportedAt.max + " Boston time."
        : CONFIG.recorded ? "Choose a whole hour in the saved demo." : "Enter a time or leave it blank.");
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
    button.addEventListener("click", function () {
      var previous = lastAsked.reported;
      var origin = previous && previous.context.origin;
      forget("reported");
      if (origin && origin.isConnected) {
        reportedAsk.hidden = false; setDescribeOpen(false); origin.focus();
      } else {
        resetReported(); restoreForm("reported", true);
      }
    });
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
    clear(sampleList); clear(otherSamples); clear(specialSamples);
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
