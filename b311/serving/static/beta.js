/* The public reader has one fixed resource and no service-specific requests.
   UTC slots are half-open. Only the time printed for the resident is in Boston. */
(function () {
  "use strict";

  const STEP = 300000;
  const HOUR = 3600000;
  const LIMIT = 36 * HOUR;
  const CLOCK_TOLERANCE = 30000;
  const REQUEST_TIMEOUT = 12000;
  const MAX_TEXT = 128 * 1024;
  const FIELDS = ["schema", "source_utc", "start_utc", "end_utc", "services"];
  const DURATIONS = [
    "Improper Trash Storage", "Missed Waste Pick-up", "Needle Pickup", "Sticker Request", "Trash Placed Out Early"
  ];
  const FREQUENCIES = [
    "Construction Debris", "Dead Animal General", "Domestic Animal Issue", "Fallen Tree or Branches",
    "Illegal Dumping or Disposal", "Illegal Parking", "Illegally Blocked Sidewalk", "Litter & Debris",
    "Other", "Overflowing Trash", "Park Groundskeeping", "Pothole", "Pruning Request", "Sidewalk Repair",
    "Street Light Outage", "Utility Contractor Complaints", "Wild Animal Issue"
  ];
  const HELD = "Illegal Graffiti";
  const SERVICES = Object.freeze([...DURATIONS, ...FREQUENCIES, HELD].sort());
  const COMMON = ["Pothole", "Illegal Parking", "Street Light Outage", "Missed Waste Pick-up"];
  const DURATION = /^(?:h(?:[0-9]|1[0-9])|d(?:[1-9]|1[0-3])|w2)$/;
  const FREQUENCY = /^f([137])-(10|[0-9])$/;
  const NONE = "We don’t have a reliable estimate for this type of request.";
  const CLOSED = "Boston can mark a request closed before the work is done.";
  const PENDING = "Accuracy for new filings is still being checked.";

  function words(token) {
    if (typeof token !== "string" || token.length > 5) { return NONE; }
    if (token === "h0") { return "Under an hour"; }
    if (token === "h1") { return "About an hour"; }
    if (token === "d1") { return "About a day"; }
    if (token === "w2") { return "About 2 weeks"; }
    if (DURATION.test(token)) {
      return "About " + token.slice(1) + (token[0] === "h" ? " hours" : " days");
    }
    const match = FREQUENCY.exec(token);
    if (!match) { return NONE; }
    const prefix = {0: "Very few", 5: "About half of", 10: "Almost all"}[match[2]] || "About " + match[2] + " in 10";
    const when = {1: "a day", 3: "3 days", 7: "a week"}[match[1]];
    return prefix + " requests like this are closed within " + when + ".";
  }

  function expectation(token) {
    if (typeof token !== "string") { return NONE; }
    const match = FREQUENCY.exec(token);
    if (!match) { return words(token); }
    // Interpret the released, rounded share only. A midpoint has no direction.
    const tenth = Number(match[2]);
    const chance = tenth === 5 ? "About an even chance of closure" : tenth > 5 ? "Likely to close" : "Unlikely to close";
    return chance + " within " + {1: "a day", 3: "3 days", 7: "a week"}[match[1]] + " of filing";
  }

  function instant(value) {
    if (typeof value !== "string" || !/^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$/.test(value)) {
      return NaN;
    }
    const time = Date.parse(value);
    return Number.isFinite(time) && new Date(time).toISOString() === value.slice(0, -1) + ".000Z" ? time : NaN;
  }

  function field(object, name) {
    const property = Object.getOwnPropertyDescriptor(object, name);
    return !!property && property.enumerable && Object.hasOwn(property, "value");
  }

  function exact(object, keys) {
    if (object === null || typeof object !== "object" || Array.isArray(object)) { return false; }
    const proto = Object.getPrototypeOf(object);
    return (proto === Object.prototype || proto === null) && Reflect.ownKeys(object).length === keys.length &&
      keys.every(name => field(object, name));
  }

  function validate(payload) {
    try {
      if (!exact(payload, FIELDS) || payload.schema !== 1 || !exact(payload.services, SERVICES)) { return false; }
      const source = instant(payload.source_utc), start = instant(payload.start_utc), end = instant(payload.end_utc);
      if (!(source <= start && start < end && end - source <= LIMIT) || start % STEP || end % STEP) { return false; }
      const count = (end - start) / STEP;
      return SERVICES.every(name => {
        const row = payload.services[name];
        if (!Array.isArray(row) || row.length !== count || Reflect.ownKeys(row).length !== count + 1) { return false; }
        const duration = DURATIONS.includes(name);
        for (let i = 0; i < count; i++) {
          if (!field(row, i)) { return false; }
          const token = row[i];
          if (token === "x") { continue; }
          if (name === HELD || typeof token !== "string" || token.length > 5) { return false; }
          // A duration service can fall back to a frequency when no median is supported.
          if (!FREQUENCY.test(token) && !(duration && DURATION.test(token))) { return false; }
        }
        return true;
      });
    } catch (_) {
      return false;
    }
  }

  function parse(text) {
    if (typeof text !== "string" || text.length > MAX_TEXT) { return null; }
    try {
      const payload = JSON.parse(text);
      // JSON.parse keeps the last duplicate field. Every allowed field name is
      // fixed, so the wire text must contain exactly this many member names.
      if (!validate(payload) || (text.match(/"(?:[^"\\]|\\.)*"\s*:/g) || []).length !== FIELDS.length + SERVICES.length) {
        return null;
      }
      return payload;
    } catch (_) {
      return null;
    }
  }

  function slot(payload, nowMs) {
    if (!Number.isFinite(nowMs) || !payload) { return -1; }
    const start = instant(payload.start_utc);
    return start <= nowMs && nowMs < instant(payload.end_utc) ? Math.floor((nowMs - start) / STEP) : -1;
  }

  function decision(payload, service, nowMs) {
    if (typeof service !== "string" || !SERVICES.includes(service) || !validate(payload)) { return "x"; }
    const i = slot(payload, nowMs);
    return i < 0 ? "x" : payload.services[service][i];
  }

  function responseClocks(date, age, local) {
    if (!Number.isSafeInteger(local)) { return null; }
    if (date === null && age === null) { return [local]; }
    if (typeof date !== "string" || date.length !== 29) { return null; }
    const source = Date.parse(date);
    if (!Number.isFinite(source) || new Date(source).toUTCString() !== date) { return null; }
    if (age !== null && (typeof age !== "string" || !/^[0-9]{1,8}$/.test(age))) { return null; }
    const cached = Number(age || 0) * 1000;
    if (cached >= LIMIT) { return null; }
    // A cache may retain the original Date or restamp Date at delivery.
    // Use only plausible readings. Never add Age twice to a rewritten Date.
    const candidates = [source, source + cached].filter(time => Math.abs(time - local) <= CLOCK_TOLERANCE);
    return candidates.length ? candidates : null;
  }

  function originTime(date, age, local) {
    const times = responseClocks(date, age, local);
    if (!times || times.some(time => Math.floor(time / STEP) !== Math.floor(local / STEP))) { return NaN; }
    return times.reduce((a, b) => Math.abs(a - local) <= Math.abs(b - local) ? a : b);
  }

  function compatibleWindow(previous, next) {
    // Match the reader's release history across restarts and origin changes.
    // The same source can lose elapsed slots and withhold more answers.
    const skip = (instant(next.start_utc) - instant(previous.start_utc)) / STEP;
    if (skip === 0) {
      return next.end_utc === previous.end_utc && SERVICES.every(name =>
        next.services[name].every((value, i) => value === previous.services[name][i]));
    }
    return next.end_utc <= previous.end_utc && SERVICES.every(name =>
      next.services[name].every((value, i) => value === "x" || value === previous.services[name][i + skip]));
  }

  function bostonTime(value) {
    return new Intl.DateTimeFormat("en-US", {
      timeZone: "America/New_York", month: "short", day: "numeric", year: "numeric",
      hour: "numeric", minute: "2-digit", second: value.endsWith(":00Z") ? undefined : "2-digit", timeZoneName: "short"
    }).format(instant(value));
  }

  const ALIASES = {
    "Missed Waste Pick-up": ["missed trash", "garbage pickup", "trash collection", "missed recycling"],
    "Street Light Outage": ["broken street lamp", "streetlight", "lights out"],
    "Fallen Tree or Branches": ["downed tree", "fallen branch"],
    "Pruning Request": ["tree trimming"],
    "Illegal Dumping or Disposal": ["dumped garbage"],
    "Pothole": ["hole in road"],
    "Litter & Debris": ["litter and debris"],
    "Sticker Request": ["sticker"]
  };

  function simplify(text) { return text.toLowerCase().replace(/[^a-z0-9]+/g, ""); }

  function issueChoices(value, selected) {
    const query = value === selected ? "" : value.trim().toLowerCase();
    const key = simplify(query);
    function rank(name) {
      const label = name.toLowerCase();
      if (label.startsWith(query)) { return 0; }
      if (label.includes(query) || (key && simplify(label).includes(key))) { return 1; }
      return key && (ALIASES[name] || []).some(alias => simplify(alias).includes(key)) ? 2 : -1;
    }
    return SERVICES.filter(name => rank(name) >= 0).sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  }

  if (typeof module === "object" && module.exports && typeof document === "undefined") {
    module.exports = {words, expectation, validate, decision, parse, originTime, bostonTime, issueChoices};
    return;
  }

  const byId = id => document.getElementById(id);
  const input = byId("service-input"), list = byId("service-list"), toggle = byId("issue-toggle");
  const feedback = byId("service-feedback"), shortcuts = byId("shortcuts");
  const result = byId("planning-result"), update = byId("result-update"), retry = byId("retry");
  const availability = byId("availability"), planning = byId("planning");
  const intro = [byId("page-question").textContent, byId("intro-text").textContent];
  let selected = "", choices = [], active = -1, loading = true, suspended = document.hidden;
  let board = null, clock = null, revision = 0, controller = null, timeout = 0, wake = 0, sync = 0;
  // In-memory release history only. Keep the last verified public grid through
  // visibility changes so that an older response cannot undo a hold.
  let newest = null, conflict = false;
  let rendered = null;
  let view = "";

  function node(tag, text, css) {
    const item = document.createElement(tag);
    if (text) { item.textContent = text; }
    if (css) { item.className = css; }
    return item;
  }

  function acceptRelease(payload) {
    if (!newest) { return true; }
    // Fixed-width UTC strings are already in chronological order.
    if (payload.source_utc < newest.source_utc || payload.start_utc < newest.start_utc) { return false; }
    if (payload.source_utc === newest.source_utc) {
      if (!compatibleWindow(newest, payload)) { conflict = true; }
      return !conflict;
    }
    return true;
  }

  function position() {
    if (!clock || !board) { return {index: -1}; }
    const elapsed = performance.now() - clock.tick;
    const local = Date.now(), wall = local - clock.local;
    if (elapsed < 0 || !Number.isFinite(wall) || Math.abs(wall - elapsed) > 5000) {
      return {index: -1, badClock: true};
    }
    const low = Math.min(local, clock.low + elapsed);
    const high = Math.max(local, clock.high + elapsed);
    if (high >= instant(board.end_utc)) { return {index: -1, expired: true}; }
    // Until the clocks agree, neither adjacent filing answer is safe.
    const wait = STEP - Math.max(low % STEP, high % STEP);
    if (low < instant(board.start_utc)) { return {index: -1, waiting: true, wait}; }
    const index = slot(board, low);
    if (index !== slot(board, high)) { return {index: -1, changing: true, wait}; }
    return {index, wait};
  }

  function erase() {
    result.replaceChildren();
    update.textContent = "";
    rendered = null;
    planning.classList.remove("answered");
  }

  function render(moveFocus = false) {
    const {index, expired, waiting, changing} = position();
    if ((index >= 0 || changing) && newest !== board) {
      newest = board;
      conflict = false;
    }
    if (suspended || document.hidden || planning.hidden) { erase(); return; }
    const previous = document.activeElement;
    const wasFocused = result.contains(previous) || previous === availability || previous === retry;
    const message = index >= 0 ? "" : expired ? "These estimates have expired. You can still file with Boston 311."
      : changing ? "Checking the current filing time…"
      : loading ? "Checking for current estimates…"
      : waiting ? "The next estimates aren’t available yet. You can still file with Boston 311."
      : "We can’t verify a current estimate right now. You can still file with Boston 311.";
    if (availability.textContent !== message) { availability.textContent = message; }
    retry.hidden = index >= 0 || loading || !!changing;
    if (!selected || index < 0) {
      erase();
      if (wasFocused && previous !== availability && (previous !== retry || retry.hidden)) {
        availability.tabIndex = -1;
        (message ? availability : input).focus({preventScroll: true});
      } else if (!message && previous === availability) {
        input.focus({preventScroll: true});
      }
      return;
    }
    const token = board.services[selected][index];
    if (rendered && rendered.name === selected && rendered.token === token && rendered.source === board.source_utc) {
      if (moveFocus) { result.firstElementChild.focus(); }
      return;
    }

    const article = node("article", "", "answer");
    article.tabIndex = -1;
    const subject = node("span", selected, "sr-only");
    subject.id = "answer-subject";
    const title = node("h3", token === "x" && selected === HELD ?
      "We can’t estimate this wait. Earlier forecasts missed their last accuracy check." : expectation(token),
      DURATION.test(token) ? "headline" : "headline sentence");
    title.id = "answer-title";
    article.setAttribute("aria-labelledby", subject.id + " " + title.id);
    article.append(subject, title);
    const context = node("div");
    context.id = "answer-context";
    if (selected === "Other") {
      context.append(node("p", "Boston uses Other for issues that don’t fit a listed category. This combines very different requests. Choose a specific issue if you can.", "category-note"));
    }
    if (DURATION.test(token)) {
      context.append(node("p", token === "h0"
        ? "We expect about half to close in that time. Some requests take an hour or more."
        : "We expect about half of similar requests to close by then. Some take longer."));
    }
    if (token !== "x") {
      context.append(node("p", CLOSED), node("p", PENDING, "caution"));
    }
    const source = node("p", "City records through ", "stamp");
    const cutoff = node("time", clock.sourceLabel);
    cutoff.dateTime = board.source_utc;
    source.append(cutoff, " · Boston time");
    context.append(source);
    article.append(context);
    article.setAttribute("aria-describedby", context.id);
    if (FREQUENCY.test(token)) {
      const more = node("details", "", "estimate-details");
      more.append(node("summary", "Estimate details"), node("p", words(token)));
      article.append(more);
    }
    result.replaceChildren(article);
    planning.classList.add("answered");
    rendered = {name: selected, token, source: board.source_utc};
    if (moveFocus || wasFocused) {
      update.textContent = "";
      article.focus({preventScroll: !moveFocus});
    } else {
      update.textContent = [selected, title.textContent, ...Array.from(context.children, item => item.textContent)].join(" ");
    }
  }

  function setToggle() {
    const populated = !!input.value;
    const label = populated ? "Clear issue and show all choices" : "Browse all issue types";
    toggle.classList.toggle("clear", populated);
    toggle.setAttribute("aria-label", label);
    toggle.title = label;
    toggle.firstElementChild.textContent = populated ? "×" : "";
    shortcuts.hidden = populated || !list.hidden;
  }

  function highlight(i) {
    active = i;
    for (let k = 0; k < list.children.length; k++) {
      list.children[k].setAttribute("aria-selected", String(k === i));
    }
    if (i < 0) { input.removeAttribute("aria-activedescendant"); return; }
    const option = list.children[i];
    input.setAttribute("aria-activedescendant", option.id);
    option.scrollIntoView({block: "nearest"});
  }

  function close() {
    choices = [];
    active = -1;
    list.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
    feedback.textContent = "";
    feedback.classList.remove("empty");
    setToggle();
  }

  function choose(name) {
    if (!SERVICES.includes(name)) { return; }
    selected = input.value = name;
    input.scrollLeft = 0;
    close();
    render(true);
    if (!rendered) {
      availability.tabIndex = -1;
      availability.focus();
    }
  }

  function showList() {
    choices = issueChoices(input.value, selected);
    list.replaceChildren();
    choices.forEach((name, index) => {
      const item = node("li", name);
      item.id = "issue-" + index;
      item.setAttribute("role", "option");
      if (selected === name) {
        item.setAttribute("aria-current", "true");
        const check = node("span", "✓", "current");
        check.setAttribute("aria-hidden", "true");
        item.append(check);
      }
      if (name === HELD) { item.append(node("span", "No estimate", "tag")); }
      if (name === "Other") { item.append(node("span", "City catch-all", "category-tag")); }
      item.addEventListener("mousedown", event => event.preventDefault());
      item.addEventListener("click", () => choose(name));
      list.append(item);
    });
    const count = choices.length;
    feedback.classList.toggle("empty", !count);
    feedback.textContent = count ? count + (count === 1 ? " issue type." : " issue types.") + " Use the arrow keys, then Enter."
      : "No matching issue type. Try a shorter word or report directly to Boston 311.";
    list.hidden = !count;
    input.setAttribute("aria-expanded", String(!!count));
    highlight(-1);
    list.scrollTop = 0;
    setToggle();
  }

  function selectCurrent() {
    if (selected && input.value === selected) { input.select(); }
  }

  input.addEventListener("focus", selectCurrent);
  input.addEventListener("click", () => {
    if (list.hidden) { selectCurrent(); showList(); }
  });
  input.addEventListener("input", () => {
    if (input.value !== selected) { selected = ""; erase(); }
    showList();
  });
  input.addEventListener("blur", () => {
    window.setTimeout(() => { if (document.activeElement !== input) { close(); } }, 120);
  });
  toggle.addEventListener("mousedown", event => event.preventDefault());
  toggle.addEventListener("click", () => {
    const populated = !!input.value;
    if (populated) {
      input.value = selected = "";
      erase();
    }
    input.focus();
    if (populated || list.hidden) { showList(); } else { close(); }
  });
  input.addEventListener("keydown", event => {
    if (event.isComposing) { return; }
    const key = event.key;
    if (key === "Escape") { event.preventDefault(); close(); return; }
    if (key === "Tab") { close(); return; }
    if (key === "ArrowDown" || key === "ArrowUp") {
      event.preventDefault();
      if (list.hidden) { showList(); }
      if (choices.length) {
        const last = choices.length - 1;
        highlight(key === "ArrowDown" ? Math.min(active + 1, last) : active < 0 ? last : Math.max(0, active - 1));
      }
    } else if ((key === "Home" || key === "End") && !list.hidden) {
      event.preventDefault();
      highlight(key === "Home" ? 0 : choices.length - 1);
    } else if (key === "Enter") {
      event.preventDefault();
      if (list.hidden) { showList(); }
      const exactName = choices.find(name => name.toLowerCase() === input.value.trim().toLowerCase());
      const match = active >= 0 ? choices[active] : exactName || (choices.length === 1 ? choices[0] : null);
      if (match) { choose(match); }
    }
  });

  function artwork(name) {
    const paths = {
      "Pothole": ["mint", "M7 3 3 21M17 3l4 18M12 3v4m0 10v4M6 12l3-2 4 1 3-1 2 3-4 2-4-1-3 1z"],
      "Illegal Parking": ["gold", "M6 3h12q3 0 3 3v12q0 3-3 3H6q-3 0-3-3V6q0-3 3-3ZM10 17V7h3.5a3 3 0 1 1 0 6H10"],
      "Street Light Outage": ["sky", "M4 21h8M8 21V7a4 4 0 0 1 8 0v1m-4 4a4 4 0 0 1 8 0zM16 15v2m-4-2-1 1m9-1 1 1"],
      "Missed Waste Pick-up": ["sky", "M2 5h12v12H8m-4 0H2V5m12 4h4l4 5v3h-2m-4 0h-2M8 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0m12 0a2 2 0 1 1-4 0 2 2 0 1 1 4 0M6 9l4 4m0-4-4 4"]
    };
    const [tone, path] = paths[name];
    const badge = node("span", "", "art " + tone);
    badge.setAttribute("aria-hidden", "true");
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("focusable", "false");
    const drawing = document.createElementNS(ns, "path");
    drawing.setAttribute("d", path);
    svg.append(drawing);
    badge.append(svg);
    return badge;
  }

  COMMON.forEach(name => {
    const li = node("li"), button = node("button");
    button.type = "button";
    button.append(artwork(name), node("span", name));
    button.addEventListener("click", () => choose(name));
    li.append(button);
    byId("common-list").append(li);
  });

  function mode(name, focus) {
    const filing = name === "planning";
    const changed = name !== view;
    if (changed) {
      view = name;
      input.value = selected = "";
      stopFiling();
    }
    planning.hidden = !filing;
    byId("reported").hidden = filing;
    byId("page-question").textContent = filing ? "How long could it take?" : intro[0];
    byId("intro-text").textContent = filing
      ? "See when Boston might mark a new request closed. The clock starts when you file." : intro[1];
    const active = byId(filing ? "mode-planning" : "mode-reported");
    const other = byId(filing ? "mode-reported" : "mode-planning");
    active.setAttribute("aria-current", "page");
    other.removeAttribute("aria-current");
    if (changed && filing) { refresh(); }
    render();
    if (focus) {
      byId(name + "-title").focus({preventScroll: true});
      byId("modes").scrollIntoView({block: "nearest"});
    }
  }

  function navigate(focus) {
    // A bookmark for the help section or an unknown fragment still needs
    // a visible starting screen. Help within the guide preserves the view.
    if (!view && window.location.hash !== "#planning") { mode("reported", false); }
    if (window.location.hash === "#about") {
      byId("about").open = true;
      if (focus) { byId("about-title").focus(); }
    } else if (["", "#planning", "#reported"].includes(window.location.hash)) {
      mode(window.location.hash === "#planning" ? "planning" : "reported", focus);
    }
  }

  function filingVisible() {
    return view === "planning" && !suspended && !document.hidden && !planning.hidden;
  }

  function watchSlot() {
    window.clearTimeout(wake);
    if (!filingVisible()) { return; }
    // The expiration timer is independent of the periodic request. A pending
    // response cannot delay clearing an old number or advancing a slot.
    const {wait} = position();
    render();
    if (!wait) { return; }
    wake = window.setTimeout(() => {
      if (!filingVisible()) { return; }
      watchSlot();
      const {expired, badClock} = position();
      if ((expired || badClock) && !controller) { refresh(); }
    }, Math.max(1, Math.ceil(wait)));
  }

  function finish() {
    window.clearTimeout(timeout);
    controller = null;
    loading = false;
    watchSlot();
    if (filingVisible()) {
      sync = window.setTimeout(refresh, board && position().wait ? 3 * STEP : 60000);
    }
  }

  async function refresh() {
    if (!filingVisible()) { return; }
    const current = ++revision;
    if (controller) { controller.abort(); }
    window.clearTimeout(sync);
    window.clearTimeout(timeout);
    const request = new AbortController();
    const started = performance.now();
    controller = request;
    timeout = window.setTimeout(() => {
      if (current !== revision) { return; }
      revision += 1;
      request.abort();
      board = clock = null;
      finish();
    }, REQUEST_TIMEOUT);
    loading = true;
    render();
    try {
      // All filing choices arrive together. No issue-specific request.
      const response = await fetch("./decisions.json", {
        cache: "no-store", credentials: "omit", redirect: "error", mode: "same-origin",
        referrerPolicy: "no-referrer", signal: request.signal
      });
      if (current !== revision || !filingVisible()) { return; }
      const local = Date.now(), tick = performance.now();
      const readings = responseClocks(response.headers.get("Date"), response.headers.get("Age"), local);
      if (response.status !== 200 || response.redirected || !readings ||
          Number(response.headers.get("Content-Length")) > MAX_TEXT) { throw new Error(); }
      const payload = parse(await response.text());
      if (current !== revision || !filingVisible()) { return; }
      // A delayed event loop can run a response callback before an overdue timeout.
      if (!payload || request.signal.aborted || performance.now() - started >= REQUEST_TIMEOUT ||
          !acceptRelease(payload)) { throw new Error(); }
      clock = {low: Math.min(...readings), high: Math.max(...readings), local, tick, sourceLabel: bostonTime(payload.source_utc)};
      board = payload;
    } catch (_) {
      if (current !== revision) { return; }
      board = clock = null;
    } finally {
      if (current === revision) { finish(); }
    }
  }

  function stopFiling() {
    revision += 1;
    window.clearTimeout(wake);
    window.clearTimeout(sync);
    window.clearTimeout(timeout);
    if (controller) { controller.abort(); }
    controller = board = clock = null;
    loading = true;
    close();
    erase();
  }

  function hide() {
    suspended = true;
    stopFiling();
  }

  function resume() {
    if (document.hidden) { return; }
    suspended = false;
    refresh();
  }

  retry.addEventListener("click", refresh);
  byId("about-link").addEventListener("click", () => { byId("about").open = true; });
  window.addEventListener("hashchange", () => navigate(true));
  document.addEventListener("visibilitychange", () => { if (document.hidden) { hide(); } else { resume(); } });
  window.addEventListener("pagehide", () => {
    hide();
    input.value = selected = "";
    setToggle();
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted) { hide(); navigate(false); resume(); }
  });
  window.addEventListener("focus", () => {
    if (!filingVisible()) { return; }
    watchSlot();
    const {badClock, expired} = position();
    if ((badClock || expired) && !controller) { refresh(); }
  });
  byId("modes").hidden = false;
  input.value = "";
  setToggle();
  navigate(false);
  // Keep the static City links until the interactive routes are ready.
  const fallback = byId("guide-loading");
  if (fallback) { fallback.hidden = true; }
})();
