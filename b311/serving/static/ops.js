/* Operator page. All values are inserted with textContent, never as HTML. The token lives in a variable only. */
(function () {
  "use strict";
  var form = document.getElementById("token-form");
  var statusBox = document.getElementById("status");
  var board = document.getElementById("board");

  function el(tag, text, className) {
    var node = document.createElement(tag);
    if (text !== undefined && text !== null) { node.textContent = String(text); }
    if (className) { node.className = className; }
    return node;
  }
  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }
  function byId(id) { var node = document.getElementById(id); clear(node); return node; }
  function fact(list, label, value) {
    if (value === undefined || value === null || value === "") { value = "not available"; }
    list.appendChild(el("dt", label)); list.appendChild(el("dd", value));
  }
  function num(value, digits) {
    if (value === undefined || value === null || (typeof value === "number" && isNaN(value))) { return ""; }
    return typeof value === "number" ? value.toFixed(digits === undefined ? 3 : digits) : String(value);
  }
  function pct(value) { return (value === undefined || value === null) ? "" : (100 * value).toFixed(1) + "%"; }
  function table(holder, caption, columns, rows, empty) {
    if (!rows || !rows.length) { holder.appendChild(el("p", empty || "Nothing to show yet.")); return; }
    var t = document.createElement("table");
    t.appendChild(el("caption", caption));
    var head = document.createElement("thead"), hr = document.createElement("tr");
    columns.forEach(function (c) { var th = el("th", c.label, c.num ? "num" : ""); th.scope = "col"; hr.appendChild(th); });
    head.appendChild(hr); t.appendChild(head);
    var body = document.createElement("tbody");
    rows.forEach(function (r) {
      var tr = document.createElement("tr");
      columns.forEach(function (c) { tr.appendChild(el("td", c.format ? c.format(r[c.key], r) : (r[c.key] === undefined || r[c.key] === null ? "" : r[c.key]), c.num ? "num" : "")); });
      body.appendChild(tr);
    });
    t.appendChild(body);
    // A wide table scrolls sideways inside its own box. The box takes keyboard focus so that it can be scrolled without a mouse.
    var wrap = el("div", null, "table-wrap");
    wrap.tabIndex = 0; wrap.setAttribute("role", "region"); wrap.setAttribute("aria-label", caption);
    wrap.appendChild(t); holder.appendChild(wrap);
  }

  function render(data) {
    var m = data.monitoring || {}, service = data.service || {}, bundle = data.bundle || {};

    var alerts = byId("alerts"), open = (m.alerts && m.alerts.open) || [];
    if (data.monitoring_error) { alerts.appendChild(el("p", "The monitoring summary could not be read from private storage. The read-only token may have expired. What is shown below may be out of date.", "banner banner-warn")); }
    if (!data.monitoring) { alerts.appendChild(el("p", "No monitoring summary is available yet.")); }
    else if (!open.length) { alerts.appendChild(el("p", "None.")); }
    else {
      table(alerts, "Open alerts", [
        { key: "severity", label: "Severity" }, { key: "id", label: "Alert" },
        { key: "threshold", label: "Limit", num: true }, { key: "first_raised_at_utc", label: "Since (UTC)" },
        { key: "action", label: "What to do" }], open);
    }

    var s = byId("service"), latency = service.prediction_latency_ms_upper_bound || {}, counters = service.counters || {};
    var requests = service.requests || {}, total = 0, errors = 0;
    Object.keys(requests).forEach(function (k) { total += requests[k]; if (/ 5\d\d$/.test(k)) { errors += requests[k]; } });
    fact(s, "Ready", service.ready ? "yes" : "NO");
    fact(s, "Up for", service.uptime_seconds === undefined ? null : (service.uptime_seconds / 3600).toFixed(1) + " hours (since the last restart)");
    fact(s, "Requests since restart", total + " (" + errors + " server errors)");
    fact(s, "Prediction time, upper bound", latency.p50 === null || latency.p50 === undefined ? "no estimate requested since the restart" :
      "half within " + num(latency.p50, 0) + " ms, 95 in 100 within " + num(latency.p95, 0) + " ms");
    fact(s, "Answers", "forecast " + (counters.answer_supported || 0) + ", held " + (counters.answer_limited || 0) + ", no number " +
      (counters.answer_unsupported || 0) + ", data too old " + (counters.answer_unavailable || 0));
    fact(s, "Rejected input", "unknown issue type " + (counters.unknown_service || 0) + ", unknown neighborhood " + (counters.unknown_neighborhood || 0) +
      ", rate limited " + (counters.rate_limited || 0));
    fact(s, "Last bundle error", service.last_bundle_error || "none");

    var b = byId("bundle"), inService = m.in_service || {};
    fact(b, "Model version", bundle.model_version); fact(b, "Recipe", bundle.recipe); fact(b, "Bundle", bundle.bundle_id);
    fact(b, "City data current to", bundle.data_cutoff_boston_time ? bundle.data_cutoff_boston_time + " Boston time (" + num(bundle.data_age_hours, 1) + " hours old)" : null);
    fact(b, "Put in service", inService.activated_at_utc);
    fact(b, "Trees trained through", inService.trained_as_of);
    fact(b, "Model age at last refresh", inService.model_age_days == null ? null : num(inService.model_age_days, 1) + " days");
    fact(b, "Previous bundle", m.previous_bundle ? m.previous_bundle.bundle_id : null);
    fact(b, "Current publication", service.rolled_back_from ? "Operator rollback" :
      service.bundle_refresh && service.bundle_refresh.on_fallback ? "Using fallback" :
      service.bundle_refresh && service.bundle_refresh.last_error ? "Refresh failed" :
      !inService.bundle_id || !bundle.bundle_id ? null : inService.bundle_id === bundle.bundle_id ? "Matches the last job" : "Different from the last job");

    var src = byId("source"), source = m.source || {}, seen = m.observation || {};
    fact(src, "Snapshot", source.snapshot_id);
    fact(src, "Newest event in Boston time", source.newest_event_boston_time);
    fact(src, "Age at the last job", source.age_hours == null ? null : source.age_hours + " hours");
    fact(src, "Median time until publication", seen.median_delay_band);
    fact(src, "Time until 90% were published", seen.p90_delay_band);
    var q = m.quality_recent_window || {}, primary = q.primary || {};
    document.getElementById("quality-note").textContent = q.state === "qualified" && q.window ?
      "Requests opened from " + q.window.from + " to " + q.window.to + ". Mean Brier score " +
      primary.primary_brier + " on " + primary.cases + " requests. Lower is better." :
      "No reportable score. Check observation times, follow-up and disclosure limits.";
    table(byId("quality"), "Reported error ranges", [
      { key: "horizon_days", label: "Days" }, { key: "gap_band", label: "Forecast minus recorded closure" },
      { key: "ece_band", label: "Calibration error" }, { key: "brier", label: "Brier score" }],
      q.by_horizon, "Scores remain withheld until the reporting checks pass.");
    var d = byId("drift"), drift = m.drift || {};
    fact(d, "Coverage over the last week", drift.coverage_band);
    fact(d, "Forecast stability index", drift.forecast_stability_band);
    fact(d, "Change in service mix", drift.service_mix_band);
    fact(d, "Change within services", drift.within_service_change_band);
    fact(d, "Last monitoring update", m.generated_at_utc);
    fact(d, "Jobs paused", m.paused == null ? null : m.paused ? "yes" : "no");

    var rules = [];
    Object.keys(data.alert_rules || {}).forEach(function (id) { var r = data.alert_rules[id]; rules.push({ id: id, severity: r.severity, threshold: r.threshold, unit: r.unit, min_count: r.min_count, action: r.action }); });
    table(byId("rules"), "Every rule, its limit, the fewest cases it needs, and what to do", [
      { key: "id", label: "Alert" }, { key: "severity", label: "Severity" }, { key: "threshold", label: "Limit", num: true }, { key: "unit", label: "Measured as" },
      { key: "min_count", label: "Fewest cases", num: true }, { key: "action", label: "What to do" }], rules);
    board.hidden = false;
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    var token = document.getElementById("token").value;
    clear(statusBox); statusBox.appendChild(el("p", "Loading…", "busy")); board.hidden = true;
    fetch("/admin/dashboard", { headers: { Accept: "application/json", "X-Admin-Token": token } })
      .then(function (response) {
        if (response.status === 403) { throw new Error("The token was not accepted."); }
        if (!response.ok) { throw new Error("The service answered with status " + response.status + "."); }
        return response.json();
      })
      .then(function (data) { clear(statusBox); render(data); })
      .catch(function (error) {
        clear(statusBox);
        var box = el("div", null, "problem"); box.setAttribute("role", "alert"); box.appendChild(el("p", error.message || "The page could not be loaded."));
        statusBox.appendChild(box);
      });
  });
})();
