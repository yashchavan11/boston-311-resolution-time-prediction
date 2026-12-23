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
        { key: "severity", label: "Severity" }, { key: "id", label: "Alert" }, { key: "value", label: "Value", num: true },
        { key: "threshold", label: "Limit", num: true }, { key: "count", label: "Cases", num: true }, { key: "first_raised_at_utc", label: "Since (UTC)" },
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
    fact(s, "Answers", "forecast " + (counters.answer_supported || 0) + ", counts only " + (counters.answer_limited || 0) + ", no number " +
      (counters.answer_unsupported || 0) + ", data too old " + (counters.answer_unavailable || 0));
    fact(s, "Rejected input", "unknown issue type " + (counters.unknown_service || 0) + ", unknown neighborhood " + (counters.unknown_neighborhood || 0) +
      ", rate limited " + (counters.rate_limited || 0));
    fact(s, "Last bundle error", service.last_bundle_error || "none");

    var b = byId("bundle"), inService = m.in_service || {};
    fact(b, "Model version", bundle.model_version); fact(b, "Recipe", bundle.recipe); fact(b, "Bundle", bundle.bundle_id);
    fact(b, "City data current to", bundle.data_cutoff_boston_time ? bundle.data_cutoff_boston_time + " Boston time (" + num(bundle.data_age_hours, 1) + " hours old)" : null);
    fact(b, "Put in service", inService.activated_at_utc ? inService.activated_at_utc + " (" + (inService.reason || "") + ")" : null);
    fact(b, "Previous bundle, kept for rollback", m.previous_bundle ? m.previous_bundle.bundle_id : "none");

    var src = byId("source"), source = m.source || {};
    fact(src, "Snapshot", source.snapshot_id); fact(src, "Newest event in the file", source.newest_event_boston_time);
    fact(src, "Age at the last job", source.age_hours === undefined ? null : source.age_hours + " hours");
    fact(src, "Cases in the last 7 days", source.cases_last_7_days);
    fact(src, "Missing service / neighborhood", pct(source.missing_service_share) + " / " + pct(source.missing_neighborhood_share));
    fact(src, "Service names never seen before", source.new_services && Object.keys(source.new_services).length ? JSON.stringify(source.new_services) : "none");
    var seen = m.observation || {};
    fact(src, "Already closed when first seen", seen.cases ? pct(seen.share_already_closed_when_first_seen) + " of " + seen.cases + " cases" : null);
    fact(src, "Hours from opening to first seen", seen.cases ? "median " + num(seen.median_hours_from_opening_to_first_seen, 1) + ", 90th percentile " + num(seen.p90_hours_from_opening_to_first_seen, 1) : null);
    fact(src, "Reopened / closure rewritten later", seen.cases ? seen.reopened_later + " / " + seen.closure_rewritten_later : null);

    var q = m.quality_recent_window || {}, primary = q.primary || {};
    document.getElementById("quality-note").textContent = q.window ? "Requests opened from " + q.window.from + " to " + q.window.to + ": " + (q.requests || 0) +
      " requests, " + (q.answered || 0) + " with a forecast. Primary measure (mean Brier score at 1, 3 and 7 days): " +
      (primary.primary_brier === null || primary.primary_brier === undefined ? "insufficient follow-up" : num(primary.primary_brier, 4) + " on " + primary.cases + " requests") + "." : "";
    table(byId("quality"), "By horizon, recent window", [
      { key: "horizon_days", label: "Days", num: true }, { key: "scored", label: "Scored", num: true }, { key: "pending", label: "Pending", num: true },
      { key: "observed_share", label: "Share closed", num: true, format: pct }, { key: "mean_forecast", label: "Average forecast", num: true, format: pct },
      { key: "gap", label: "Gap", num: true, format: function (v) { return num(v, 3); } }, { key: "brier", label: "Brier", num: true, format: function (v) { return num(v, 4); } }],
      q.by_horizon, "Insufficient follow-up: no forecast is old enough to score yet.");
    var kinds = [], pk = q.primary_by_kind || {};
    Object.keys(pk).forEach(function (k) { kinds.push({ kind: k, requests: pk[k].requests, cases: pk[k].cases, pending: pk[k].pending, primary_brier: pk[k].primary_brier }); });
    table(byId("kinds"), "By how the forecast was recorded", [
      { key: "kind", label: "Kind" }, { key: "requests", label: "Requests", num: true }, { key: "cases", label: "Had a forecast and scored", num: true }, { key: "pending", label: "Pending", num: true },
      { key: "primary_brier", label: "Primary measure", num: true, format: function (v) { return v === null || v === undefined ? "insufficient follow-up" : num(v, 4); } }], kinds, " ");

    var cond = q.conditional_check || {};
    table(byId("conditional"), "Requests not yet done when first seen: the chance of being done by each horizon, given that" +
      (cond.cases ? " (" + cond.cases + " requests, " + pct(cond.share_still_open_when_first_seen) + " still open then, first seen at a median age of " + num(cond.median_age_days_when_first_seen, 2) + " days)" : ""), [
      { key: "horizon_days", label: "Days", num: true }, { key: "asked", label: "Asked", num: true }, { key: "scored", label: "Scored", num: true }, { key: "pending", label: "Pending", num: true },
      { key: "observed_share", label: "Share done", num: true, format: pct }, { key: "mean_forecast", label: "Average forecast, given not done yet", num: true, format: pct },
      { key: "gap", label: "Gap", num: true, format: function (v) { return num(v, 3); } }, { key: "brier", label: "Brier", num: true, format: function (v) { return num(v, 4); } }],
      cond.by_horizon, "Nothing to compare yet: no stored forecast with its full curve is old enough.");

    table(byId("cohorts"), "Forecast against outcome by opening week", [
      { key: "opened_week", label: "Week of" }, { key: "kind", label: "Kind" }, { key: "horizon_days", label: "Days", num: true },
      { key: "scored", label: "Scored", num: true }, { key: "pending", label: "Pending", num: true },
      { key: "gap", label: "Gap", num: true, format: function (v, r) { return r.scored ? num(v, 3) : "insufficient follow-up"; } },
      { key: "brier", label: "Brier", num: true, format: function (v, r) { return r.scored ? num(v, 4) : ""; } }],
      (m.cohorts || []).filter(function (r) { return r.horizon_days === 1 || r.horizon_days === 7; }).slice(-60));

    var d = byId("drift"), drift = m.drift || {};
    fact(d, "Requests with a forecast, last 7 days", drift.share_answered_last_7_days === undefined ? null : pct(drift.share_answered_last_7_days) + " of " + drift.requests_last_7_days);
    fact(d, "Forecast stability index", drift.forecast_stability_index === undefined ? "insufficient history" : num(drift.forecast_stability_index, 3) +
      " (reference period: " + drift.days_in_reference_period + " days)");
    fact(d, "Average 7-day forecast", drift.mean_7_day_forecast ? pct(drift.mean_7_day_forecast.last_7_days) + " last 7 days, " + pct(drift.mean_7_day_forecast.before) + " before" : null);
    fact(d, "Jobs paused", m.paused ? "YES" : "no");

    table(byId("jobs"), "Job runs", [
      { key: "started_at_utc", label: "Started (UTC)" }, { key: "job", label: "Job" }, { key: "trigger", label: "Started by" }, { key: "status", label: "Result" },
      { key: "seconds", label: "Seconds", num: true }, { key: "error", label: "Error" }], m.jobs);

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
