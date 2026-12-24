/* Fills the methodology page with the model's own recorded facts. Text is inserted with textContent only. */
(function () {
  "use strict";

  function el(tag, text, className) {
    var node = document.createElement(tag);
    if (text !== undefined && text !== null) { node.textContent = text; }
    if (className) { node.className = className; }
    return node;
  }
  function fact(list, label, value) {
    if (value === undefined || value === null || value === "") { return; }
    list.appendChild(el("dt", label)); list.appendChild(el("dd", String(value)));
  }
  function table(caption, columns, rows) {
    var t = document.createElement("table");
    t.appendChild(el("caption", caption));
    var head = document.createElement("thead"), hr = document.createElement("tr");
    columns.forEach(function (c) { var th = el("th", c.label, c.num ? "num" : ""); th.scope = "col"; hr.appendChild(th); });
    head.appendChild(hr); t.appendChild(head);
    var body = document.createElement("tbody");
    rows.forEach(function (r) {
      var tr = document.createElement("tr");
      columns.forEach(function (c) { tr.appendChild(el("td", r[c.key] === undefined || r[c.key] === null ? "" : String(r[c.key]), c.num ? "num" : "")); });
      body.appendChild(tr);
    });
    t.appendChild(body);
    // A wide table scrolls sideways inside its own box. The box takes keyboard focus so that it can be scrolled without a mouse.
    var wrap = el("div", null, "table-wrap");
    wrap.tabIndex = 0; wrap.setAttribute("role", "region"); wrap.setAttribute("aria-label", caption);
    wrap.appendChild(t);
    return wrap;
  }

  var CONFIG = window.B311_CONFIG || {};
  var BASE = CONFIG.apiBase || "";
  // A preview replaces the service with recorded answers (CONFIG.transport). Otherwise the facts come from the service itself.
  var facts = CONFIG.transport
    ? CONFIG.transport({ method: "GET", path: "/model" }).then(function (reply) { if (reply.status !== 200) { throw new Error("status " + reply.status); } return reply.body; })
    : fetch(BASE + "/api/v1/model", { headers: { Accept: "application/json" } })
        .then(function (response) { if (!response.ok) { throw new Error("status " + response.status); } return response.json(); });
  facts
    .then(function (data) {
      var facts = document.getElementById("data-facts");
      var prov = data.provenance || {}, training = prov.training || {};
      fact(facts, "Model version", data.model_version);
      fact(facts, "City data current to", (data.data_cutoff_boston_time || "").replace("T", " ") + " Boston time");
      fact(facts, "This version of the data built", (data.created_at_utc || "").replace("T", " ").replace(/:\d\dZ$/, " UTC"));
      fact(facts, "Closing counts taken from cases opened", prov.counted_from);
      fact(facts, "Cases counted", prov.cases_counted !== undefined ? Number(prov.cases_counted).toLocaleString("en-US") : null);
      fact(facts, "Trained parts fitted on data up to", prov.trained_as_of);
      fact(facts, "Older-system cases used in training", training.legacy_cases !== undefined ? Number(training.legacy_cases).toLocaleString("en-US") : null);
      var rule = data.support_rule || {};
      if (rule.cases_for_a_forecast) {
        document.getElementById("support-rule").textContent = "An issue type gets a forecast when at least " + rule.cases_for_a_forecast +
          " of its cases from the last " + rule.window_days + " days are old enough to answer each of the 1-, 3- and 7-day questions, and at least " +
          rule.month_old_cases + " are a month old. With at least " + rule.cases_for_a_count + " recent cases it gets plain counts of what has happened so far. Below that it gets no number.";
      }
      if (data.description) { document.getElementById("model-kind").textContent = data.description; }

      var ev = data.evaluation || {};
      var holder = document.getElementById("accuracy-tables");
      if (ev.summary) { document.getElementById("accuracy-intro").textContent = ev.summary; }
      (ev.tables || []).forEach(function (t) { holder.appendChild(table(t.caption, t.columns, t.rows)); });
      var limits = document.getElementById("limits-list");
      (ev.known_limits || []).forEach(function (text) { limits.appendChild(el("li", text)); });
    })
    .catch(function () {
      document.getElementById("accuracy-intro").textContent = "The model's recorded accuracy could not be loaded right now.";
    });
})();
