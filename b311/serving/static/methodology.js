/* A short explanation stays available even if the preview API is asleep. */
(function () {
  "use strict";
  function modelEvidence(data, config) {
    if (!data || !data.model_version || !["city", "example"].includes(data.data_origin) ||
        ((config.fixture === true || config.recorded === true) && data.data_origin !== "example")) {
      throw new Error("Unverified source");
    }
    var example = data.data_origin === "example";
    var banner = config.notice || "";
    if (example && !/invented|made-up/i.test(banner)) {
      banner = "Preview with made-up requests and estimates" + (banner ? " · " + banner : "");
    }
    return {
      notice: banner,
      label: example ? "Example records through" : "City records through",
      status: example ? "This version uses invented records. Its estimates cannot tell you how long a real request will take."
        : "Filing estimates use historical Boston 311 records. This page can’t verify the status of a real case."
    };
  }
  if (typeof window === "undefined" && typeof module === "object" && module.exports) {
    module.exports = { modelEvidence: modelEvidence };
    return;
  }
  var config = window.B311_CONFIG || {};
  var note = document.getElementById("preview-note");
  var facts = document.getElementById("data-facts");
  var status = document.getElementById("model-status");
  function notice(text) {
    if (text) { note.textContent = text; note.hidden = false; }
  }
  function show(label, value) {
    if (!value) { return; }
    var dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = label; dd.textContent = value;
    facts.appendChild(dt); facts.appendChild(dd);
  }
  notice(config.notice);
  var model = config.transport
    ? config.transport({ method: "GET", path: "/model" }).then(function (reply) { return reply.body; })
    : fetch((config.apiBase || "") + "/api/v1/model", { cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer" })
      .then(function (reply) { if (!reply.ok) { throw new Error("unavailable"); } return reply.json(); });
  model.then(function (data) {
    var evidence = modelEvidence(data, config);
    notice(evidence.notice);
    status.textContent = evidence.status;
    show("Model version", data.model_version);
    if (data.data_cutoff_boston_time) {
      show(evidence.label, data.data_cutoff_boston_time.replace("T", " ") + " Boston time");
    }
  }).catch(function () {
    status.textContent = "We couldn’t verify the data source or update time right now.";
  });
})();
