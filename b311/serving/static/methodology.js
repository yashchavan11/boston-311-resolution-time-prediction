/* A short explanation stays available even if the preview API is asleep. */
(function () {
  "use strict";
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
    if (!data || !data.model_version) { throw new Error("unavailable"); }
    var demo = data.model_version === "invented-city";
    if (demo) {
      notice(config.notice || "Preview with made-up requests and estimates");
      status.textContent = "This demo uses invented records and a simple counting model. It tells you nothing about a real request.";
    }
    show("Model version", data.model_version);
    if (data.data_cutoff_boston_time) {
      show(demo ? "Example data through" : "Records through", data.data_cutoff_boston_time.replace("T", " ") + " Boston time");
    }
  }).catch(function () {
    status.textContent = "We couldn’t load the model’s data date right now.";
  });
})();
