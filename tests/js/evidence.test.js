/* Pure rendering and compatibility checks. No network or browser. */
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const staticRoot = path.join(__dirname, "..", "..", "b311", "serving", "static");
let attempted = false;
const previousFetch = global.fetch;
global.fetch = () => { attempted = true; throw new Error("Unexpected service access"); };
test.after(() => {
  global.fetch = previousFetch;
  assert.equal(attempted, false);
});

const core = require(path.join(staticRoot, "core.js"));
const page = require(path.join(staticRoot, "app.js"));
const methods = require(path.join(staticRoot, "methodology.js"));

function catalog(origin, isolated = false) {
  return {
    resident_interface: "filing-1", data_origin: origin, synthetic: isolated,
    model_version: isolated ? "invented-city" : "same-version-on-both",
    services: [{name:"Example service", status:"supported"}], common_services: [], neighborhoods: [],
    features: isolated ? {open_requests: "counted", lookup: "synthetic", open_requests_validated: false}
                       : {open_requests: "off", lookup: "off", open_requests_validated: null},
    data_cutoff_boston_time: "2026-01-01T08:30:00"
  };
}
function reply(origin, isolated = false) {
  return {
    data_origin: origin, synthetic: isolated, answered_at_boston_time: "2026-01-02T12:17:00",
    answer: {kind:"new_request"}, estimate: {},
    source: {updated_boston_time: "2025-12-31T08:31:00", is_stale: true, is_expired: false, is_future: false}
  };
}

for (const isolated of [false, true]) {
  test("example data stays labelled across pages in " + (isolated ? "isolated" : "ordinary") + " mode", () => {
    const options = catalog("example", isolated);
    assert.ok(core.validCatalog(options));
    assert.ok(core.matchingEvidence(options, "new", reply("example", isolated)));
    // A separate static host does not have the special local config override.
    for (const config of [{}, {notice:"Test environment"}, {fixture:true}, {recorded:true}]) {
      const intro = page.evidenceCopy(options, config);
      assert.ok(intro.example);
      assert.match(intro.banner, /made-up|invented/);
      assert.match(intro.footer, /invented/);
      assert.doesNotMatch(intro.footer, /Analyze Boston|City records/);
      const facts = methods.modelEvidence(options, config);
      assert.match(facts.notice, /made-up|invented/);
      assert.match(facts.status, /invented/);
      assert.equal(facts.label, "Example records through");
    }
    assert.equal(core.matchingEvidence(options, "lookup", {synthetic:true, answer:{}}), isolated);
    assert.equal(core.matchingEvidence(options, "described", {synthetic:true, answer:{}}), isolated);
    assert.equal(core.matchingEvidence(options, "lookup", {synthetic:true, data_origin:"city", answer:{}}), false);
  });
}

test("the same model name cannot stand in for the source flag", () => {
  const real = catalog("city");
  const mock = catalog("example");
  assert.ok(core.validCatalog(real));
  assert.equal(real.model_version, mock.model_version);
  assert.ok(core.matchingEvidence(real, "new", reply("city")));
  assert.equal(core.matchingEvidence(real, "new", reply("example")), false);
  assert.equal(core.matchingEvidence(mock, "new", reply("city")), false);
  assert.equal(core.matchingEvidence(mock, "new", reply("example", true)), false);
  assert.equal(core.validCatalog(real, true), false);
  assert.equal(core.validCatalog(catalog("city", true)), false);
  assert.equal(page.evidenceCopy(real, {}).example, false);
  assert.match(page.evidenceCopy(real, {}).footer, /Analyze Boston/);
  assert.equal(methods.modelEvidence(real, {}).label, "City records through");
  assert.throws(() => methods.modelEvidence(real, {fixture:true}), /Unverified/);
  assert.throws(() => methods.modelEvidence(real, {recorded:true}), /Unverified/);
  for (const invalid of [true, false, "", undefined, null, "other"]) {
    assert.equal(core.validCatalog(catalog(invalid)), false);
    assert.equal(core.matchingEvidence(real, "new", reply(invalid)), false);
    assert.throws(() => methods.modelEvidence(catalog(invalid), {}), /Unverified/);
  }
});

test("a fallback answer uses its own records date, separately from the calculation time", () => {
  const options = catalog("city");
  const answer = reply("city");
  assert.ok(core.matchingEvidence(options, "new", answer));
  const info = page.filingEvidence(answer);
  assert.equal(info.stamp, "City records through Dec 31, 2025 at 8:31 AM Boston time");
  assert.match(info.warning, /older than usual/);
  assert.match(info.generated, /Jan 2, 2026 at 12:17 PM Boston time/);
  const details = [{type:"text", text:"The City's records behind this are older than usual."}, {type:"link"}];
  const drawn = page.filingDetails(details, info, false);
  assert.deepEqual(drawn.map(block => block.type), ["text", "link"]);
  assert.equal(drawn[0].text, info.generated);
  assert.equal(details.length, 2);
  assert.doesNotMatch(page.evidenceCopy(options, {}).footer, /Jan 1/);
  answer.source.updated_boston_time = "2026-01-02T09:30:00";
  answer.source.is_stale = false;
  const updated = page.filingEvidence(answer);
  assert.match(updated.stamp, /Jan 2, 2026 at 9:30 AM/);
  assert.equal(updated.warning, "");
});

test("a mock answer cannot inherit a City source claim from a previous renderer", () => {
  const info = page.filingEvidence(reply("example"));
  assert.match(info.stamp, /^Example records through/);
  const original = [{type:"text", text:"This estimate comes from the City's public records of past requests of this type."}];
  const revised = page.filingDetails(original, info, true);
  assert.match(revised[0].text, /invented records/);
  assert.doesNotMatch(JSON.stringify(revised), /City's public records/);
  assert.match(original[0].text, /City's public records/);
  const warning = {type:"text", text:"These example records are older than usual."};
  assert.deepEqual(page.filingDetails([warning], info, true), [{type:"text", text:info.generated}]);
});

test("future, expired or unverifiable data cannot generate a number", () => {
  const options = catalog("city");
  const body = reply("city");
  for (const invalid of [undefined, "2025-13-01T00:00:00", "2026-02-30T00:00:00", "unknown", ""]) {
    assert.equal(core.matchingEvidence(options, "new", {...body, source:{...body.source, updated_boston_time:invalid}}), false);
  }
  assert.equal(core.matchingEvidence(options, "new", {...body, source:null}), false);
  assert.equal(core.matchingEvidence(options, "new", {...body, source:{...body.source, is_stale:undefined}}), false);
  for (const key of ["is_future", "is_expired"]) {
    const aged = {...body, source:{...body.source, [key]:true}};
    assert.equal(core.matchingEvidence(options, "new", aged), false);
    const refused = {...aged, answer:{kind:"no_estimate"}, estimate:null};
    assert.ok(core.matchingEvidence(options, "new", refused));
    const timing = page.filingEvidence(refused);
    assert.equal(timing.generated, "");
    if (key === "is_future") {
      assert.equal(timing.stamp, "");
      assert.match(timing.warning, /verify/);
    }
  }
});
