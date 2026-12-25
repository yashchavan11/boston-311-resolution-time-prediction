/* The complaint directory stays independent of the preview transport. */
"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {issueChoices, issueArt, exampleGroups} = require("../../b311/serving/static/app.js");

const catalog = ["Pothole", "Illegal Parking", "Street Light Outage", "Illegal Graffiti", "Missed Waste Pick-up"]
  .map(name => Object.freeze({name}));
Object.freeze(catalog);

test("a committed choice is replaceable in one step, an edit is a new filter", () => {
  for (const {name} of catalog) {
    assert.equal(issueChoices(catalog, name, name).length, catalog.length);
    assert.deepEqual(issueChoices(catalog, name, "").map(s => s.name), [name]);
    assert.equal(issueChoices(catalog, "", name).length, catalog.length);
    assert.equal(issueChoices(catalog, "illEGal", name).length, 2);
  }
  assert.deepEqual(issueChoices(catalog, "zzz", "Pothole"), []);
  assert.equal(catalog[0].name, "Pothole");
});

test("common wording and punctuation can find a label without changing the catalog name", () => {
  for (const [term, expected] of [
    ["streetlight", "Street Light Outage"], ["lamp", "Street Light Outage"],
    ["  missed waste pickup ", "Missed Waste Pick-up"], ["Garbage", "Missed Waste Pick-up"],
    ["hole in road", "Pothole"]
  ]) {
    const results = issueChoices(catalog, term, "");
    assert.deepEqual(results.map(s => s.name), [expected]);
    assert.ok(catalog.includes(results[0]));
  }
  assert.deepEqual(issueChoices(catalog, "Ɵ", ""), []);
  assert.deepEqual(issueChoices(catalog, "#", ""), []);
});

test("featured issues take precedence even if an older fixture reuses them", () => {
  function sample(id, issue) { return {id, issue, shows: "Test scenario"}; }
  const groups = exampleGroups([
    sample("old", "Pothole"), sample("pothole", "Pothole"), sample("reopened","Street Light Outage"),
    sample("delayed", "Illegal Parking"), sample("another", " Pothole "), sample("street","STREET LIGHT OUTAGE"),
    sample("waste","Missed Waste Pick-up"), sample("offline","Pothole"), sample("pending","Request status"),
    sample("missing","Request status"), sample("missing","Request status"), sample("not a key","Invalid"),
    sample("waste","Invalid"), sample("something",""), null, {}, {issue:"Pothole"}
  ]);
  assert.deepEqual(groups.featured.map(s => s.id), ["pothole", "delayed", "reopened"]);
  assert.deepEqual(groups.issues.map(s => s.title), ["Missed Waste Pick-up"]);
  assert.deepEqual(groups.exceptions.map(s => s.id), ["offline", "pending", "missing"]);
  assert.equal(new Set(groups.exceptions.map(s => s.title)).size, 3);
  assert.deepEqual(issueArt("constructor"), issueArt("unknown service"));
});

test("each named example and each status has its own drawn symbol", () => {
  const names = ["Abandoned Vehicles", "Bridge Maintenance", "Construction Debris", "Fallen Tree or Branches",
    "Illegal Dumping or Disposal", "Illegal Graffiti", "Illegal Parking", "Improper Trash Storage", "Litter & Debris",
    "Missed Waste Pick-up", "Needle Pickup", "Overflowing Trash", "Park Groundskeeping", "Pothole", "Pruning Request",
    "Sidewalk Repair", "Street Light Outage", "unknown", "missing", "pending", "expired", "old-file", "offline", "removed"];
  const paths = names.map(name => issueArt(name)[1]);
  assert.equal(new Set(paths).size, names.length);
  assert.ok(!paths.includes(issueArt("fallback")[1]));
  for (const path of paths) { assert.match(path, /^M[0-9a-zA-Z .-]+$/); }
});
