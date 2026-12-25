/* Exercise a saved demo with no browser and a transport that cannot access the network. */
"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");
const dir = path.resolve(process.argv[2], "static");
let attempted = false;
global.fetch = () => { attempted = true; throw new Error("a recording must be local"); };
global.window = {};
global.setTimeout = (fn) => queueMicrotask(fn);
const core = require(path.join(dir, "core.js"));
require(path.join(dir, "config.js"));
require(path.join(dir, "preview.js"));
const config = window.B311_CONFIG;
assert.equal(typeof config.hasRecordedHours, "function");
assert.equal(config.hasRecordedHours("Pothole", "2026-12-24"), false, "closed until the recording loads");

// Both UTC offsets in Boston are possible. A skipped hour has no matching
// instant and a repeated one has two, so neither is a unique filing time.
const boston = new Intl.DateTimeFormat("en-US", {timeZone: "America/New_York", hour: "2-digit", hourCycle: "h23"});
function uniqueHour(day, h) {
  const midnight = Date.parse(day + "T00:00:00Z");
  return [4, 5].filter(offset => Number(boston.format(midnight + (offset + h) * 3600000)) === h).length === 1;
}

let asked = 0;
async function ask(question, expected = 200) {
  const id = "invented-" + (++asked);
  const reply = await config.transport(core.requestFor(question, id));
  assert.equal(reply.status, expected);
  assert.equal(core.answerBelongs(question, id, reply), true);
  return reply.body;
}

async function test() {
  const options = await ask({kind: "options"});
  assert.equal(core.validCatalog(options), true);
  assert.equal(options.synthetic, true);
  assert.equal(config.recorded, true);
  assert.equal(config.today, config.recordedAtBostonTime.slice(0, 10));
  assert.equal(config.hasRecordedHours("unknown|issue", config.today), false);
  assert.equal(config.hasRecordedHours(options.services[0].name, config.today + "|00"), false);
  assert.equal(config.hasRecordedHours(null, null), false);
  const malformed = {kind: "described", service: options.services[0].name, reportedOn: config.today + "|00"};
  assert.equal((await ask(malformed, 422)).error.code, "outside_preview");
  assert.equal((await config.transport({method: "GET", path: "/model"})).body.model_version, "invented-city");
  const examples = await ask({kind: "samples"});
  assert.equal(typeof document, "undefined", "saved app logic must load without a browser");
  const {exampleGroups, issueArt} = require(path.join(dir, "app.js"));
  const groups = exampleGroups(examples.samples);
  const issues = groups.featured.concat(groups.issues);
  assert.equal(groups.featured.length, 3);
  assert.ok(groups.issues.length > 10);
  assert.deepEqual(new Set(issues.map(card => card.title)), new Set(options.services.map(service => service.name)));
  const cards = issues.concat(groups.exceptions);
  assert.equal(cards.length, examples.samples.length, "all recorded scenarios have separate destinations");
  assert.equal(new Set(cards.map(card => card.id)).size, cards.length);
  assert.deepEqual(new Set(cards.map(card => card.id)), new Set(examples.samples.map(sample => sample.id)));
  assert.equal(new Set(cards.map(card => card.title)).size, cards.length);
  assert.equal(new Set(cards.map(card => issueArt(card.icon)[1])).size, cards.length);
  for (const sample of examples.samples) {
    const answer = await ask({kind: "lookup", sample: sample.id}, sample.id === "offline" ? 503 : 200);
    if (answer.request) { assert.equal(answer.request.issue, sample.issue); }
  }
  await ask({kind: "lookup", sample: "not-an-example"}, 422);
  const olderChoices = new Set();
  for (const {name} of options.services) {
    for (const neighborhood of ["", ...options.neighborhoods]) {
      const reply = await ask({kind: "new", service: name, neighborhood});
      assert.equal(reply.synthetic, true);
      if (name === "Illegal Graffiti") {
        assert.equal(reply.answer.reason, "held_back");
        assert.equal(reply.estimate, null);
      }
    }
    for (let daysAgo = 0; daysAgo <= 60; daysAgo++) {
      const d = new Date(config.today + "T12:00:00Z");
      d.setUTCDate(d.getUTCDate() - daysAgo);
      const reportedOn = d.toISOString().slice(0, 10);
      const description = {kind: "described", service: name, reportedOn};
      const daily = await ask(description);
      const offersTime = daysAgo <= 1 || daily.alternative?.action === "time";
      assert.equal(config.hasRecordedHours(name, reportedOn), offersTime);
      if (daysAgo > 1) olderChoices.add(offersTime);
      if (!offersTime) {
        const refused = await ask({...description, reportedAt: "12:00"}, 422);
        assert.equal(refused.error.code, "outside_preview");
        continue;
      }
      for (let h = 0; h < 24; h++) {
        const reportedAt = String(h).padStart(2, "0") + ":00";
        const future = daysAgo === 0 && reportedAt > config.recordedAtBostonTime.slice(11, 16);
        if (future || !uniqueHour(reportedOn, h)) {
          const refused = await ask({...description, reportedAt}, 422);
          assert.equal(refused.error.code, "invalid_clock_time");
        } else {
          const body = await ask({...description, reportedAt});
          assert.equal(body.alternative, null);
          assert.equal(body.data_origin, "example");
        }
      }
    }
    await ask({kind: "described", service: name, reportedOn: config.today, reportedAt: "00:15"}, 422);
    await ask({kind: "described", service: name, reportedOn: config.today, reportedAt: "24:00"}, 422);
  }
  assert.deepEqual(olderChoices, new Set([true, false]));
  await assert.rejects(config.transport({method: "GET", path: "/options"}, {aborted: true}), e => e.kind === "network");
  assert.equal(attempted, false);
  console.log("Verified " + asked + " offline questions, no network calls.");
}

test().catch(() => {
  console.error("Local recording check failed at invented question " + asked);
  process.exitCode = 1;
});
