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
  assert.equal((await config.transport({method: "GET", path: "/model"})).body.model_version, "invented-city");
  const examples = await ask({kind: "samples"});
  for (const sample of examples.samples) {
    await ask({kind: "lookup", sample: sample.id}, sample.id === "offline" ? 503 : 200);
  }
  await ask({kind: "lookup", sample: "not-an-example"}, 422);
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
      await ask(description);
      if (daysAgo === 1) {
        for (let h = 0; h < 24; h++) {
          await ask({...description, reportedAt: String(h).padStart(2, "0") + ":00"});
        }
      }
    }
    await ask({kind: "described", service: name, reportedOn: config.today, reportedAt: "00:15"}, 422);
  }
  await assert.rejects(config.transport({method: "GET", path: "/options"}, {aborted: true}), e => e.kind === "network");
  assert.equal(attempted, false);
  console.log("Verified " + asked + " offline questions, no network calls.");
}

test().catch(() => {
  console.error("Local recording check failed at invented question " + asked);
  process.exitCode = 1;
});
