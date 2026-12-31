"use strict";
const fs = require("node:fs");
const assert = require("node:assert/strict");
const { parse, validate, decision } = require("../../b311/serving/static/beta.js");
const raw = fs.readFileSync(0, "utf8");
const value = parse(raw);
assert.ok(value);
assert.equal(parse(raw.replace('"schema":1', '"schema":1,"schema":1')), null);
assert.equal(validate(value), true);
const start = Date.parse(value.start_utc);
const end = Date.parse(value.end_utc);
const step = 300000;
assert.equal((end - start) / step, 425);
assert.equal(Object.keys(value.services).length, 23);
for (const [service, values] of Object.entries(value.services)) {
  assert.equal(decision(value, service, start - 1), "x");
  assert.equal(decision(value, service, end), "x");
  // Each decision() revalidates the entire table. Exercise both sides of every
  // change, plus fixed positions on constant rows and all steps of the clock fixture.
  const indexes = new Set([0, 1, 212, values.length - 1]);
  for (let i = 1; i < values.length; i++) {
    if (service === "Pothole" || values[i] !== values[i - 1]) {
      indexes.add(i - 1);
      indexes.add(i);
    }
  }
  for (const i of indexes) {
    assert.equal(decision(value, service, start + i * step), values[i]);
    assert.equal(decision(value, service, start + (i + 1) * step - 1), values[i]);
  }
}
assert.ok(value.services["Illegal Graffiti"].every(x => x === "x"));
process.stdout.write("verified");
