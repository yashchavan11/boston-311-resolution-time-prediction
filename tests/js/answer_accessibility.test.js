/* Pure helpers with invented text nodes. No browser or network. */
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { describeAnswer, canRefine } = require("../../b311/serving/static/app.js");

function result(subject, headline, ...paragraphs) {
  const nodes = { ".eyebrow": subject ? {textContent: subject} : null, ".headline": {textContent: headline} };
  const context = paragraphs.map((textContent) => ({textContent}));
  const attrs = {};
  return {
    attrs, context,
    querySelector(selector) { return nodes[selector]; },
    querySelectorAll(selector) {
      assert.equal(selector, ".status-line, .sentences p, .caveat, .stamp");
      return context;
    },
    setAttribute(key, value) { attrs[key] = value; }
  };
}

test("an open result describes status, estimate, caveat and Boston clock in reading order", () => {
  const lines = ["Open for 2 days", "About 4 in 10.", "Experimental estimate.", "As of Friday, 4 PM Boston time"];
  const card = result("Example issue", "A usual wait.", ...lines);
  const speech = describeAnswer("reported", card);
  assert.equal(card.attrs["aria-labelledby"], "reported-subject reported-headline");
  assert.deepEqual(card.attrs["aria-describedby"].split(" "), card.context.map((n) => n.id));
  assert.equal(new Set(card.context.map((n) => n.id)).size, lines.length);
  assert.equal(speech, "Example issue. A usual wait. Open for 2 days. About 4 in 10. Experimental estimate. As of Friday, 4 PM Boston time.");
});

test("a stale answer with no weekly sentence still announces when the status was known", () => {
  const card = result("Example", "Data out of date.", "Open as of Monday", "Monday, 9 AM Boston time");
  const speech = describeAnswer("reported", card);
  assert.equal(card.attrs["aria-describedby"], "reported-context-0 reported-context-1");
  assert.match(speech, /Open as of Monday\. Monday, 9 AM Boston time\.$/);
});

test("a keyboard neighborhood update includes the duration explanation and closure caveat", () => {
  const card = result("Example place", "Under an hour", "About half close by then.", "Closure may be recorded without work.", "4 PM Boston time");
  const spoken = describeAnswer("planning", card);
  assert.equal(spoken, "Example place. Under an hour. About half close by then. Closure may be recorded without work. 4 PM Boston time.");
  const bare = result(null, "No estimate.");
  assert.equal(describeAnswer("planning", bare), "No estimate.");
  assert.equal(bare.attrs["aria-labelledby"], "planning-headline");
  assert.equal(bare.attrs["aria-describedby"], undefined);
});

test("recordings without neighborhoods offer no comparison", () => {
  assert.equal(canRefine([], {offered: true}, ""), false);
  assert.equal(canRefine(undefined, {offered: false}, ""), false);
  assert.equal(canRefine(["Area"], {offered: false}, ""), false);
  assert.equal(canRefine(["Area"], {offered: true}, ""), true);
  assert.equal(canRefine(["Area"], {offered: false}, "Area"), true);
});
