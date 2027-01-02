"""Run the unified interface on loopback with generated records and fixed answers.

No model artifact, credentials or City requests. Never accepts a real lookup.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from b311.resident_lab.answers import iso
from b311.resident_lab.examples import EXAMPLES, EXAMPLE_CLOCK, UTC
from b311.resident_lab.trial import CHECKS
from deploy.reader import filing, gateway as web
from deploy.resident import app, assemble, protocol, worker


# Fixed alternatives for the same age, including each kind of context.
# The categories and bits here are chosen solely to demonstrate the UI.
WEEK_CASES = (
    ("Pothole", "Pothole open a week"),
    ("Pruning Request", "Tree pruning open a week"),
    ("Sidewalk Repair", "Sidewalk repair open a week"),
    ("Street Light Outage", "Streetlight open a week"),
)


def invented(label):
    """Construct the contracted synthetic schema without a trained model."""
    service, state, hours, _ = EXAMPLES[label]
    reason, moment, tenth, text = CHECKS[label]
    when = EXAMPLE_CLOCK if hours <= 72 else datetime(2026, 11, 10, 18, tzinfo=UTC)
    filed = when - timedelta(hours=hours)
    start = (filed if moment == "intake" else when) if moment else None
    record = dict(source="example", status=state, service=service, opened=iso(filed), checked=iso(when),
                  updated=None, elapsedMinutes=int((when - filed).total_seconds() // 60), reason=reason,
                  start=iso(start) if start else None, until=iso(start + timedelta(days=7)) if start else None,
                  tenth=tenth, method={"intake": "adaptive", "remaining": "incumbent"}.get(moment),
                  moment=moment, usedText=text)
    return web.serialize(record)


class InventedBoard:
    async def read(self):
        now = datetime.now(UTC)
        slot = now.replace(second=0, microsecond=0, minute=5*(now.minute//5))
        start, end = slot - filing.STEP, slot + timedelta(hours=1)
        values = {}
        for name in filing.SERVICES:
            answer = "x" if name == filing.HELD else "h5" if name in filing.DURATIONS else "f7-6"
            values[name] = [answer] * ((end-start) // filing.STEP)
        raw = protocol.compact({"schema": 1, "services": values, "start_utc": start.strftime(filing.CLOCK),
                                "end_utc": end.strftime(filing.CLOCK),
                                "source_utc": (start - filing.STEP).strftime(filing.CLOCK)})
        filing._verified_grid(raw, None, now)
        return raw

    def close(self):
        pass


def response(features):
    """Illustrative values kept identical across consent choices."""
    if (features.area is not None and 7 * 86400 <= features.age < 30 * 86400
            and protocol.SERVICES[features.service] in {name for name, _ in WEEK_CASES[1:]}):
        return protocol.compact(dict(state="limited"))
    value = dict(state="ready", method=protocol.route_name(features), tenth=3 if features.age >= 3600 else 5)
    if features.area is not None:
        # Exercise the current response shape. No input is evidence for this
        # fictional result, even when the visitor selects a neighborhood.
        value.update(days=7, area=False)
    return protocol.compact(value)


def replace_once(text, original, revised):
    if text.count(original) != 1:
        raise ValueError("The rehearsal must match the reviewed interface")
    return text.replace(original, revised)


def replace_region(text, first, following, revised):
    """Keep the hosted renderer intact. Refuse to patch a changed or ambiguous boundary."""
    if text.count(first) != 1 or text.count(following) != 1:
        raise ValueError("Check the walkthrough boundary")
    start = text.index(first)
    stop = text.index(following, start + len(first))
    return text[:start] + revised + text[stop:]


def fixtures():
    """Use the current browser contract with no model, visitor data or City client."""
    files = assemble.build(v2=True, areas=True, area_services=tuple(range(len(protocol.SERVICES))))
    html = files["index.html"].decode()
    source, = re.findall(r'<input id="reference"[^>]+>', html)
    choices = ("Recent pothole", "Streetlight out for 12 hours", "Closed park report", "Transferred fallen branch",
               "Reopened sidewalk report", "Just reported", "Unrecognized service")
    choices += tuple(title for _, title in WEEK_CASES)
    options = "".join(f'<option value="{n:06}">{label}</option>' for n, label in enumerate(choices, 1))
    html = replace_once(html, source, '<select id="reference" aria-describedby="lookup-note" required>'
                        '<option value="">Select an invented report</option>' + options + '</select>')
    html = replace_once(html, '</header>', '</header><aside class="practice" role="note">'
                        'Local walkthrough · Invented reports and fixed answers · No live predictions</aside>')
    html = replace_once(html, 'Boston 311 report number', 'Invented report')
    html = replace_once(html, 'Your browser sends the number directly to Boston.',
                        'The response is generated in this browser. No City lookup takes place.')
    html = replace_once(html, 'Use a report number', 'Choose an invented report')
    html = replace_once(html, 'Check a real report', 'Choose an invented report')
    html = replace_once(html, 'Use your own details', 'Use invented details')
    html = replace_once(html, 'No City lookup. We’ll use the information you provide.',
                        'Use fictional details only. These illustrative answers are fixed.')
    html = replace_once(html, 'The model receives selected words, issue type and timing.',
                        'The local test server receives filtered words, issue type and timing.')
    html = replace_once(html, 'Only selected words go to the model, after you confirm.',
                        'Only selected words go to the local test server, after confirmation.')
    html = replace_once(html, 'Check a public Boston 311 report and see how long it might stay open.',
                        'Choose an invented report. The answers are fixed for this walkthrough.')
    html = replace_once(html, 'Boston 311 Wait Times · Check your report', 'Boston 311 · Offline walkthrough')
    label = 'If you choose one, the model receives that neighborhood.'
    if html.count(label) != 3:
        raise ValueError("Check the three area controls")
    html = html.replace(label, 'Try a sample neighborhood. It will not change the fixed answer.')
    html = replace_region(
        html, '<div><h3>What the prediction means</h3>', '</details>\n</main>',
        '<div><h3>How to try the example</h3>'
        '<p>Change the wait from two minutes to four hours. Watch where the week starts.</p>'
        '<p id="guide-deadline">All numbers are invented. Nothing here predicts a real outcome.</p></div>'
        '<div><h3>What stays local</h3><p>Only use fictional details. The local server receives '
        'the selected options. It has no City lookup or fitted model.</p>'
        '<p id="area-privacy" hidden>Words and neighborhoods exercise the form without changing the answer.</p>'
        '<p>Official links open separate websites.</p></div></div>\n')
    files["index.html"] = html.encode()
    files["resident.css"] += (b"\n.practice{max-width:65rem;margin:10px auto;padding:12px 16px;"
                              b"color:#172b29;background:#ffe2a8;border-radius:12px;font:600 1rem/1.4 system-ui}"
                              b"#erase-ref{display:none}#reference{width:100%;max-width:100%}\n")
    files["lookup.js"] = replace_once(files["lookup.js"].decode(),
                                      "https://311.boston.gov/open311/v2/requests/", "/disabled/").encode()
    js = files["app.js"].decode()
    stub = Path(__file__).with_suffix(".js").read_text(encoding="utf8")
    final = '["Other fictional service","open",900,""]'
    extra = [protocol.compact([service, "open", 604800, "Broken area near the road"]).decode()
             for service, _ in WEEK_CASES]
    stub = replace_once(stub, final, ",\n    ".join([final, *extra]))
    js = replace_once(js, "const checkCity=policy.makeReader(fetch.bind(window),Date.now,performance.now.bind(performance));", stub)
    # Strip both published tables and the historical statements together.
    def bits(index):
        data = {name: ("1" if name == WEEK_CASES[index][0] else "0") + "0" * 22 for name in protocol.SERVICES}
        return protocol.compact(data).decode()
    js = replace_region(js, '  const SAME_SERVICE=Object.freeze(', '  const validTables=',
                        '  const SAME_SERVICE=Object.freeze(' + bits(2) + ');\n'
                        '  const LONGER_WAIT=Object.freeze(' + bits(3) + ');\n')
    js = replace_once(js, 'heading=remaining?"How similar waits went":"This wait is longer than usual";',
                      'heading=remaining?"Example · How similar waits went":"Example · This wait is longer than usual";')
    js = replace_region(js, '        summary=remaining?', '        method="This comparison uses only',
                        '        summary=remaining?"In this made-up example, most similar reports were still open a week later.":\n'
                        '          "In this made-up example, most reports had already been marked closed by this point.";\n'
                        '        caution="This is a fictional comparison. A report can close before work is done.";\n')
    js = replace_once(js, "Check a public Boston 311 report and see how long it might stay open.",
                      "Choose a generated report to explore the result screen.")
    js = replace_once(js, "Choose an issue and change the wait to see what the model predicts.",
                      "Choose an issue and change the wait to see an illustrative answer.")
    js = replace_once(js, "Your browser filters the description. No photos, address or City notes are sent.",
                      "Only the local test server receives the selected words.")
    js = replace_once(js, "Only selected words go to the model. Leave out personal details.",
                      "Only the local test server receives the selected words.")
    js = replace_region(js, '$("guide-deadline").textContent=', 'if(districts.length){', '')
    js = replace_once(js, "Try it with or without selected words. Rounding can give the same answer.",
                      "The sample description does not change this fixed answer.")
    js = replace_region(js, '$("basis").hidden=!numerical;', '$("explain-title").textContent=',
                        '$("basis").hidden=false;\n'
                        '    $("basis").textContent="Illustration only. No live forecast.";\n    ')
    js = replace_once(js, 'detail("Historical records through","Nov 22, 2026");',
                      'detail("Source","Invented example");')
    js = replace_once(js, 'heading=chance+" "+windowText;',
                      'heading="Example · "+chance+" "+windowText;')
    js = replace_once(js, '"This estimate runs through "', '"In this example, the estimate runs through "')
    js = replace_once(js, '"As of ":"Retrieved "', '"As of ":"Simulated "')
    js = replace_once(js, 'manualReport?"Calculated":"Retrieved"', 'manualReport?"Entered":"Simulated"')
    js = js.replace("Starting the model. This can take about 15 seconds…", "Preparing the local example…")
    js = js.replace("Calculating your estimate…", "Preparing the local example…")
    js = replace_once(js, '$("method").textContent=method;',
                      '$("method").textContent=info.reason==="match"?"Review the invented details before continuing.":'
                      '"Illustration only. No City lookup or trained model was used.";')
    if "Nov 22, 2026" in js:
        raise ValueError("Historical evidence must stay out of the walkthrough")
    files["app.js"] = js.encode()
    planning = replace_once(files["beta.js"].decode(), '"City records through "', '"Example clock · "')
    planning = replace_once(planning, 'const subject = node("span", selected, "sr-only");',
                            'const subject = node("span", "Illustration only · " + selected, "sr-only");')
    planning = replace_once(planning, 'Accuracy for new filings is still being checked.',
                            'Fixed example. No City records or model were used.')
    files["beta.js"] = planning.encode()
    return {("/" if f == "index.html" else "/"+f): (app.MEDIA[f], data) for f, data in files.items()}


def walkthrough():
    reader = app.Reader(fixtures(), invented, response, len(worker.WORDS), local=True, board=InventedBoard())

    async def local(scope, receive, send):
        async def confined(message):
            if message["type"] == "http.response.start":
                headers = [(k, v.replace(b" https://311.boston.gov/open311/v2/requests/", b""))
                           for k, v in message["headers"]]
                message = dict(message, headers=headers)
            await send(message)
        await reader(scope, receive, confined)

    return local


def main():
    import uvicorn

    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--port", default=8771, type=int)
    args = options.parse_args()
    if not (1024 <= args.port <= 65535 and sys.flags.isolated and sys.dont_write_bytecode):
        options.error("Use python -I -B and a port between 1024 and 65535")
    service = walkthrough()
    print(f"Local rehearsal with invented answers at http://127.0.0.1:{args.port}/", flush=True)
    try:
        uvicorn.run(service, host="127.0.0.1", port=args.port, http="h11", lifespan="on", ws="none",
                    workers=1, access_log=False, proxy_headers=False, server_header=False, log_level="error")
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
