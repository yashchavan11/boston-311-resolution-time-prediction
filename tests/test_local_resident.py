"""Generated data only. All record transports are replaced with in-memory fakes."""
from __future__ import annotations

import contextlib
import email.utils
import http.client
import io
import json
import threading
import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import Mock, patch

import numpy as np

from b311.resident_lab import answers, conditional, ensemble, inputs, service, sources
from b311.resident_lab.http_site import PrivateServer

NOW = datetime(2026, 12, 27, 17, 0, tzinfo=timezone.utc)
FAKE = "BCS-" + "0" * 7 + "1"
FILED = "2026-12-27"
NAME = "Pothole"


def sample(**extra):
    return dict({
        "service_request_id": FAKE, "requested_datetime": "2026-12-27T16:30:00Z", "status": "open",
        "service_name": NAME, "updated_datetime": "2026-12-27T16:45:00Z", "notes": ["not inspected"],
        "description": "Artificial test description", "address": "must never escape",
        "media_url": "https://discard.invalid/", "extended_attributes": {"photos": ["do not load"]},
    }, **extra)


class Reply(io.BytesIO):
    def __init__(self, fields=None, code=200, **headers):
        payload = json.dumps(fields or sample()).encode("utf8")
        super().__init__(payload)
        self.status = code
        self.headers = {"Date": email.utils.format_datetime(NOW, usegmt=True),
                        "Content-Length": str(len(payload)), "Content-Type": "application/json", **headers}

    def getheader(self, key, default=None):
        return self.headers.get(key, default)


class Demo:
    roster = frozenset([NAME, "Illegal Graffiti"])
    clean = staticmethod(lambda s: "minimized" if s else "")

    def __init__(self):
        self.used = []

    def forecast(self, obs, mode, *, allow_words=False):
        self.used.append(mode)
        return {"reason": "ready", "method": "adaptive" if allow_words else "incumbent",
                "used_text": allow_words and bool(obs.words), "week": .26}


class RecordTests(unittest.TestCase):
    def read(self, d, text=True):
        return sources.read_case(json.dumps(d).encode("utf8"), FAKE, date.fromisoformat(FILED), NOW,
                                 Demo.roster, Demo.clean, include_text=text)

    def check_live(self, reply, permission=True):
        stub = Mock()
        stub.getresponse.return_value = reply
        client = sources.SingleCase(Demo.roster, Demo.clean, enabled=True)
        with patch.object(sources, "connection", return_value=stub):
            out = client.check(FAKE, FILED, permission, True, True, now=NOW)
        stub.request.assert_called_once()
        self.assertEqual(stub.request.call_args[0], ("GET", sources.CITY_PATH + FAKE + ".json"))
        self.assertFalse(set(stub.request.call_args[1]["headers"]) & {"Cookie", "Referer", "Authorization"})
        stub.close.assert_called_once()
        return out

    def test_shape_and_identity(self):
        self.assertEqual(sources.canonical("bcs " + "0000" + "01"), FAKE)
        for item in ("", "0" * 8, "ABC", "BCS-" + "4" * 10, "1" * 50, FAKE + "/something", FAKE + "?a",
                     "https://example.invalid/", "３" * 8, FAKE + ",other"):
            with self.assertRaises(sources.Refused):
                sources.canonical(item)
        valid = self.read([sample()])
        self.assertEqual(valid.state, "open")
        self.assertEqual(valid.words, "minimized")
        self.assertFalse(self.read(sample(), text=False).words)
        for x in ([sample(), sample()], sample(service_request_id="wrong"),
                  sample(requested_datetime="2026-12-26T18:30:00Z"), sample(requested_datetime="tomorrow"),
                  sample(updated_datetime="2026-12-27T16:10:00Z"), sample(private=True),
                  sample(updated_datetime="2026-12-27T17:00:01Z"), sample(updated_datetime=[]),
                  sample(extended_attributes={"blocked": True}), sample(public=False), sample(hidden=None),
                  sample(extended_attributes={"private": ""})):
            with self.assertRaises(sources.Refused):
                self.read(x)

    def test_no_transport_without_consent_or_permitted_day(self):
        client = sources.SingleCase(Demo.roster, Demo.clean, enabled=True)
        with patch.object(sources, "connection") as call:
            with self.assertRaises(sources.Refused):
                client.check(FAKE, FILED, False, True, True, now=NOW)
            for bad in ("2026-11-23", "2026-12-22", "2026-12-28", "2027-01-12", "2027-02-21"):
                with self.assertRaises(sources.Refused):
                    client.check(FAKE, bad, True, True, True, now=NOW + timedelta(days=80))
            for ref in ("", "invalid", "nonsense", "1" * 6 + "?"):
                with self.assertRaises(sources.Refused):
                    client.check(ref, FILED, True, True, True, now=NOW)
            with self.assertRaises(sources.Refused):
                sources.SingleCase(Demo.roster, Demo.clean).check(FAKE, FILED, True, True, True, now=NOW)
            call.assert_not_called()

    def test_status_evidence_and_conflicts(self):
        for patch_data, expected in [
            (dict(status="closed"), "closed"), (dict(status="in progress"), "open"),
            (dict(status="closed", transferred=True), "transferred"), (dict(times_reopened=1), "reopened"),
            (dict(reopened="maybe"), "unknown"), (dict(transferred="true"), "transferred"),
            (dict(extended_attributes={"transferred_at": "earlier"}), "transferred"),
            (dict(reopened=True, transferred=True), "unknown"), (dict(status="investigating"), "unknown"),
        ]:
            record = self.read(sample(**patch_data))
            self.assertEqual(record.state, expected)
            if expected != "open":
                self.assertEqual(record.words, "")
        self.assertIsNone(self.read(sample(service_name="unrecognized private label")).service)

    def test_confirmation_preserves_private_information(self):
        record = self.check_live(Reply())
        model = Demo()
        data = answers.answer(record, True, model, now=NOW, allow_words=True)
        self.assertEqual(data["moment"], "intake")
        self.assertEqual(data["tenth"], 3)
        self.assertEqual(data["until"], "2027-01-03T16:30:00Z")
        for text in (FAKE, "Artificial", "must never", "minimized", ".invalid", "description", "photos"):
            self.assertNotIn(text, json.dumps(data))
        result = answers.answer(record, False, model, now=NOW)
        self.assertIsNone(result["tenth"])
        self.assertEqual(model.used, ["intake"])

    def test_transport_freshness(self):
        observed = self.check_live(Reply(Age="25"))
        self.assertEqual(observed.checked, NOW - timedelta(seconds=25))
        for reply in [Reply(Age="120"), Reply(Date=email.utils.format_datetime(NOW - timedelta(seconds=180)), Age="90"),
                      Reply(Date="missing"), Reply(**{"Content-Type":"text/html"}), Reply(**{"Content-Length":"10000000"}),
                      Reply(**{"Content-Length":"2"}), Reply(**{"Content-Encoding":"gzip"})]:
            with self.assertRaises(sources.Refused):
                self.check_live(reply)

    def test_held_types_never_supply_words(self):
        model = Demo()
        model.roster = sources.HELD_SERVICES
        cleaner = Mock(side_effect=AssertionError("unexpected processing"))
        for label in model.roster:
            item = sample(service_name=label)
            obs = sources.read_case(json.dumps(item).encode(), FAKE, date.fromisoformat(FILED), NOW,
                                    model.roster, cleaner, include_text=True)
            self.assertEqual(answers.answer(obs, True, model, now=NOW)["reason"], "held")
            req = dict(service=label, filed=FILED, time="11:30", status="open", words="fiction")
            obs = answers.manual(req, model.roster, cleaner, NOW)
            self.assertEqual(answers.answer(obs, True, model, now=NOW)["reason"], "held")
        self.assertFalse(model.used)
        cleaner.assert_not_called()

    def test_status_confirmation_and_word_consent_are_independent(self):
        for original, words, expected in [(False, True, False), (True, False, False), (True, True, True)]:
            api = Mock()
            api.getresponse.return_value = Reply()
            cleaner = Mock(return_value="generated")
            target = sources.SingleCase(Demo.roster, cleaner, enabled=True)
            with patch.object(sources, "connection", return_value=api):
                observation = target.check(FAKE, FILED, True, original, words, now=NOW)
            self.assertEqual(bool(observation.words), expected)
            self.assertEqual(cleaner.called, expected)
            self.assertEqual(api.request.call_count, 1)

    def test_opt_out_is_not_an_unavailable_public_description(self):
        model = Demo()
        obs = sources.Observation(NAME, NOW - timedelta(minutes=30), NOW, "open")
        withheld = answers.answer(obs, True, model, now=NOW)
        missing = answers.answer(obs, True, model, now=NOW, allow_words=True)
        self.assertEqual(withheld["method"], "incumbent")
        self.assertEqual(missing["method"], "adaptive")
        self.assertFalse(withheld["usedText"] or missing["usedText"])
        broken = Mock(roster=model.roster)
        broken.forecast.return_value = {"reason": "ready", "method": "adaptive", "used_text": False, "week": .4}
        self.assertEqual(answers.answer(obs, True, broken, now=NOW)["reason"], "quality")

    def test_time_limiter_stores_only_clock_ticks_and_honors_pause(self):
        limiter = sources.Limiter()
        with patch.object(sources.time, "monotonic", side_effect=[10., 11., 14., 17., 20., 24., 25., 120., 202.]):
            limiter.take()
            with self.assertRaises(sources.Refused):
                limiter.take()
            for _ in range(3):
                limiter.take()
            with self.assertRaises(sources.Refused):
                limiter.take()
            limiter.pause("150")
            with self.assertRaises(sources.Refused):
                limiter.take()
            limiter.take()
            self.assertEqual(list(limiter.times), [10., 14., 17., 20., 202.])

    def test_single_call_and_no_redirect(self):
        for code in (301, 302, 403, 404, 429, 503):
            conn = Mock()
            conn.getresponse.return_value = Reply(code=code, Location="https://forbidden.invalid/")
            obj = sources.SingleCase(Demo.roster, Demo.clean, enabled=True)
            with patch.object(sources, "connection", return_value=conn):
                with self.assertRaises(sources.Refused) as err:
                    obj.check(FAKE, FILED, True, True, True, now=NOW)
                self.assertNotIn(FAKE, str(err.exception))
                conn.request.assert_called_once()
                conn.close.assert_called_once()
                with self.assertRaises(sources.Refused):
                    obj.check(FAKE, FILED, True, True, True, now=NOW)
                conn.request.assert_called_once()

    def test_boston_boundary(self):
        for d, t in [("2026-03-08", "02:15"), ("2026-11-01", "01:30"), (FILED, "20:17")]:
            with self.assertRaises(sources.Refused):
                sources.local_instant(date.fromisoformat(d), t, NOW)
        stamp = sources.local_instant(date.fromisoformat(FILED), "00:30", NOW)
        self.assertEqual(stamp.hour, 5)

    def test_separate_landmarks_and_terminal_states(self):
        for minutes, expected in [(4, "first"), (5, "intake"), (59, "intake"), (60, "remaining"), (1440, "remaining")]:
            model = Demo()
            obs = sources.Observation(NAME, NOW-timedelta(minutes=minutes), NOW, "open")
            x = answers.answer(obs, True, model, now=NOW)
            self.assertEqual(x["moment"] or x["reason"], expected)
            if expected == "remaining":
                self.assertEqual(x["until"], answers.iso(NOW+timedelta(days=7)))
        model = Demo()
        for state in ("closed", "reopened", "transferred", "unknown"):
            obs = sources.Observation(NAME, NOW-timedelta(hours=4), NOW, state)
            self.assertIsNone(answers.answer(obs, True, model, now=NOW)["tenth"])
        obs = sources.Observation("Illegal Graffiti", NOW-timedelta(hours=3), NOW, "open")
        self.assertEqual(answers.answer(obs, True, model, now=NOW)["reason"], "held")
        self.assertEqual(answers.answer(obs, True, model, now=NOW+timedelta(minutes=10))["reason"], "stale")
        self.assertFalse(model.used)

    def test_open_timing_and_capping(self):
        self.assertIsNone(conditional.frequency(.86, 50))
        self.assertIsNone(conditional.frequency(.45, 76))
        self.assertEqual(conditional.frequency(.32, 76), 3)
        self.assertIsNone(conditional.frequency(.99, 6))
        a = np.zeros((2,len(conditional.HOURS)))
        a[0,conditional.HOURS>=24]=.40
        a[1,conditional.HOURS>=24]=.10
        a[0,conditional.HOURS>=168]=.55
        self.assertAlmostEqual(conditional.chances(a,24.,1.)[2],.3)
        a[0,:]=1.
        self.assertIsNone(conditional.chances(a,24.,1.))

    def test_feature_encodings(self):
        z = np.array([0, 1, 2])
        x = inputs.clock_features(z,z,z*5,np.ones((3,3))*.2,np.zeros((3,11)))
        self.assertEqual(x.shape, (3,47))
        age = inputs.waiting_features(x,np.array([1.,24.,720.]),np.ones(3)*.55,z,z*5)
        self.assertEqual(age.shape, (3,67))
        with self.assertRaises(ValueError):
            inputs.clock_features(z,z,z,np.ones((3,3))*.2,np.zeros((3,11)))
        data = np.zeros((75,768))
        data[32:] = 1.
        state = inputs.TextState.learn(data,np.ones(75,bool),np.arange(32))
        self.assertFalse(state.center.any())

    def test_stack_first_block_and_no_later_targets(self):
        r = np.random.default_rng(23)
        n=3600
        labels = (r.random((n,1)) < np.array([.21,.44,.78])).astype(float)
        pred = {"incumbent": np.tile([.3,.4,.65],(n,1)), "bert": np.tile([.2,.45,.75],(n,1))}
        fold = np.repeat(np.arange(3),1200)
        issued = (fold + 1)*14*ensemble.DAY_NS
        gate = r.random(n)>.2
        clk = ensemble.ForecastClock(issued,issued-5,fold,gate)
        pubs = tuple((j+1)*14*ensemble.DAY_NS-10 for j in range(3))
        before,w = ensemble.compose(pred,tuple(pred),labels,clk,pubs)
        self.assertTrue(np.array_equal(w[0],[1.,0.]))
        self.assertTrue(np.array_equal(before[~gate],pred['incumbent'][~gate]))
        modified = labels.copy()
        modified[fold!=0]=1.-modified[fold!=0,::-1]
        after,_ = ensemble.compose(pred,tuple(pred),modified,clk,pubs)
        self.assertTrue(np.array_equal(before[fold<2],after[fold<2]))
        self.assertTrue(np.allclose(w.sum(1),1.))
        self.assertGreaterEqual(w.min(),0.)

class LocalHTTP(unittest.TestCase):
    def setUp(self):
        self.server=PrivateServer(service.Guide(service.Fictional()),preview=True)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join(timeout=3)
        self.server.server_close()

    def request(self, path, method="GET", value=None, **replace):
        options = {"Content-Type":"application/json", "Origin":"http://"+self.server.local_host,
                   "X-Request-Check":self.server.token}
        options.update(replace)
        conn = http.client.HTTPConnection("127.0.0.1",self.server.server_port,timeout=5)
        try:
            conn.request(method,path,json.dumps(value) if value else None,options)
            response=conn.getresponse()
            return response.status,dict(response.getheaders()),response.read()
        finally:
            conn.close()

    def test_local_headers_and_fixture(self):
        code,h,body=self.request("/")
        self.assertEqual(code,200)
        self.assertIn("no-store",h["Cache-Control"])
        self.assertEqual(h["Referrer-Policy"],"no-referrer")
        self.assertIn("frame-ancestors 'none'",h["Content-Security-Policy"])
        self.assertNotIn("Access-Control-Allow-Origin",h)
        self.assertIn(b'Invented preview',body)
        with patch.object(sources, "connection") as external:
            for key in service.EXAMPLES:
                code,headers,data=self.request("/example","POST",{"example":key})
                self.assertEqual(code,200)
                self.assertEqual(json.loads(data)["source"],"example")
            external.assert_not_called()
        self.assertEqual(self.request("/case")[0],404)

    def test_invented_server_cannot_contact_either_service(self):
        for settings in ({"board": "off"}, {"direct": "off"}, {"direct": 1}, {"direct": True}, {"board": True}):
            with self.assertRaises(ValueError):
                service.Guide(service.Fictional(), **settings)
        for settings in ({"board": "off"}, {"direct": "off"}, {"direct": 1}):
            with self.assertRaises(ValueError):
                service.Guide(Demo(), **settings)
        with self.assertRaises(ValueError):
            sources.SingleCase(Demo.roster, Demo.clean, enabled="off")
        with self.assertRaises(ValueError):
            PrivateServer(service.Guide(service.Fictional()))
        with self.assertRaises(ValueError):
            PrivateServer(service.Guide(Demo()), preview=True)
        for setting in ({"direct": True}, {"board": True}):
            with self.assertRaises(ValueError):
                PrivateServer(service.Guide(service.Fictional(), **setting), preview=True)
        options = json.loads(self.request("/options")[2])
        self.assertTrue(options["invented"])
        self.assertFalse(options["direct"])
        self.assertEqual(options["excluded"], [[a.isoformat(), b.isoformat()] for a,b in sources.BLOCKED_WINDOWS])
        with patch.object(sources, "connection") as one, patch.object(service, "connection") as board:
            self.assertEqual(self.request("/decisions.json")[0], 503)
            one.assert_not_called()
            board.assert_not_called()

    def test_example_text_is_restricted_to_intake(self):
        model = Demo()
        model.roster = service.Fictional.roster
        guide = service.Guide(model)
        for name, (issue, status, hours, text) in service.EXAMPLES.items():
            result = guide.analyze("/example", {"example": name})
            self.assertEqual(result["usedText"], bool(
                status == "open" and 5 / 60 <= hours < 1 and text and issue not in sources.HELD_SERVICES))

    def test_local_server_redacts_network_errors(self):
        self.server.guide = service.Guide(Demo(), direct=True)
        values = {"reference": FAKE, "permission": True, "filed": FILED, "original": True, "useWords": False}
        stub = Mock()
        stub.getresponse.side_effect = OSError("upstream " + FAKE)
        log = io.StringIO()
        with (patch.object(sources, "connection", return_value=stub),
              patch.object(sources, "date_field", return_value=date.fromisoformat(FILED)),
              contextlib.redirect_stdout(log), contextlib.redirect_stderr(log)):
            code, _, body = self.request("/case", "POST", values)
        self.assertEqual(code, 400)
        self.assertEqual(json.loads(body), {"error": "unavailable"})
        self.assertNotIn(FAKE, log.getvalue())
        stub.request.assert_called_once()
        stub.close.assert_called_once()

    def test_csrf_and_path_rejections(self):
        for headers in ({"Origin":"https://wrong.invalid"},{"X-Request-Check":"wrong"},
                        {"Host":"wrong.invalid"},{"Sec-Fetch-Site":"cross-site"},{"Content-Type":"text/plain"}):
            code,_,_=self.request("/case","POST",{"example":"street"},**headers)
            self.assertEqual(code,403)
        for bad in ("/case?reference=never", "/.git/config","/api","/missing"):
            self.assertNotEqual(self.request(bad)[0],200)

    def test_private_form_never_logged(self):
        values={"reference":FAKE,"permission":True,"filed":FILED,"original":True,"useWords":False}
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf),contextlib.redirect_stderr(buf):
            status,_,body=self.request("/case","POST",values)
        self.assertEqual(status,400)
        self.assertNotIn(FAKE,buf.getvalue()+body.decode())
        self.assertFalse(self.request("/options")[2].find(FAKE.encode())>=0)


def test_no_area_input_and_simulated_release_clock():
    import pandas as pd
    from b311.features import UNKNOWN
    from b311.resident_lab.predict import Structural, release_age
    from b311.models import TIME_SLOTS
    from b311.target import BIN_EDGES_DAYS

    model = Structural.__new__(Structural)
    model.roster = {NAME: 0}
    model.state = np.zeros((1, 1))
    model.meta = {"numerical": ["state_age_hours"], "slot_order": list(TIME_SLOTS)}
    model.trees = Mock()
    model.trees.predict_cif.return_value = np.zeros((1, len(BIN_EDGES_DAYS)))
    model.slot = np.zeros((1, 3, 3))
    model.forecast(NAME, pd.Timestamp("2026-11-22 13:15"))
    frame = model.trees.predict_cif.call_args.args[0]
    assert frame.iloc[0].neighborhood == UNKNOWN
    assert frame.iloc[0].state_age_hours == 4.75
    assert release_age(pd.Timestamp("2026-03-08 09:30")) == 24
    assert release_age(pd.Timestamp("2026-11-01 09:30")) == 26
    assert release_age(pd.Timestamp("2026-11-01 12:00")) == 3.5
