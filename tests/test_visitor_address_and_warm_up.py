"""Whose request is this, and how long does the first one wait?

Two faults were seen on the staging copy on 23 and 24 December 2026.

1. One visitor's burst limited another visitor. The service sat behind
   three proxies and was told it sat behind one, so it counted requests
   per proxy address and not per visitor. The host's edge (Cloudflare, in
   front of Render) states the visitor's address in a header of its own
   and refuses a request that brings its own copy. The service now counts
   by that header when the deployment names it.
2. After the free host woke the service, the first estimate took 11.5
   seconds, against a tenth of a second afterwards: the first answer of a
   time step computes a whole table. The table is now computed at start,
   in its own thread, and a request no longer holds up the health checks
   while one is computed.
"""

import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.serving.app import client_of, create_app, describe_client, rate_key
from tests.test_serving import NOW, TOKEN, bundle_dir, world  # noqa: F401 - fixtures

EDGE = "cf-connecting-ip"
ASK = "/api/v1/predictions"
QUESTION = {"service": "Pothole"}


class Fake:
    """A request as the service sees it: the connection's address and the headers."""

    def __init__(self, forwarded="", edge=None, peer="10.0.0.9"):
        from starlette.datastructures import Headers
        pairs = []
        if forwarded:
            pairs.append(("x-forwarded-for", forwarded))
        for value in ([edge] if isinstance(edge, str) else (edge or [])):
            pairs.append((EDGE, value))
        self.headers = Headers(raw=[(k.encode(), v.encode()) for k, v in pairs])
        self.client = type("Peer", (), {"host": peer})()


class TestTheAddressRequestsAreCountedUnder:
    def test_an_address_is_counted_whole_and_an_ipv6_visitor_by_network(self):
        assert rate_key("203.0.113.7") == "203.0.113.7" and rate_key(" 203.0.113.7 ") == "203.0.113.7"
        assert rate_key("2001:db8:1:2:aaaa:bbbb:cccc:dddd") == rate_key("2001:db8:1:2::1") == "2001:db8:1:2::/64"
        assert rate_key("2001:db8:1:3::1") != rate_key("2001:db8:1:2::1"), "another network is another visitor"
        assert rate_key("::ffff:203.0.113.7") == "203.0.113.7", "an IPv4 address written the IPv6 way is the same visitor"
        for junk in ("", "unknown", "203.0.113.7, 198.51.100.1", "203.0.113.999", "<script>", "203.0.113.7:443"):
            assert rate_key(junk) is None

    def test_the_edge_s_own_statement_wins_over_everything_a_visitor_can_write(self):
        honest = Fake("203.0.113.7, 198.51.100.20, 10.1.2.3", edge="203.0.113.7")
        lying = Fake("8.8.8.8, 9.9.9.9, 203.0.113.7, 198.51.100.20, 10.1.2.3", edge="203.0.113.7")
        assert client_of(honest, 1, EDGE) == client_of(lying, 1, EDGE) == "203.0.113.7"
        assert client_of(honest, 1) == "10.1.2.3", "without it, one trusted proxy means the last address, which is a proxy's"

    def test_what_was_seen_is_counted_and_no_address_is_in_any_counter(self):
        key, seen = describe_client(Fake("203.0.113.7, 198.51.100.20, 10.1.2.3", edge="203.0.113.7"), 1, EDGE)
        assert key == "203.0.113.7"
        assert seen == ["forwarded_addresses_3", "edge_address_is_forwarded_number_3_from_the_right", "counted_by_edge_address"]
        _, seen = describe_client(Fake("8.8.8.8, 203.0.113.7, 198.51.100.20, 10.1.2.3", edge="203.0.113.7"), 1, EDGE)
        assert seen == ["forwarded_addresses_4", "edge_address_is_forwarded_number_3_from_the_right", "counted_by_edge_address"], "a forged entry in front does not move it"
        _, seen = describe_client(Fake("198.51.100.20, 10.1.2.3", edge="203.0.113.7"), 1, EDGE)
        assert "edge_address_not_among_forwarded" in seen
        for names in (seen, describe_client(Fake("203.0.113.7"), 1)[1], describe_client(Fake(), 0)[1]):
            assert not any("." in name or ":" in name for name in names), "a counter name never holds an address"

    def test_without_the_edge_header_the_older_rules_apply(self):
        key, seen = describe_client(Fake("203.0.113.7, 198.51.100.20"), 2, EDGE)
        assert key == "203.0.113.7" and seen == ["forwarded_addresses_2", "edge_address_absent", "counted_by_forwarded_address"]
        key, seen = describe_client(Fake("", peer="192.0.2.50"), 1, EDGE)
        assert key == "192.0.2.50" and seen[-1] == "counted_by_connection_address"
        assert client_of(Fake("6.6.6.6, 7.7.7.7"), 0) == "10.0.0.9", "a header anyone can write is ignored unless the deployment says how many proxies there are"

    @pytest.mark.parametrize("edge", [["203.0.113.7", "198.51.100.1"], "203.0.113.7, 198.51.100.1", "not-an-address", ""])
    def test_an_edge_header_that_is_not_one_address_is_never_trusted(self, edge):
        key, seen = describe_client(Fake("203.0.113.9, 10.1.2.3", edge=edge), 1, EDGE)
        assert key == "10.1.2.3" and ("edge_address_unusable" in seen or "edge_address_absent" in seen) and seen[-1] == "counted_by_forwarded_address"


def staging_like(bundle_dir, **settings):
    return TestClient(create_app(bundle_dir, admin_token=TOKEN, rate_limit_per_minute=3, now=lambda: NOW, trusted_proxy_hops=1, warm_in_background=False, **settings))


def visitor(address, forged=None):
    """Headers as they reach the service on the staging host: the visitor, then two proxies. Every visitor shares the two proxies."""
    chain = ([forged] if forged else []) + [address, "198.51.100.20", "10.1.2.3"]
    return {"X-Forwarded-For": ", ".join(chain), "CF-Connecting-IP": address}


class TestOneVisitorDoesNotLimitAnother:
    def test_the_fault_seen_on_staging_everyone_behind_the_same_proxy_shared_one_limit(self, bundle_dir):
        service = staging_like(bundle_dir)                       # told it sits behind one proxy, as staging was
        assert [service.get(ASK, params=QUESTION, headers=visitor("203.0.113.7")).status_code for _ in range(4)] == [200, 200, 200, 429]
        assert service.get(ASK, params=QUESTION, headers=visitor("198.51.100.77")).status_code == 429, "a second visitor is refused for what the first one did"

    def test_counted_by_the_edge_s_address_each_visitor_has_their_own_limit(self, bundle_dir):
        service = staging_like(bundle_dir, client_address_header=EDGE)
        assert [service.get(ASK, params=QUESTION, headers=visitor("203.0.113.7")).status_code for _ in range(4)] == [200, 200, 200, 429]
        assert [service.get(ASK, params=QUESTION, headers=visitor("198.51.100.77")).status_code for _ in range(4)] == [200, 200, 200, 429]
        refused = service.get(ASK, params=QUESTION, headers=visitor("203.0.113.7"))
        assert refused.status_code == 429 and int(refused.headers["retry-after"]) >= 1, "the limit itself is as strict as before"

    def test_a_forged_forwarding_header_buys_no_extra_requests(self, bundle_dir):
        service = staging_like(bundle_dir, client_address_header=EDGE)
        codes = [service.get(ASK, params=QUESTION, headers=visitor("203.0.113.7", forged=f"192.0.2.{n}")).status_code for n in range(1, 7)]
        assert codes == [200, 200, 200, 429, 429, 429]

    def test_one_ipv6_network_is_one_visitor(self, bundle_dir):
        service = staging_like(bundle_dir, client_address_header=EDGE)
        codes = [service.get(ASK, params=QUESTION, headers=visitor(f"2001:db8:1:2::{n}")).status_code for n in range(1, 6)]
        assert codes == [200, 200, 200, 429, 429]
        assert service.get(ASK, params=QUESTION, headers=visitor("2001:db8:1:3::1")).status_code == 200

    def test_the_operator_sees_settings_without_individual_traffic_or_addresses(self, bundle_dir):
        service = staging_like(bundle_dir, client_address_header=EDGE)
        for address in ("203.0.113.7", "198.51.100.77", "203.0.113.7"):
            service.get(ASK, params=QUESTION, headers=visitor(address))
        service.get(ASK, params=QUESTION, headers={"X-Forwarded-For": "203.0.113.9, 10.1.2.3"})
        board = service.get("/admin/dashboard", headers={"X-Admin-Token": TOKEN}).json()["service"]
        assert not board["counters"] and "requests" not in board
        counters = service.app.state.metrics.snapshot()["counters"]
        assert counters["forwarded_addresses_3"] == 3 and counters["forwarded_addresses_2"] == 1
        assert counters["edge_address_is_forwarded_number_3_from_the_right"] == 3 and counters["counted_by_edge_address"] == 3
        assert counters["edge_address_absent"] == 1 and counters["counted_by_forwarded_address"] == 1
        assert board["requests_counted_by"] == {"edge_header": EDGE, "trusted_proxies": 1}
        text = str(board)
        for address in ("203.0.113", "198.51.100", "10.1.2.3"):
            assert address not in text, "no address reaches the operator page"

    def test_the_setting_can_come_from_the_environment(self, bundle_dir, monkeypatch):
        monkeypatch.setenv("B311_CLIENT_ADDRESS_HEADER", " CF-Connecting-IP ")
        monkeypatch.setenv("B311_TRUSTED_PROXY_HOPS", "1")
        service = TestClient(create_app(bundle_dir, admin_token=TOKEN, rate_limit_per_minute=1, now=lambda: NOW, warm_in_background=False))
        assert service.get(ASK, params=QUESTION, headers=visitor("203.0.113.7")).status_code == 200
        assert service.get(ASK, params=QUESTION, headers=visitor("198.51.100.77")).status_code == 200
        assert service.get(ASK, params=QUESTION, headers=visitor("203.0.113.7")).status_code == 429


class TestTheFirstAnswersAreComputedBeforeAnyoneAsks:
    def test_the_table_for_the_current_time_step_exists_before_the_first_request(self, bundle_dir):
        app = create_app(bundle_dir, admin_token=TOKEN, now=lambda: NOW, warm_in_background=False)
        predictor = app.state.service.predictor
        assert pd.Timestamp(NOW).floor("5min") in predictor._tables and app.state.service.warmed_in_seconds is not None
        tables_before = dict(predictor._tables)
        assert TestClient(app).get(ASK, params=QUESTION).status_code == 200
        assert dict(predictor._tables).keys() == tables_before.keys(), "the request was a lookup, not a computation"

    def test_in_the_background_it_does_not_hold_up_the_start(self, bundle_dir):
        app = create_app(bundle_dir, admin_token=TOKEN, now=lambda: NOW)
        deadline = time.time() + 20
        while app.state.service.warmed_in_seconds is None and time.time() < deadline:
            time.sleep(0.05)
        assert app.state.service.warmed_in_seconds is not None
        board = TestClient(app).get("/admin/dashboard", headers={"X-Admin-Token": TOKEN}).json()
        assert board["service"]["first_answers_computed_in_seconds"] == app.state.service.warmed_in_seconds

    def test_a_failed_warm_up_breaks_nothing(self, bundle_dir, monkeypatch):
        app = create_app(bundle_dir, admin_token=TOKEN, now=lambda: NOW, warm_in_background=False)
        service = app.state.service
        monkeypatch.setattr(service.predictor, "table_at", lambda step: (_ for _ in ()).throw(RuntimeError("no table today")))
        service.warm(NOW, in_background=False)                    # must not raise
        assert TestClient(app).get("/healthz").status_code == 200

    def test_without_a_bundle_there_is_nothing_to_warm(self, tmp_path):
        app = create_app(tmp_path / "nothing-here", admin_token=TOKEN)
        app.state.service.warm(NOW, in_background=False)
        assert app.state.service.warmed_in_seconds is None


class TestTheServiceAnswersWhileATableIsComputed:
    def test_a_health_check_is_not_held_up_by_a_slow_estimate(self, bundle_dir):
        app = create_app(bundle_dir, admin_token=TOKEN, now=lambda: NOW, warm_in_background=False)
        predictor = app.state.service.predictor
        real, entered = predictor.predict, threading.Event()

        def slow(*args, **kwargs):
            entered.set()
            time.sleep(1.5)
            return real(*args, **kwargs)
        predictor.predict = slow
        with TestClient(app) as service:
            answers = {}
            asking = threading.Thread(target=lambda: answers.update(estimate=service.get(ASK, params=QUESTION).status_code))
            asking.start()
            assert entered.wait(5), "the slow estimate started"
            started = time.perf_counter()
            assert service.get("/healthz").status_code == 200
            waited = time.perf_counter() - started
            asking.join(10)
        assert answers == {"estimate": 200}
        assert waited < 1.0, f"the health check waited {waited:.2f} s behind an estimate that took 1.5 s"
