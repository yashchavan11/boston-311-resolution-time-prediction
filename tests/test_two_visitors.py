"""The check that two visitors do not share one rate limit: its pacing, its limits on itself, and how it reads two reports."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "service"))

import two_visitors as check  # noqa: E402


def report(role, started, seconds, answers, refused_at=(), most=0, key="aaaa", late=0.0):
    return {"role": role, "address_key": key, "started_at": started, "ended_at": started + seconds, "began_late_by_seconds": late,
            "sent": sum(answers.values()), "answers": {str(k): v for k, v in answers.items()}, "refused_at_seconds": list(refused_at), "most_allowed_in_a_minute": most}


BYSTANDER = report("bystander", 1000, 170, {200: 85}, most=30, key="aaaa")
BURST = report("burst", 1045, 60, {200: 60, 429: 240}, most=60, key="bbbb")


class TestReadingTheTwoReports:
    def test_each_visitor_with_their_own_limit(self):
        found = check.verdict(BYSTANDER, BURST)
        assert found["result"] == "isolated" and found["bystander_refused"] == 0 and found["burst_refused"] == 240 and found["burst_most_allowed_in_a_minute"] == 60

    def test_what_staging_showed_one_visitor_counted_under_three_names_and_a_bystander_refused(self):
        bystander = report("bystander", 1000, 170, {200: 65, 429: 20}, refused_at=[60 + 2 * n for n in range(20)], most=30, key="aaaa")
        burst = report("burst", 1045, 60, {200: 174, 429: 126}, most=174, key="bbbb")
        found = check.verdict(bystander, burst)
        assert found["result"] == "grouped" and found["bystander_refused_during_the_burst"] == 20
        assert "refused 20 times" in found["why"][0] and "174 answers in a minute where the limit is 60" in found["why"][1]

    def test_a_bystander_refused_alone_is_enough(self):
        bystander = report("bystander", 1000, 170, {200: 84, 429: 1}, refused_at=[70], most=30)
        assert check.verdict(bystander, BURST)["result"] == "grouped"

    def test_a_little_over_the_limit_is_timing_and_not_a_second_name(self):
        assert check.verdict(BYSTANDER, report("burst", 1045, 60, {200: 64, 429: 236}, most=64, key="bbbb"))["result"] == "isolated"
        assert check.verdict(BYSTANDER, report("burst", 1045, 60, {200: 70, 429: 230}, most=70, key="bbbb"))["result"] == "grouped"

    @pytest.mark.parametrize("bystander, burst, reason", [
        (BYSTANDER, {**BURST, "address_key": "aaaa"}, "same address"),
        (report("bystander", 1050, 170, {200: 85}, most=30), BURST, "whole time"),
        (report("bystander", 1000, 60, {200: 30}, most=30), BURST, "whole time"),
        (BYSTANDER, report("burst", 1045, 60, {200: 300}, most=300, key="bbbb"), "never refused"),
        (BYSTANDER, report("burst", 1045, 60, {200: 60, 429: 140, 0: 100}, most=60, key="bbbb"), "no answer"),
    ])
    def test_it_says_so_when_it_cannot_tell(self, bystander, burst, reason):
        found = check.verdict(bystander, burst)
        assert found["result"] == "inconclusive" and any(reason in why for why in found["why"]), found["why"]

    def test_without_the_host_s_word_on_addresses_the_verdict_stands_and_says_what_it_assumed(self):
        found = check.verdict({**BYSTANDER, "address_key": None}, BURST)
        assert found["result"] == "isolated" and "assumed, not checked" in found["notes"][0]


class TestTheCheckItself:
    def test_the_busiest_minute(self):
        assert check.most_allowed_in_a_minute([[second, 200] for second in range(200)]) == 60
        assert check.most_allowed_in_a_minute([[0, 200], [59.9, 200], [60.0, 200]]) == 2
        assert check.most_allowed_in_a_minute([[0, 429], [1, 0]]) == 0

    def test_requests_go_out_at_the_stated_pace(self):
        now, asked = [1000.0], []

        def ask():
            asked.append(now[0])
            return 200
        answers = check.paced(ask, 1005.0, 4, 2.0, 1, clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
        assert asked == [1005.0, 1007.0, 1009.0, 1011.0] and [status for _, status in answers] == [200] * 4

    def test_time_lost_is_not_made_up_by_asking_faster(self):
        now, asked = [1000.0], []

        def slow():
            asked.append(now[0])
            now[0] += 5.0 if len(asked) == 2 else 0.0          # the second answer takes five seconds
            return 200
        check.paced(slow, 990.0, 5, 2.0, 1, clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
        assert asked[0] == 1000.0, "a late start begins now"
        assert all(later - earlier >= 2.0 for earlier, later in zip(asked, asked[1:])), asked

    @pytest.mark.parametrize("count, every", [(601, 1.0), (10, 0.05)])
    def test_it_cannot_be_turned_into_a_flood(self, count, every):
        with pytest.raises(SystemExit, match="at most 600 requests, and at most 10 a second"):
            check.run("burst", "http://127.0.0.1:9", 0.0, count, every, 6)

    def test_no_address_leaves_the_machine_and_none_can_be_worked_out(self, monkeypatch):
        def seen(address):
            monkeypatch.setattr(check, "fetch", lambda url, timeout=20.0: (200, f"fl=1\nh=example.org\nip={address}\nts=1\n".encode()))
            return check.address_key("https://example.org")
        key = seen("203.0.113.7")
        assert key and len(key) == 2 and seen("203.0.113.7") == key, "the same machine always reports the same"
        # The review turned the longer hash back into the address by trying all of them. With two characters, trying them all
        # leaves hundreds of candidates in this one small range, and sixteen million over all addresses.
        candidates = sum(seen(f"203.0.{a}.{b}") == key for a in range(256) for b in range(0, 256, 4))
        assert candidates > 40, f"only {candidates} addresses of a quarter of one /16 fit"
        monkeypatch.setattr(check, "fetch", lambda url, timeout=20.0: (404, b""))
        assert check.address_key("https://example.org") is None

    def test_the_verdict_ends_the_run_as_it_should(self, tmp_path, capsys):
        a, b = tmp_path / "bystander.json", tmp_path / "burst.json"
        a.write_text(json.dumps(BYSTANDER)); b.write_text(json.dumps(BURST))
        assert check.main(["verdict", "--bystander", str(a), "--burst", str(b)]) == 0
        printed = capsys.readouterr()
        assert json.loads(printed.out)["result"] == "isolated", "what is on the output is one JSON document"
        b.write_text(json.dumps(report("burst", 1045, 60, {200: 174, 429: 126}, most=174, key="bbbb")))
        assert check.main(["verdict", "--bystander", str(a), "--burst", str(b)]) == 1
        assert check.main(["verdict", "--bystander", str(a), "--burst", str(b), "--report-only"]) == 0
        b.write_text(json.dumps({**BURST, "address_key": "aaaa"}))
        assert check.main(["verdict", "--bystander", str(a), "--burst", str(b)]) == 3
