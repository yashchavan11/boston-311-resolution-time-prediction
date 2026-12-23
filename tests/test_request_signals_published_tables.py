"""The tables this research has published hold nothing about fewer than 11 requests.

These tests read the aggregate tables in reports/request_signals and nothing else.
"""
from benchmarks.request_signals import common, suppression_audit


def test_no_published_table_breaks_the_rule():
    """Reads the aggregate tables in reports/request_signals only. It fails the day a table with a small group is committed."""
    findings = suppression_audit.scan(common.REPORTS)
    assert findings.empty, findings.to_dict("records")


def test_the_pilot_s_tables_are_gone_and_a_note_stands_in_their_place():
    folder = common.REPORTS / "text_pilot"
    assert sorted(p.name for p in folder.iterdir()) == ["WITHDRAWN.md"]
