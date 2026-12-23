"""Nothing is written or printed for fewer than 11 requests, and nothing held back can be worked out from what is written.

Every table in this file is invented. One test at the end reads the tables this research has published, which are
aggregates, and no test reads anything a resident wrote.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.request_signals import common, report_fields, suppression_audit, text_pilot

PACKAGE = Path(common.__file__).resolve().parent


# ---------------------------------------------------------------------------
# The rule's three parts
# ---------------------------------------------------------------------------

def test_a_count_from_one_to_ten_is_masked_with_its_values_and_zero_is_kept():
    table = pd.DataFrame({"service": ["a", "b", "c", "d"], "requests": [0, 1, 10, 11], "share": [0.0, 1.0, 0.3, 0.4]})
    masked = common.mask_small_counts(table, {"requests": ["share"]})
    assert masked["requests"].tolist() == [0, "under 11", "under 11", 11]
    assert masked["share"].iloc[0] == 0.0 and pd.isna(masked["share"].iloc[1]) and pd.isna(masked["share"].iloc[2]) and masked["share"].iloc[3] == 0.4
    assert table["requests"].tolist() == [0, 1, 10, 11]                       # the table it was given is untouched
    assert common.small_count_cells(table, ["requests"]) == 2 and common.small_count_cells(masked, ["requests"]) == 0


def test_a_value_is_blanked_by_the_requests_it_was_computed_from_not_by_the_row_s_count():
    # 12 cases, all found, 3 of them described: the share found rests on 12, the English share and the median on 3
    table = pd.DataFrame({"cell": ["small inside", "large"], "cases": [12, 400], "_found": [12, 380], "_described": [3, 300],
                          "with_description": [0.25, 0.79], "likely_english": [0.67, 0.9], "median_words": [4.0, 9.0]})
    out = common.blank_where_fewer(table, {"_found": ["with_description"], "_described": ["likely_english"]})
    out = common.blank_unsafe_quantiles(out, "_described", {"median_words": 0.5})
    assert out["with_description"].tolist() == [0.25, 0.79]
    assert pd.isna(out["likely_english"].iloc[0]) and out["likely_english"].iloc[1] == 0.9
    assert pd.isna(out["median_words"].iloc[0]) and out["median_words"].iloc[1] == 9.0


def test_a_denominator_of_zero_or_missing_blanks_the_value():
    table = pd.DataFrame({"_n": [0, np.nan, 11], "share": [0.0, 0.5, 0.5]})
    out = common.blank_where_fewer(table, {"_n": ["share"]})
    assert pd.isna(out["share"].iloc[0]) and pd.isna(out["share"].iloc[1]) and out["share"].iloc[2] == 0.5


def test_a_quantile_needs_eleven_requests_on_each_side():
    assert not common.quantile_is_safe(595, 0.99)          # six requests above it
    assert common.quantile_is_safe(5338, 0.99)
    assert not common.quantile_is_safe(21, 0.5) and common.quantile_is_safe(22, 0.5)
    assert not common.quantile_is_safe(109, 0.1) and common.quantile_is_safe(110, 0.1)
    assert not common.quantile_is_safe(109, 0.9) and common.quantile_is_safe(110, 0.9)
    table = pd.DataFrame({"channel": ["app", "phone"], "n": [5338, 595], "0.01": [32.6, 160.2], "0.5": [53.1, 27393.6], "0.99": [49124.2, 5968016.5]})
    out = common.blank_unsafe_quantiles(table, "n", {"0.01": 0.01, "0.5": 0.5, "0.99": 0.99})
    assert out.loc[0, ["0.01", "0.5", "0.99"]].notna().all()
    assert pd.isna(out.loc[1, "0.01"]) and pd.isna(out.loc[1, "0.99"]) and out.loc[1, "0.5"] == 27393.6


def channel_table():
    detail = pd.DataFrame({"service": ["one masked", "one masked", "two masked", "two masked", "no total", "no total", "all shown", "all shown"],
                           "channel": ["app", "phone"] * 4, "cases": [40, 5, 3, 4, 40, 5, 40, 30], "share": [0.9, 0.2, 0.5, 0.5, 0.9, 0.2, 0.9, 0.1]})
    return common.suppress_small(detail, "cases", ["share"])


def test_one_masked_part_beside_a_published_total_takes_the_other_part_with_it():
    detail = channel_table()
    assert detail["cases"].tolist() == [40, "under 11", "under 11", "under 11", 40, "under 11", 40, 30]
    out = common.suppress_complement(detail, "service", "cases", ["share"], totals_published=["one masked", "two masked", "all shown"])
    by = out.set_index(["service", "channel"])
    # 45 in total and 40 in the app would give the 5 phone requests and their share back
    assert by.loc[("one masked", "app"), "cases"] == common.WITHHELD and pd.isna(by.loc[("one masked", "app"), "share"])
    assert by.loc[("one masked", "phone"), "cases"] == "under 11"
    # two masked parts: only their sum follows from the total
    assert by.loc[("two masked", "app"), "cases"] == "under 11" and by.loc[("two masked", "phone"), "cases"] == "under 11"
    # the total of this service is itself masked elsewhere, so nothing can be subtracted
    assert by.loc[("no total", "app"), "cases"] == 40 and by.loc[("no total", "app"), "share"] == 0.9
    assert by.loc[("all shown", "app"), "cases"] == 40 and by.loc[("all shown", "phone"), "cases"] == 30


def test_a_single_masked_part_of_a_known_total_takes_the_smallest_shown_part_with_it():
    table = common.suppress_small(pd.DataFrame({"language": ["en", "too short", "other"], "descriptions": [4821, 917, 5], "share": [0.84, 0.16, 0.001]}), "descriptions", ["share"])
    out = common.suppress_partition(table, "descriptions", ["share"])
    assert out["descriptions"].tolist() == [4821, common.WITHHELD, "under 11"]
    assert out["share"].iloc[0] == 0.84 and pd.isna(out["share"].iloc[1])
    two = common.suppress_small(pd.DataFrame({"language": ["en", "es", "pt"], "descriptions": [4821, 5, 6], "share": [0.99, 0.001, 0.001]}), "descriptions", ["share"])
    assert common.suppress_partition(two, "descriptions", ["share"])["descriptions"].tolist() == [4821, "under 11", "under 11"]
    by_channel = common.suppress_small(pd.DataFrame({"channel": ["app", "app", "app", "phone", "phone"], "bucket": ["a", "b", "c", "a", "b"],
                                                    "photos": [100, 50, 4, 7, 8], "share": [0.6, 0.3, 0.1, 0.5, 0.5]}), "photos", ["share"])
    out = common.suppress_partition(by_channel, "photos", ["share"], within=["channel"])
    assert out["photos"].tolist() == [100, common.WITHHELD, "under 11", "under 11", "under 11"]


# ---------------------------------------------------------------------------
# The only two ways out of a script refuse a small count
# ---------------------------------------------------------------------------

INVENTED = report_fields.Table({"service": report_fields.KEY, "requests": report_fields.COUNT, "share": report_fields.share("requests")})


def test_a_table_without_a_classification_cannot_be_written(tmp_path):
    table = pd.DataFrame({"service": ["a", "b"], "requests": [40, 400], "share": [0.5, 0.5]})
    with pytest.raises(common.Unclassified):
        common.write(table, tmp_path, "nobody_said_what_this_is")
    assert list(tmp_path.iterdir()) == []


def test_a_new_column_cannot_be_written_until_it_is_classified(tmp_path):
    table = pd.DataFrame({"service": ["a", "b"], "requests": [40, 400], "share": [0.5, 0.5], "some_new_count": [3, 30]})
    with pytest.raises(common.Unclassified, match="some_new_count"):
        common.write(table, tmp_path, "table", spec=INVENTED)
    assert list(tmp_path.iterdir()) == []


def test_the_writer_applies_the_rule_itself_and_returns_what_it_wrote(tmp_path):
    table = pd.DataFrame({"service": ["a", "b", "c", "d"], "requests": [4, 400, 66, 66], "share": [0.5, 0.5, 1 / 66, 65 / 66]})
    back = common.write(table, tmp_path, "safe", spec=INVENTED)                       # nothing was masked by the caller
    written = pd.read_csv(tmp_path / "safe.csv")
    assert written["requests"].tolist() == ["under 11", "400", "66", "66"]
    assert written["share"].isna().tolist() == [True, False, True, True]              # the group of 4, then 1 of 66 and 65 of 66
    assert back["share"].isna().tolist() == [True, False, True, True] and back["requests"].tolist()[0] == "under 11"


def test_a_helper_column_lets_a_weighted_share_be_checked_and_is_not_written(tmp_path):
    spec = report_fields.Table({"service": report_fields.KEY, "requests": report_fields.COUNT, "closed": report_fields.share("requests", k="_closed"),
                                "_closed": report_fields.count(part_of="requests")})
    table = pd.DataFrame({"service": ["a", "b"], "requests": [300, 300], "closed": [0.031, 0.5], "_closed": [7, 150]})
    back = common.write(table, tmp_path, "weighted", spec=spec)
    written = pd.read_csv(tmp_path / "weighted.csv")
    assert list(written.columns) == ["service", "requests", "closed"] and list(back.columns) == ["service", "requests", "closed"]
    assert written["closed"].isna().tolist() == [True, False]
    assert report_fields.check("x", written.astype("object"), {"x": spec}) == []       # the published file passes without its helper


def test_printing_needs_to_know_what_the_table_is_and_prints_nothing_when_it_refuses():
    lines = []
    table = pd.DataFrame({"service": ["a", "b"], "requests": [7, 70], "share": [0.5, 0.5]})
    with pytest.raises(common.Unclassified):
        common.show(table.rename(columns={"requests": "an_unheard_of_column"}), log=lines.append)
    assert lines == []
    common.show(table, log=lines.append, spec=INVENTED)
    assert len(lines) == 1 and "under 11" in lines[0] and re.search(r"\b7\b", lines[0]) is None


def test_a_view_can_be_printed_only_of_a_table_written_in_this_run(tmp_path):
    lines = []
    table = pd.DataFrame({"service": ["a", "b"], "requests": [40, 400], "share": [0.5, 0.5]})
    pivot = table.pivot_table(index="service", values="share")
    with pytest.raises(common.Unclassified):
        common.show(pivot, log=lines.append, view_of="invented_for_the_test/never_written.csv", index=True)
    folder = tmp_path / "invented_for_the_test"
    written = common.write(table, folder, "written", spec=INVENTED)
    common.show(written.pivot_table(index="service", values="share"), log=lines.append, view_of="invented_for_the_test/written.csv", index=True)
    common.show(written[["service", "requests"]], log=lines.append)                   # its columns are all classified by the table just written
    assert len(lines) == 2
    with pytest.raises(common.SmallGroupFound):
        common.show(pd.DataFrame({"requests": [3]}), log=lines.append, view_of="invented_for_the_test/written.csv")


def test_zero_and_marked_cells_pass_and_a_series_can_be_shown():
    lines = []
    common.show(pd.DataFrame({"requests": [0, "under 11", common.WITHHELD, 12]}), log=lines.append, spec=report_fields.Table({"requests": report_fields.COUNT}))
    common.show(pd.Series({"a": 3, "b": 4}, name="studies"), log=lines.append, index=True, spec=report_fields.Table({"studies": report_fields.OTHER}))
    assert len(lines) == 2


def test_a_json_summary_is_written_under_the_same_rule(tmp_path):
    spec = report_fields.Table({"found": report_fields.COUNT, "agreement": report_fields.share("found"), "sampled_days": report_fields.OTHER})
    out = common.write_json({"found": 7734, "agreement": 7726 / 7734, "sampled_days": 14}, tmp_path, "summary", spec=spec)
    assert out["agreement"] is None and out["found"] == 7734
    import json
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == out
    with pytest.raises(common.Unclassified):
        common.write_json({"found": 7734, "something_new": 3}, tmp_path, "summary", spec=spec)
    with pytest.raises(common.Unclassified):
        common.write_json({"found": 7734}, tmp_path, "nobody_said_what_this_is")


def test_counts_and_shares_in_a_log_line_follow_the_rule():
    assert common.count_text(0) == "0" and common.count_text(7) == "under 11" and common.count_text(12345) == "12,345"
    assert common.share_text(33, 66) == "50.0%" and common.share_text(1, 66) == "held back" and common.share_text(65, 66) == "held back"
    assert common.share_text(0, 66) == "0.0%" and common.share_text(66, 66) == "100.0%" and common.share_text(3, 6) == "held back"


def test_naming_a_count_column_that_is_not_there_is_an_error():
    with pytest.raises(KeyError):
        common.small_count_cells(pd.DataFrame({"a": [1]}), ["requests"])


def test_tables_leave_the_scripts_only_through_the_two_guarded_functions():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "common.py":
            continue
        source = path.read_text(encoding="utf-8")
        for pattern in (r"\.to_string\(", r"\.to_csv\(", r"\.to_markdown\(", r"\.to_html\("):
            if re.search(pattern, source):
                offenders.append((path.name, pattern))
    assert offenders == []


# ---------------------------------------------------------------------------
# The pilot's tables: the defect that was found, on invented numbers
# ---------------------------------------------------------------------------

def invented_gains():
    rows = []
    for group, n in (("Service A", 184), ("Service A, app requests only", 147),          # 37 are not app requests: fine
                     ("Service B", 26), ("Service B, app requests only", 18),             # 8 are not app requests: they could be recovered
                     ("Service C", 96), ("Service C, app requests only", 3),              # the review's case: a group of 3
                     ("Service D", 7), ("Service D, app requests only", 0)):
        rows.append({"requests_group": group, "horizon": "8 hours", "split": "leave a day out", "content": "as written", "requests": n,
                     "test_days": 13 if n else 0, "share_closed": 0.4 if n else np.nan, "raw_forecast": 0.2 if n else np.nan, "forecast": 0.19 if n else np.nan,
                     "words": 0.18 if n else np.nan, "words_pct": -5.0 if n else np.nan, "words_low_pct": -8.0 if n else np.nan, "words_high_pct": -1.0 if n else np.nan})
    return pd.DataFrame(rows)


def test_a_gains_row_from_fewer_than_eleven_requests_keeps_its_labels_and_loses_every_number():
    out = text_pilot.publishable_gains(invented_gains()).set_index("requests_group")
    numbers = ["share_closed", "raw_forecast", "forecast", "words", "words_pct", "words_low_pct", "words_high_pct"]
    for group in ("Service C, app requests only", "Service D"):
        assert out.loc[group, "requests"] == "under 11"
        assert out.loc[group, numbers].isna().all() and pd.isna(out.loc[group, "test_days"])
    assert out.loc["Service D, app requests only", "requests"] == 0 and out.loc["Service D, app requests only", numbers].isna().all()
    assert out.loc["Service A", "requests"] == 184 and out.loc["Service A", "words_pct"] == -5.0
    assert out.loc["Service C", "requests"] == 96 and out.loc["Service C", "share_closed"] == 0.4


def test_a_pair_of_gains_rows_that_would_give_back_a_small_group_loses_the_narrower_row():
    out = text_pilot.publishable_gains(invented_gains()).set_index("requests_group")
    # 26 requests of the service and 18 app requests, both with a closing share, give the share of the other 8
    assert out.loc["Service B", "requests"] == 26 and out.loc["Service B", "share_closed"] == 0.4
    assert out.loc["Service B, app requests only", "requests"] == common.WITHHELD
    assert pd.isna(out.loc["Service B, app requests only", "share_closed"]) and pd.isna(out.loc["Service B, app requests only", "words_pct"])
    assert out.loc["Service A, app requests only", "requests"] == 147           # 37 others: nothing small can be recovered


GAINS = report_fields.Table({"requests_group": report_fields.KEY, "horizon": report_fields.KEY, "split": report_fields.KEY, "content": report_fields.KEY,
                             "requests": report_fields.COUNT, "test_days": report_fields.OTHER, "share_closed": report_fields.share("requests"),
                             "*": report_fields.stat("requests")})


def test_the_pilot_s_tables_have_no_classification_so_they_cannot_be_written_as_they_are(tmp_path):
    """The pilot is withdrawn. Its tables are in no classification, so a rerun could not publish them without a decision to classify them."""
    for name in ("gains", "keywords", "templates", "description_against_team"):
        assert f"text_pilot/{name}.csv" not in report_fields.REGISTRY
    with pytest.raises(common.Unclassified):
        common.write(invented_gains(), tmp_path, "gains")


def test_the_writer_holds_back_the_small_groups_of_a_gains_table_and_the_script_the_pairs(tmp_path):
    raw = common.write(invented_gains(), tmp_path, "raw", spec=GAINS)
    assert common.small_count_cells(raw, ["requests"]) == 0                               # the groups of 3 and 7 are gone whoever forgot to mask them
    written = common.write(text_pilot.publishable_gains(invented_gains()), tmp_path, "gains", spec=GAINS)
    assert common.small_count_cells(written, ["requests"]) == 0
    # the pair that would give back the 8 requests of Service B that are not app requests is a matter for the script, which knows the rows are nested
    assert written.set_index("requests_group").loc["Service B, app requests only", "requests"] in ("under 11", common.WITHHELD, "") or \
        pd.isna(written.set_index("requests_group").loc["Service B, app requests only", "share_closed"])


def test_keyword_and_team_tables_mask_rules_that_fire_on_a_handful():
    keywords = pd.DataFrame({"service": ["S", "S"], "rule": ["common", "rare"], "descriptions": [1000, 1000], "fires": [300, 6], "share": [0.3, 0.006],
                             "closed 8 hours, rule fires": [0.9, np.nan], "closed 8 hours, rule silent": [0.7, 0.76], "beyond the forecast 8 hours": [0.1, np.nan]})
    out = text_pilot.publishable_keywords(keywords).set_index("rule")
    assert out.loc["rare", "fires"] == "under 11"
    # the share that would give the count back, and the "rule silent" share that together with the overall share would give the rest back
    assert out.loc["rare", "share"] == "" and out.loc["rare", "closed 8 hours, rule silent"] == ""
    assert out.loc["common", "fires"] == 300 and out.loc["common", "closed 8 hours, rule fires"] == 0.9
    routed = pd.DataFrame({"service": ["S", "S"], "description_mentions": ["wall", "bridge"], "requests": [25, 4], "assigned to a team": [0.88, 0.5],
                           "closed within 7 days": [0.75, np.nan]})
    out = text_pilot.publishable_routed(routed).set_index("description_mentions")
    assert out.loc["bridge", "requests"] == "under 11" and out.loc["bridge", "assigned to a team"] == ""
    assert out.loc["wall", "assigned to a team"] == 0.88


# ---------------------------------------------------------------------------
# The repair of tables that cannot be computed again
# ---------------------------------------------------------------------------

def test_the_smallest_plain_share_behind_a_weighted_share():
    # Half by weight. If the rows that count all carry twice the weight of the others, they are one row in three.
    assert suppression_audit.smallest_unweighted_share(np.array([0.5]), ratio=2.0)[0] == pytest.approx(1 / 3)
    assert suppression_audit.smallest_unweighted_share(np.array([0.0, 1.0]), ratio=2.86).tolist() == [0.0, 1.0]
    assert np.isnan(suppression_audit.smallest_unweighted_share(np.array([np.nan]))[0])
    assert suppression_audit.WEIGHT_RATIO == pytest.approx(16.0 / 5.6)


def invented_group_table():
    return pd.DataFrame({
        "service_raw": ["all found, few described", "large", "few found"],
        "city_file_cases": [12, 400, 15],
        "found_in_open311": [1.0, 0.95, 0.5],
        "with_description": [0.2, 0.9, 0.9],
        "median_words": [4.0, 9.0, 7.0],
        "with_photo_at_filing": [0.2, 0.9, 0.8],
        "with_description_or_photo": [0.3, 0.95, 0.9],
        "with_any_photo_now": [0.4, 0.9, 0.8],
        "likely_english_of_described": [1.0, 0.85, 0.8],
    })


def test_the_repair_keeps_a_value_only_if_it_rests_on_eleven_requests_whatever_the_weights_were():
    out = suppression_audit.repair_group_table(invented_group_table()).set_index("service_raw")
    row = out.loc["all found, few described"]            # 12 found for certain, but as few as 0 of them described
    assert row["with_description"] == 0.2 and row["with_photo_at_filing"] == 0.2
    assert pd.isna(row["likely_english_of_described"]) and pd.isna(row["median_words"])
    row = out.loc["large"]
    assert row["with_description"] == 0.9 and row["likely_english_of_described"] == 0.85 and row["median_words"] == 9.0
    row = out.loc["few found"]                           # 15 cases and half found by weight: as few as 3 found
    assert pd.isna(row["with_description"]) and pd.isna(row["with_photo_at_filing"]) and pd.isna(row["median_words"]) and pd.isna(row["likely_english_of_described"])
    assert row["found_in_open311"] == 0.5                # that share rests on all 15 cases


def plant(root: Path):
    """A folder of invented published tables with one breach of each kind."""
    audit = root / "field_audit"; audit.mkdir(parents=True)
    other = root / "horizons"; other.mkdir()
    missing = root / "missing_requests"; missing.mkdir()
    pd.DataFrame({"forecast": ["a", "b"], "requests": [8851, 8851], "fell_back_for_a_tiny_denominator": [7, 12]}).to_csv(other / "still_open.csv", index=False)
    by_service = invented_group_table()
    by_service.loc[len(by_service)] = ["split service", 45, 1.0, 0.9, 6.0, 0.9, 0.95, 0.9, 0.9]
    by_service.to_csv(audit / "by_service.csv", index=False)
    by_channel = pd.DataFrame({"service_raw": ["split service", "split service"], "channel_raw": ["BOS311", "Call"], "city_file_cases": [40, "under 11"],
                               "found_in_open311": [1.0, np.nan], "with_description": [0.99, np.nan], "median_words": [6.0, np.nan], "with_photo_at_filing": [0.9, np.nan],
                               "with_description_or_photo": [0.99, np.nan], "with_any_photo_now": [0.9, np.nan], "likely_english_of_described": [0.9, np.nan]})
    by_channel.to_csv(audit / "by_service_and_channel.csv", index=False)
    pd.DataFrame({"channel": ["BOS311", "Call"], "requests_with_a_photo": [5338, 595], "0.01": [32.6, 160.2], "0.05": [33.3, 1455.4], "0.25": [42.4, 6120.6],
                  "0.5": [53.1, 27393.6], "0.75": [63.0, 66504.1], "0.95": [77.5, 2643135.1], "0.99": [49124.2, 5968016.5]}).to_csv(audit / "first_photo_seconds_after_request.csv", index=False)
    pd.DataFrame({"service_raw": ["big", "middling", "small"], "descriptions": [1126, 60, 15], "10%": [3.0, 2.0, 1.0], "50%": [16.0, 8.0, 5.0],
                  "90%": [40.0, 30.0, 20.0]}).to_csv(audit / "description_words_by_service.csv", index=False)
    pd.DataFrame({"reading": ["a", "b"], "requests": [7734, 7734], "within_1_second": [1.0, 0.0], "median_gap_seconds": [0.5, 14400.0],
                  "largest_gap_seconds": [0.999, 18000.0]}).to_csv(audit / "clock_check.csv", index=False)
    pd.DataFrame({"day": ["2026-11-14"], "numbers_spanned": [780], "in_file": [561], "in_open311_only": ["under 11"], "in_neither": [209],
                  "share_in_neither": [0.268]}).to_csv(missing / "case_numbers.csv", index=False)
    return root


def test_the_scan_finds_each_kind_of_breach_and_names_no_value(tmp_path):
    findings = suppression_audit.scan_first_rule(plant(tmp_path))
    kinds = set(findings["check"])
    assert "a count of requests from 1 to 10" in kinds
    assert "a quantile with fewer than 11 requests on one side" in kinds
    assert "a maximum, which is one request's own number" in kinds
    assert "a value that may rest on fewer than 11 requests inside a larger row" in kinds
    assert "a masked channel that the service's total and its other channel give back" in kinds
    assert "a masked count that the other columns of its row give back" in kinds
    assert list(findings.columns) == ["table", "check", "cells"]            # names and numbers of cells, never a value
    quantiles = findings[findings["check"] == "a quantile with fewer than 11 requests on one side"].set_index("table")["cells"]
    assert quantiles["field_audit/first_photo_seconds_after_request.csv"] == 2          # the phone channel's 1st and 99th percentile
    assert quantiles["field_audit/description_words_by_service.csv"] == 5               # 60: both tails. 15: both tails and the median


def test_after_the_repair_the_scan_of_the_field_audit_tables_is_clean(tmp_path):
    root = plant(tmp_path)
    suppression_audit.repair_field_audit(root / "field_audit", log=lambda text: None)
    findings = suppression_audit.scan_first_rule(root)
    assert findings[findings["table"].str.startswith("field_audit/")].empty
    photos = pd.read_csv(root / "field_audit" / "first_photo_seconds_after_request.csv").set_index("channel")
    assert pd.isna(photos.loc["Call", "0.01"]) and pd.isna(photos.loc["Call", "0.99"])
    assert photos.loc["Call", "0.5"] == 27000.0 and photos.loc["BOS311", "0.5"] == 53.0          # rounded: about seven and a half hours, about a minute
    assert "largest_gap_seconds" not in pd.read_csv(root / "field_audit" / "clock_check.csv").columns
    channels = pd.read_csv(root / "field_audit" / "by_service_and_channel.csv").set_index("channel_raw")
    assert channels.loc["BOS311", "city_file_cases"] == common.WITHHELD and pd.isna(channels.loc["BOS311", "with_description"])


def test_running_the_repair_twice_changes_nothing_the_second_time(tmp_path):
    root = plant(tmp_path)
    suppression_audit.repair_field_audit(root / "field_audit", log=lambda text: None)
    first = {p.name: p.read_text(encoding="utf-8") for p in (root / "field_audit").glob("*.csv")}
    report = suppression_audit.repair_field_audit(root / "field_audit", log=lambda text: None)
    assert {p.name: p.read_text(encoding="utf-8") for p in (root / "field_audit").glob("*.csv")} == first
    assert int(report["cells_changed"].sum()) == 0


def test_seconds_are_rounded_so_that_a_percentile_is_not_a_timestamp():
    out = common.round_seconds([32.6, 53.1, 119.4, 1455.4, 27393.6, 2643135.1, np.nan])
    assert out[:6].tolist() == [33.0, 53.0, 119.0, 1500.0, 27000.0, 2600000.0] and np.isnan(out[6])


def test_the_watch_s_summary_reports_no_share_of_a_handful_no_maximum_and_no_edge_percentile():
    from benchmarks.request_signals import intake_watch

    raw = {"polls": 15, "calls": 15, "requests_seen": 97, "requests_opened_during_the_watch": 67, "unexpected_id_format": 0,
           "first_sight_seconds_after_request": {"p10": 90.4, "p50": 241.3, "p90": 393.2, "max": 602.2},
           "at_first_sight": {"status_open": 1.0, "has_description": 0.731, "has_a_photo": 0.716, "has_status_note": 0.0},
           "changes_after_first_sight": {"requests": 67, "median_hours_followed": 0.09, "issue_type_changed": 2 / 67, "description_edited": 0.0, "closed_by_last_sight": 20 / 67}}
    out = intake_watch.publishable_summary(raw)
    assert out["changes_after_first_sight"]["issue_type_changed"] == "under 11 requests"          # two requests
    assert out["changes_after_first_sight"]["description_edited"] == 0.0                          # none: zero describes nobody
    assert out["changes_after_first_sight"]["closed_by_last_sight"] == pytest.approx(0.2985)
    assert out["at_first_sight"]["has_description"] == 0.731 and out["at_first_sight"]["has_status_note"] == 0.0
    delays = out["first_sight_seconds_after_request"]
    assert "max" not in delays and "p10" not in delays and "p90" not in delays                    # 67 requests: under 11 beyond either edge
    assert delays == {"p50": 240.0}
    few = intake_watch.publishable_summary({**raw, "requests_opened_during_the_watch": 6, "requests_seen": 9})
    assert "at_first_sight" not in few and few["requests_opened_during_the_watch"] == "under 11" and few["requests_seen"] == "under 11"


def test_the_watch_s_summary_holds_back_a_share_that_leaves_out_a_handful():
    """The defect found in review: 65 of 66 was written, though it says the same about the one request as 1 of 66."""
    from benchmarks.request_signals import intake_watch

    raw = {"polls": 15, "calls": 15, "requests_seen": 90, "requests_opened_during_the_watch": 66, "unexpected_id_format": 0,
           "at_first_sight": {"status_open": 65 / 66, "has_description": 1 / 66, "has_a_photo": 56 / 66, "has_status_note": 55 / 66, "all_of_them": 1.0, "none_of_them": 0.0},
           "changes_after_first_sight": {"requests": 66, "median_hours_followed": 0.09, "closed_by_last_sight": 33 / 66}}
    out = intake_watch.publishable_summary(raw)["at_first_sight"]
    assert out["status_open"] == "under 11 requests" and out["has_description"] == "under 11 requests"      # 65 of 66, and 1 of 66
    assert out["has_a_photo"] == "under 11 requests" and out["has_status_note"] == pytest.approx(0.8333)     # 56 leaves 10 out, 55 leaves 11
    assert out["all_of_them"] == 1.0 and out["none_of_them"] == 0.0
