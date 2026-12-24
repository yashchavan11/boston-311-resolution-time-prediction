"""Verify the D3 record without accessing any case input or stored forecast."""
import json

from benchmarks.resident_display import refinement as study


def test_d3_stopped_without_a_refit_or_new_group_results():
    assert sorted(x.name for x in study.DEST.iterdir()) == ["resolution.json"]
    handle = study.DEST / "resolution.json"
    record = json.loads(handle.read_text(encoding="utf-8"))
    assert study.metadata(record) == study.normalized(handle)
    assert record["outcome"] == "stop_before_refit" and record["refit"] is False
    assert record["plan"] == study.PLAN
    assert record["implementation"] == "e3100c96cb9668d7b3c9a15a2d6da8c9e0b4a75e"
    assert record["code_sha256"] == study.d1.digest({study.SOURCE_PATH: study.normalized(study.ROOT / study.SOURCE_PATH)})
    assert record["d2_report"] == study.d1.digest({p: study.normalized(study.d2.DEST / p) for p in ("coverage.csv", "duration.csv")})
    assert "ambiguity" not in record and "denominator" in record and record["denominator"] == 45_827
