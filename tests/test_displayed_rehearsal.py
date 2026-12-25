"""No real opportunity, publication or registry is needed for the filing rehearsal."""
import json

from b311.serving import predictor
from benchmarks.service import check_filing_measurement as run


def test_displayed_filing_rehearsal_uses_the_projection_and_signed_fixture(monkeypatch, capsys):
    monkeypatch.setattr(predictor, "FLOOR_FILE", run.ROOT / "b311/release_floor.json")
    result = run.rehearse()
    assert result["mode"] == "invented only" and result["real_measurements"] is False
    assert result["same_release_and_words"] and result["optional_area_rule_checked"]
    assert result["retained_abstentions_and_unknowns"]
    assert result["exercise"]["coverage_initial"] != "withheld"
    assert not any(token in json.dumps(result) for token in ("Pothole", "match_key", "opened_at"))
    assert not any(capsys.readouterr())


def test_no_input_parameters_or_untrusted_details(monkeypatch, capsys):
    def forbidden():
        raise RuntimeError("unverified material")
    monkeypatch.setattr(run, "rehearse", forbidden)
    assert run.main(["--input", "unverified material"]) == 2
    assert run.main([]) == 1
    observed = capsys.readouterr()
    assert not observed.err and "unverified material" not in observed.out
