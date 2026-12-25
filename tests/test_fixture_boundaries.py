"""Rehearsals generate CSV in memory, without a snapshot location or a data reader CLI."""
from pathlib import Path

import pandas as pd
import pytest

from b311.adapters import adapt_legacy, adapt_new_system
from b311.adapters.common import load_mapping
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from b311.serving.fetch import UntrustedBundle, load_signed
from tests.resident_world import resident_cases
from tests.synthetic import history_rows, write_csv
from tests.worlds import two_system_world


@pytest.mark.parametrize("unopened", ["unused.csv", Path("unused.csv")])
def test_no_adapter_follows_a_path(unopened):
    with pytest.raises(TypeError, match="in-memory"):
        adapt_legacy(unopened, "invented")
    with pytest.raises(TypeError, match="in-memory"):
        adapt_new_system(unopened)


def test_unrecognized_mapping_cannot_reach_a_file():
    with pytest.raises(ValueError, match="local mapping"):
        load_mapping("../other")


def test_invented_rows_and_source_helpers_do_not_write_or_modify_the_directory(tmp_path):
    existing = tmp_path / "label.csv"
    existing.write_bytes(b"keep this unrelated file")
    frozen = pd.Timestamp("2026-12-24 17:00:00")
    material = write_csv(existing, NEW_SYSTEM_COLUMNS, history_rows(days=120))
    assert isinstance(material, bytes)
    first = two_system_world(tmp_path)
    second = two_system_world(tmp_path)
    pd.testing.assert_frame_equal(first, second)
    assert set(first["source_system"]) == {"legacy", "new_system"}
    demo = resident_cases(tmp_path, frozen, demo_catalog=True)
    assert demo.attrs.get("invented_resident_preview") is True
    assert demo["source_file"].eq("invented_resident_preview").all()
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"keep this unrelated file"


def test_startup_refusal_discloses_neither_a_path_nor_a_verifier(tmp_path):
    from secrets import token_bytes

    folder = tmp_path / "unavailable-directory"
    with pytest.raises(UntrustedBundle) as caught:
        load_signed(folder, token_bytes(32))
    assert str(caught.value) == "The local release directory is unavailable"
    with pytest.raises(UntrustedBundle):
        load_signed(tmp_path, b"")
