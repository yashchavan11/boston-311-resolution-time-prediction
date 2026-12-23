"""The local text model: pinned, offline, and run on invented sentences only.

These tests run in the project's own environment, which has no PyTorch. The one test that needs the model runs it
in its separate environment and is skipped where that environment has not been built.
"""
import json
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.request_signals.text_model import encoder, fetch_model, synthetic

HERE = Path(encoder.__file__).resolve().parent
ROOT = HERE.parents[2]
ENV_PYTHON = ROOT / "outputs" / "request_signals" / "envs" / "text" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def test_invented_sentences_are_the_same_for_the_same_seed_and_cover_every_kind():
    first, second = synthetic.sentences(60, "a", seed=5), synthetic.sentences(60, "a", seed=5)
    assert first == second and first != synthetic.sentences(60, "a", seed=6)
    kinds = [kind for _, kind in first]
    assert {kinds.count(k) for k in synthetic.KINDS} == {10}
    assert all("{" not in text and "  " not in text and text == text.strip() for text, _ in first)
    with pytest.raises(ValueError):
        synthetic.sentences(6, "c")


def test_the_two_wordings_use_different_words_for_the_thing_that_is_blocked():
    named_in_a = {"bike lane": ["bike", "lane"], "hydrant": ["hydrant"], "crosswalk": ["crosswalk"], "ramp": ["ramp", "wheelchair"], "travel lane": ["double", "lane", "road"]}
    for kind, words in named_in_a.items():
        a = " ".join(synthetic.PATTERNS[kind]["a"]).lower(); b = " ".join(synthetic.PATTERNS[kind]["b"]).lower()
        for word in words:
            assert re.search(rf"\b{word}\b", a), (kind, word)
            assert not re.search(rf"\b{word}\b", b), (kind, word)


def test_the_requirements_pin_every_package_exactly_and_torch_is_the_cpu_build():
    lines = [l.strip() for l in (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    packages = [l for l in lines if not l.startswith("--")]
    assert packages and all(re.fullmatch(r"[A-Za-z0-9_.\-]+==[A-Za-z0-9_.+!\-]+", l) for l in packages)
    torch = next(l for l in packages if l.lower().startswith("torch=="))
    assert torch.endswith("+cpu")
    assert any(l.startswith("sentence-transformers==") for l in packages)
    assert [l for l in lines if l.startswith("--")] == ["--index-url https://pypi.org/simple", "--extra-index-url https://download.pytorch.org/whl/cpu"]


def test_the_lock_names_only_the_official_sources():
    lock = json.loads((HERE / "lock.json").read_text(encoding="utf-8"))
    assert set(lock["sources"]) <= {"files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org"}
    assert all(p["from"] in lock["sources"] and p["version"] for p in lock["packages"].values())
    with_checksum = [p for p in lock["packages"].values() if re.fullmatch(r"[0-9a-f]{64}", p["sha256"])]
    assert len(with_checksum) >= len(lock["packages"]) - 3            # the README says which three came without one
    assert lock["packages"]["torch"]["version"].endswith("+cpu")


def test_the_model_is_pinned_to_one_revision_and_its_weights_hold_no_code():
    manifest = json.loads((HERE / "model_manifest.json").read_text(encoding="utf-8"))
    assert manifest["repository"] == "sentence-transformers/all-MiniLM-L6-v2" and manifest["licence"] == "apache-2.0"
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["revision"]) and manifest["weights_format"] == "safetensors"
    assert "model.safetensors" in manifest["files"] and sorted(manifest["files"]) == sorted(fetch_model.NEEDED)
    assert not [name for name in manifest["files"] if name.endswith((".bin", ".pt", ".pkl", ".pickle", ".ckpt", ".h5", ".onnx"))]
    assert all(re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and f["bytes"] > 0 for f in manifest["files"].values())


def test_a_file_that_differs_from_its_checksum_is_reported(tmp_path):
    manifest = {"files": {"a.json": {"sha256": fetch_model.sha256(Path(__file__)), "bytes": 1}, "b.json": {"sha256": "0" * 64, "bytes": 1}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "a.json").write_bytes(Path(__file__).read_bytes())
    assert fetch_model.verify(tmp_path, tmp_path / "manifest.json") == ["b.json is missing"]
    (tmp_path / "b.json").write_text("changed", encoding="utf-8")
    assert fetch_model.verify(tmp_path, tmp_path / "manifest.json") == ["b.json does not match its recorded checksum"]


def test_inside_the_offline_block_no_connection_can_be_opened_and_afterwards_the_socket_is_as_it_was():
    before = (socket.socket.connect, socket.create_connection, socket.getaddrinfo)
    with encoder.no_network():
        with pytest.raises(encoder.NetworkUsed):
            socket.create_connection(("127.0.0.1", 9))
        with pytest.raises(encoder.NetworkUsed):
            socket.getaddrinfo("localhost", 80)
        with pytest.raises(encoder.NetworkUsed):
            socket.socket().connect(("127.0.0.1", 9))
    assert (socket.socket.connect, socket.create_connection, socket.getaddrinfo) == before
    assert encoder.OFFLINE["HF_HUB_OFFLINE"] == "1" and encoder.OFFLINE["TRANSFORMERS_OFFLINE"] == "1"


def test_nothing_in_the_text_model_folder_can_load_what_a_resident_wrote():
    for path in sorted(HERE.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        for forbidden in ("load_sample", "description_redacted", "Open311Client", "field_audit", "text_pilot", "intake_watch"):
            if path.name == "encoder.py" and forbidden in ("load_sample", "field_audit"):
                assert f"import {forbidden}" not in source and f"{forbidden}(" not in source.replace("field_audit.load_sample``", "")
                continue
            assert forbidden not in source, (path.name, forbidden)


def test_the_measurements_say_that_everything_encoded_was_invented():
    path = ROOT / "reports" / "request_signals" / "text_model" / "measurements.json"
    if not path.exists():
        pytest.skip("the check has not been run on this machine")
    m = json.loads(path.read_text(encoding="utf-8"))
    assert m["everything_encoded_was_invented"] is True and m["offline"] is True and m["dimensions"] == 384
    assert m["redaction_first"]["identifiers_that_survived"] == []


@pytest.mark.skipif(not ENV_PYTHON.exists() or not (encoder.MODEL_DIR / "model.safetensors").exists(), reason="the separate text environment or the model is not on this machine")
def test_the_model_runs_offline_on_invented_sentences_in_its_own_environment():
    done = subprocess.run([str(ENV_PYTHON), str(HERE / "check.py"), "--quick", "--no-write"], capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout[done.stdout.index("{"):])
    assert out["offline"] is True and out["dimensions"] == 384 and out["same_twice_largest_difference"] < 1e-5
    assert out["other_wording"]["accuracy_encoder"] > out["other_wording"]["accuracy_word_counts"]
    assert out["redaction_first"]["identifiers_that_survived"] == []
