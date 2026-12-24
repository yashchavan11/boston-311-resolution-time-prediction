"""An operator may inspect private receipts locally. CI gets a status only."""
from types import SimpleNamespace

from b311.ops import cli


def test_bootstrap_reports_success_without_sending_a_signed_pointer_to_logs(monkeypatch, tmp_path, capsys):
    args = SimpleNamespace(recipe="service_curve_daily", snapshot=None, model_version=None,
                           evaluation=None, publish=tmp_path / "published")
    store = object()
    monkeypatch.setattr(cli, "ops_store", lambda: store)
    monkeypatch.setattr(cli, "snapshot_store", object)
    monkeypatch.setattr(cli, "shown_policy", lambda _: None)
    monkeypatch.setattr(cli, "evaluation_for_the_page", lambda _: None)
    monkeypatch.setattr(cli, "load_snapshot", lambda *_: object())
    monkeypatch.setattr(cli, "salt", lambda _: b"synthetic")
    monkeypatch.setattr(cli.pipeline, "bootstrap", lambda *a, **k: {})
    published = []

    def publish(current, folder):
        published.append((current, folder))
        return {"signature": "signed-pointer-fixture", "monitoring": {"internal": "fixture"}}

    monkeypatch.setattr(cli, "do_publish", publish)
    assert cli.cmd_start(args) == 0
    assert published == [(store, args.publish)]
    captured = capsys.readouterr()
    assert captured.out.splitlines() == ["Initial bundle verified", "Initial bundle published"]
    assert not captured.err
