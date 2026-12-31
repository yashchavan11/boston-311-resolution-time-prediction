"""Publication inventory, browser vocabulary and message-minimization checks."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from deploy.resident import app, assemble, package, protocol, worker
from benchmarks.service.invented_guide import fixtures, invented


def test_verified_browser_inventory(tmp_path):
    site = tmp_path.resolve() / "web"
    manifest = assemble.write(site)
    pins = site.parent / "web-pins.json"
    pins.write_bytes(protocol.compact(manifest))
    files, count = app.verified(site.parent)
    assert len(files) == 7 and count == len(worker.WORDS)
    assert set(manifest) == package.ASSETS
    assert all(hashlib.sha256((site/name).read_bytes()).hexdigest() == digest for name, digest in manifest.items())
    assert len(assemble.ARTWORK) == len(set(asset[0] for asset in assemble.ARTWORK.values())) == 23
    assert len({asset[1] for asset in assemble.ARTWORK.values()}) == 23
    assert len(assemble.EXAMPLES) == 10
    assert files["/scenes.js"][1].count(b"iVBORw0KGgo") == 24
    html = files["/"][1].decode()
    assert "boston311waits.web.app" in html and "github.io" not in html and ".run.app" not in html
    assert "Enter details instead" in html and 'href="#planning"' in html
    assert b"/open311/v2/requests/" in app.CSP
    assert b"localhost" not in files["/app.js"][1] and b"syntheticCity" not in files["/app.js"][1]
    for key in ("/lookup.js", "/app.js", "/beta.js"):
        for bad in (b"localStorage",b"sessionStorage",b"sendBeacon",b"document.cookie",b"indexedDB",b"innerHTML"):
            assert bad not in files[key][1]
    (site / "other.json").write_text("{}")
    with pytest.raises(protocol.Invalid):
        app.verified(site.parent)


def test_changed_policy_stops_even_if_files_were_rehashed(tmp_path):
    site = tmp_path.resolve() / "web"
    pins = assemble.write(site)
    catalog = assemble.catalog()
    catalog["vocabulary"] = catalog["vocabulary"][:-1]
    raw = b"const residentConfig=" + protocol.compact(catalog) + b";\n"
    (site / "catalog.js").write_bytes(raw)
    pins["catalog.js"] = hashlib.sha256(raw).hexdigest()
    (tmp_path / "web-pins.json").write_bytes(protocol.compact(pins))
    with pytest.raises(protocol.Invalid):
        app.verified(tmp_path.resolve())


def test_separate_images_and_inputs():
    assert package.READER & package.WORKER == package.COMMON == {"deploy/resident/protocol.py"}
    assert not any(name.startswith("b311/") for name in package.READER)
    assert not any(name.endswith(("sources.py", "service.py", "http_site.py", "installed.py", "filing.py"))
                   for name in package.WORKER)
    assert len(set(assemble.EXAMPLES) & set(assemble.ARTWORK)) == 0


@pytest.mark.skipif(not shutil.which("node"),reason="requires Node.js 22 or later")
def test_unified_guide_consent_and_examples_never_send_real_references():
    offline = fixtures()
    walkthrough = {"html": offline["/"][1].decode(), "app": offline["/app.js"][1].decode()}
    data = {"walkthrough": walkthrough, "config": assemble.catalog(), "upgrade": assemble.catalog(v2=True, areas=True, area_services=tuple(range(len(protocol.SERVICES)))),
            "replies": {key: json.loads(invented(key)) for key in assemble.EXAMPLES}}
    proc = subprocess.run([shutil.which("node"), "tests/js/unified_guide.cjs"],
                          cwd=Path(__file__).resolve().parents[1], input=protocol.compact(data),
                          capture_output=True, timeout=25)
    assert proc.returncode == 0 and proc.stdout == b"pass", proc.stderr.decode()[:900]


@pytest.mark.skipif(not shutil.which("node"),reason="requires Node.js 22 or later")
def test_true_catalog_only_sends_permitted_words():
    program = r"""
const api=require("./deploy/resident/lookup.js");
const fs=require("node:fs"), assert=require("node:assert/strict");
const catalog=JSON.parse(fs.readFileSync(0,"utf8"));
const policy=api(catalog);
const words=s=>policy.filtered(s).map(i=>catalog.vocabulary[i]);
assert.deepEqual(words("Deep hole near crossing"),["deep","hole","near","crossing"]);
assert.deepEqual(words("credit card and deep hole"),[]);
const input="deep hole. My name is Fictional Test. "+["fake","test.invalid"].join("@")+" 123 Imaginary Street. Case closed by team";
assert.ok(!words(input).some(x=>["123","fake","test","name","imaginary","fictional","team","closed"].includes(x)));
assert.deepEqual(words("deep hole. employee note: broken wheel"),["deep","hole"]);
assert.ok(words("lamp ".repeat(1600)).length<=230);
assert.deepEqual(words("Photo attached. Deep hole."),["deep","hole"]);
console.log("pass");
"""
    proc = subprocess.run([shutil.which("node"),"-e",program],cwd=Path(__file__).resolve().parents[1],
                          input=protocol.compact(assemble.catalog()),capture_output=True,timeout=25)
    assert proc.returncode == 0 and proc.stdout.strip()==b"pass", proc.stderr.decode()[:500]


@pytest.mark.parametrize("areas", [False, True])
def test_choice_catalog_requires_exact_labels_and_contract(tmp_path, areas):
    folder = tmp_path.resolve() / "web"
    pins = assemble.write(folder, v2=True, areas=areas, area_services=(0,) if areas else ())
    (tmp_path / "web-pins.json").write_bytes(protocol.compact(pins))
    files, _ = app.verified(tmp_path.resolve())
    assert len(files) == 7
    for alt in ({"version": True, "areas": []},
                {"version": protocol.RESIDENT_VERSION, "areas": ["Other"]},
                {"version": protocol.RESIDENT_VERSION, "areas": [], "location": True}):
        catalog = assemble.catalog()
        catalog["v2"] = alt
        data = b"const residentConfig=" + protocol.compact(catalog) + b";\n"
        (folder / "catalog.js").write_bytes(data)
        pins["catalog.js"] = hashlib.sha256(data).hexdigest()
        (tmp_path / "web-pins.json").write_bytes(protocol.compact(pins))
        with pytest.raises(protocol.Invalid):
            app.verified(tmp_path.resolve())
