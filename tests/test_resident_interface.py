"""Static checks complement the optional real-browser resident scenarios."""

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "b311" / "serving" / "static"


class Page(HTMLParser):
    def __init__(self, name):
        super().__init__()
        self.nodes = []
        self.feed((STATIC / name).read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        self.nodes.append((tag, dict(attrs)))


@pytest.mark.parametrize("name", ["index.html", "methodology.html"])
def test_unique_controls_and_explicit_names(name):
    page = Page(name)
    ids = [attrs["id"] for _, attrs in page.nodes if "id" in attrs]
    assert len(ids) == len(set(ids))
    labels = {attrs["for"] for tag, attrs in page.nodes if tag == "label"}
    for tag, attrs in page.nodes:
        for key in ("for", "aria-labelledby", "aria-describedby", "aria-controls"):
            assert set(attrs.get(key, "").split()) <= set(ids)
        if tag in {"input", "select"}:
            assert attrs["id"] in labels
            assert "name" not in attrs and attrs.get("type") in ("text", "date", "time")
        if tag == "input" and attrs["type"] == "text":
            assert attrs.get("role") == "combobox" and attrs.get("autocomplete") == "off"
        if tag == "svg":
            assert attrs.get("aria-hidden") == "true" and attrs.get("focusable") != "true"
        if tag == "a" and attrs["href"].startswith("https:"):
            assert set(attrs["rel"].split()) >= {"noopener", "noreferrer"}
            assert attrs["href"] in ("https://311.boston.gov/", "https://www.boston.gov/departments/boston-311")
        if tag in {"script", "img"}:
            assert attrs["src"].startswith("/static/")
    assert len([tag for tag, _ in page.nodes if tag == "h1"]) == 1


def _light(hex_code):
    values = [int(hex_code[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in values]
    return sum(w * v for w, v in zip((0.2126, 0.7152, 0.0722), linear))


def _contrast(first, second):
    dark, light = sorted((_light(first), _light(second)))
    return (light + 0.05) / (dark + 0.05)


@pytest.mark.parametrize("scheme", ("light", "dark"))
def test_resident_text_and_focus_contrast(scheme):
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    blocks = re.findall(r"\.resident\s*\{([^}]+)\}", css)
    colors = {key: code for block in blocks[:1 if scheme == "light" else 2]
              for key, code in re.findall(r"--([a-z-]+):\s*#([a-f0-9]{6})\b", block)}
    assert (colors["page"] == "112c29") == (scheme == "dark")
    pairs = [("ink", tone + "-bg") for tone in ("usual", "longer", "much-longer", "closed")]
    pairs += [(text, bg) for bg in ("paper", "page", "wash") for text in ("ink", "muted", "accent")]
    pairs += [("accent-ink", "accent"), ("error", "error-bg"), ("accent", "subtle")]
    for text, background in pairs:
        assert _contrast(colors[text], colors[background]) >= 4.5, (scheme, text, background)
    for background in ("paper", "page", "wash"):
        assert _contrast(colors["focus"], colors[background]) >= 3
