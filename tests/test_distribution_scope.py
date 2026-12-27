"""Only generated filenames, headings and directories. No Git or service calls."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import tempfile
from unittest import TestCase, mock
from urllib.parse import urlsplit

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_project.py"
SPEC = spec_from_file_location("distribution", SCRIPT)
review = module_from_spec(SPEC)
SPEC.loader.exec_module(review)


class DistributionTests(TestCase):
    def test_research_metadata_is_explicit(self):
        base = "benchmarks/training_signals/"
        paths = {p for p in review.PINS if p.startswith(base)}
        self.assertEqual(paths, {
            base + ".gitignore", base + ".gitattributes",
            base + "ContentResearch/DESIGN.sha256",
            base + "TransferStudy/DESIGN.sha256",
            base + "ChannelPrototype/DESIGN.sha256",
        })
        for name in paths:
            review.approve_path(name)

    def test_data_outputs_and_arbitrary_hidden_files_are_excluded(self):
        for path in ("reports/claims.parquet", "data/sample.csv", "b311/mappings/unreviewed.csv",
                     "benchmarks/training_signals/TransferStudy/confirm.json",
                     "benchmarks/training_signals/other/DESIGN.sha256",
                     "benchmarks/training_signals/.env", "benchmarks/.hidden/file.py",
                     "docs/identity.key", "docs/screenshot.jpg", ".github/workflows/other.yml"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                review.approve_path(path)

    def test_noncanonical_paths_fail_before_access(self):
        for path in ("../docs/file.md", "./b311/features.py", "b311//features.py",
                     "b311/../docs/field.md", "/docs/field.md", r"docs\field.md"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                review.approve_path(path)

    def test_relative_links_and_heading_fragments(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "docs").mkdir()
            guide, index = root / "docs/guide.md", root / "README.md"
            guide.write_text("## What is measured?\n", encoding="utf8")
            index.write_text("## Run the demo\n", encoding="utf8")
            paths = {"README.md", "docs/guide.md"}
            with mock.patch.object(review, "ROOT", root):
                review.check_local_link(guide, urlsplit("../README.md#run-the-demo"), paths)
                review.check_local_link(guide, urlsplit("#what-is-measured"), paths)
                review.check_local_link(index, urlsplit("docs/"), paths)
                for bad in ("#missing", "../../outside.md", "missing.md", "../README.md#missing",
                            "../docs/#missing", "//example.invalid/test", "guide.md?unexpected=1"):
                    with self.subTest(link=bad), self.assertRaises(ValueError):
                        review.check_local_link(guide, urlsplit(bad), paths)
