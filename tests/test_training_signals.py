"""Exercise the complete private simulation suites without changing the host environment."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

LAB = Path(__file__).resolve().parents[1] / "benchmarks" / "training_signals"


class TrainingOnlySignals(unittest.TestCase):
    def run_offline(self, part, name, *args):
        safe = {"PATH", "SYSTEMROOT", "WINDIR", "HOME", "USERPROFILE", "APPDATA", "PROGRAMDATA",
                "LOCALAPPDATA", "TEMP", "TMP", "LANG", "LC_ALL", "LD_LIBRARY_PATH"}
        env = {k: v for k, v in os.environ.items() if k.upper() in safe}
        script = LAB / part / name
        self.assertTrue(script.is_file() and not script.is_symlink())
        with tempfile.TemporaryDirectory(prefix="synthetic-boundary-") as tmp:
            proc = subprocess.run([sys.executable, "-I", "-B", str(script), *args], env=env, cwd=tmp,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
            self.assertEqual(proc.returncode, 0, "Isolated suite failed. Run the corresponding test command.")
            self.assertEqual(list(Path(tmp).iterdir()), [])
            return proc.stdout + proc.stderr

    def test_artificial_multimodal_signals(self):
        result = self.run_offline("ContentResearch", "test_lab.py")
        self.assertIn("Ran 19 tests", result)
        self.assertIn("OK", result)
        self.assertNotIn("skipped", result)

    def test_training_only_signal_transfer(self):
        result = self.run_offline("TransferStudy", "run_transfer.py", "test")
        self.assertIn("Passed 12 checks", result)
        self.assertIn("02b3b656aeabd28c16dfa77700a8e4ba30bdad021997df9a9002d3d45afd3054", result)

    def test_observed_language_and_pixel_pipeline(self):
        result = self.run_offline("ChannelPrototype", "run_channels.py", "test")
        self.assertIn("All 12 checks passed", result)
        self.assertIn("26c3d365fa39d63b357d772055f3e272da1de05256529e2a5b6680889a2704b4", result)

    def test_payload_positions_are_audited_separately(self):
        result = self.run_offline("ChannelPrototype", "audit_links.py", "test")
        self.assertIn("Swapped messages and images rejected.", result)

    def test_equal_input_contract(self):
        for part, expected in (("ContentResearch", "14cc22799c0362d2e38ebcffdc16617735ffcc3b104d88f3eb5ca3e19499c244"),
                               ("TransferStudy", "b4b91c45e4a5c9babb487339fb6fb355c79d3f18058c8b5ae05c1f9611604682"),
                               ("ChannelPrototype", "0ea2d58311471c15392d33228f442023f3acf06e36d36722272f3af951df1dbf")):
            path = LAB / part / "DESIGN.sha256"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
            for line in path.read_text(encoding="ascii").splitlines():
                pinned, local = line.split("  ")
                self.assertIn(local, {"PROTOCOL.md", "settings.py", "settings_followup.py", "settings_channels.py"})
                self.assertEqual(hashlib.sha256((path.parent / local).read_bytes()).hexdigest(), pinned)


if __name__ == "__main__":
    unittest.main()
