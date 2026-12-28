"""Linux-only entry point for the independently assembled private trial image."""
import os
from pathlib import Path
import sys

if sys.version_info[:2] != (3, 12) or not (sys.flags.isolated and sys.dont_write_bytecode and __debug__):
    raise SystemExit(2)
if not (os.getuid() != 0 and sys.platform == "linux"):
    raise SystemExit(2)
os.umask(0o077)

# Only the pinned CPU wheels and explicitly reviewed modules are installed.
BASE = Path("/opt/guide")
sys.path[:0] = [str(BASE / "src"), str(BASE / "python")]
sys.dont_write_bytecode = True

from b311.resident_lab.trial import main

if __name__ == "__main__":
    main()
