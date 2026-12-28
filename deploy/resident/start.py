"""Restricted entry point for one of two separately assembled production images."""
from pathlib import Path
import os
import sys


def dispatch():
    if not (sys.platform == "linux" and sys.version_info[:2] == (3, 12) and __debug__ and
            sys.flags.isolated and sys.dont_write_bytecode and os.getuid() == 10001):
        raise SystemExit(2)
    os.umask(0o077)
    base = Path("/opt/guide")
    sys.path[:0] = [str(base / "src"), str(base / "python")]
    role = os.environ.get("RESIDENT_IMAGE")
    if role == "worker" and os.environ.get("K_SERVICE") == "b311-guide-trial":
        from deploy.resident.worker import main
    elif role == "reader" and os.environ.get("K_SERVICE") == "b311-demo-web":
        from deploy.resident.app import main
    else:
        raise SystemExit(2)
    main()


if __name__ == "__main__":
    dispatch()
