"""Build two ephemeral, signed example releases in a private local container."""
from pathlib import Path
import sys
import tempfile

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.service.invented_release import build_example


def main():
    if len(sys.argv) != 1 or not Path("/.dockerenv").exists():
        raise SystemExit("Use the local Docker example or run benchmarks/service/invented_release.py directly.")
    with tempfile.TemporaryDirectory(prefix="filing-example-") as scratch:
        app = build_example(Path(scratch))
        # The Docker host publishes this port on 127.0.0.1 only.
        uvicorn.run(app, host="0.0.0.0", port=7860, access_log=False, proxy_headers=False, log_level="warning")


if __name__ == "__main__":
    main()
