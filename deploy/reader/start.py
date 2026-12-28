"""Entrypoint of the isolated illustrated example reader."""
import json
import os
from pathlib import Path
import sys


def main():
    if not (sys.version_info[:2] == (3, 12) and sys.flags.isolated and sys.dont_write_bytecode
            and __debug__ and sys.platform == "linux" and os.getuid() == 10001):
        raise SystemExit(2)
    os.umask(0o077)
    base = Path("/opt/guide")
    sys.path[:0] = [str(base), str(base / "python")]
    from gateway import cloud_reader
    import uvicorn

    if os.environ.get("PORT") != "8080":
        raise SystemExit(2)
    pins = json.loads((base / "web-pins.json").read_bytes())
    app = cloud_reader(base, pins)
    uvicorn.run(app, host="0.0.0.0", port=8080, workers=1, lifespan="on", http="h11", ws="none",
                access_log=False, proxy_headers=False, server_header=False, log_level="critical",
                timeout_keep_alive=3, timeout_graceful_shutdown=8, h11_max_incomplete_event_size=8192)


if __name__ == "__main__":
    main()
