"""A local page for the prototype. It listens on this machine only.

    python benchmarks/request_signals/prototype/build.py       # once, to make the artifact
    python benchmarks/request_signals/prototype/app.py         # then open http://127.0.0.1:8311

Three routes: the page, the list of issue types with their optional
question, and one estimate. The estimate takes an issue type and,
optionally, the answer to that issue type's one question. It takes no
free text, no address and no file, and it stores nothing: there is no
log of what was asked.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse

from benchmarks.request_signals.prototype.engine import NOTICE, OFFICIAL, Prototype

HERE = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = ROOT / "outputs" / "request_signals" / "prototype" / "artifact.json"
NO_STORE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}


def create_app(artifact: Optional[Path] = None) -> FastAPI:
    prototype = Prototype.load(artifact or DEFAULT_ARTIFACT)
    app = FastAPI(title="Boston 311 request-signals prototype (local research build)", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(HERE / "static" / "index.html", media_type="text/html; charset=utf-8",
                            headers={**NO_STORE, "Content-Security-Policy": "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'"})

    @app.get("/api/options")
    def options() -> JSONResponse:
        return JSONResponse({"issue_types": prototype.options(), "notice": NOTICE, "official": OFFICIAL, "data_as_of": prototype.artifact["data_as_of"],
                             "label": prototype.artifact["label"]}, headers=NO_STORE)

    @app.get("/api/estimate")
    def estimate(service: str = Query(..., max_length=120), answer: Optional[str] = Query(None, max_length=40)) -> JSONResponse:
        result = prototype.estimate(service, answer=answer)
        code = 200 if result["status"] in ("supported", "limited", "unsupported") else 404 if result["status"] == "unknown" else 422
        return JSONResponse(result, status_code=code, headers=NO_STORE)

    return app


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=8311, log_level="warning", access_log=False)
