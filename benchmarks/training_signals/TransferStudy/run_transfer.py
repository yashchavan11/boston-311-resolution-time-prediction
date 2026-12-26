"""Fixed local simulation. No arbitrary source, destination, model, network or seed."""
from __future__ import annotations

from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import unittest

HOME = Path(__file__).resolve().parent
BASE = HOME.parent / "ContentResearch"
DESIGN = "b4b91c45e4a5c9babb487339fb6fb355c79d3f18058c8b5ae05c1f9611604682"
SOURCES = ("transfer.py", "run_transfer.py", "test_transfer.py")
if not sys.flags.isolated or not sys.dont_write_bytecode or not __debug__:
    raise SystemExit("Run with python -I -B and leave optimizations disabled.")
for key in list(os.environ):
    if key.startswith(("GH_", "B311_", "AWS_", "GITHUB_", "OPENAI_", "RENDER_", "GOOGLE_")) or "TOKEN" in key:
        del os.environ[key]
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(HOME), str(BASE)]
import settings_followup as settings
import run_lab as base
import transfer


def hashes():
    allowed = ["PROTOCOL.md", "settings_followup.py"]
    for path in [BASE, HOME] + [HOME / n for n in (*allowed, "DESIGN.sha256", *SOURCES)]:
        if path.is_symlink() or path.resolve(strict=True) != path:
            raise ValueError("Untrusted lab path")
    raw = "".join(sha256((HOME / n).read_bytes()).hexdigest() + "  " + n + "\n" for n in allowed).encode("ascii")
    if raw != (HOME / "DESIGN.sha256").read_bytes() or sha256(raw).hexdigest() != DESIGN:
        raise ValueError("Changed protocol")
    if base.commitment() != settings.PARENT_COMMITMENT or base.source_digest() != settings.PARENT_PROGRAM:
        raise ValueError("Changed first-stage source")
    return sha256(b"".join(n.encode() + b"\0" + sha256((HOME / n).read_bytes()).digest() for n in SOURCES)).hexdigest()


def deny_external(output):
    allowed = {HOME / n for n in (*SOURCES, "pilot.json", "DESIGN.sha256", "PROTOCOL.md", "settings_followup.py")}
    allowed |= {BASE / n for n in (*base.PROGRAM, "DESIGN.sha256", "PROTOCOL.md", "settings.py")}

    def guard(event, args):
        if event.startswith(("socket.", "subprocess.", "os.system", "os.spawn", "os.exec", "os.remove", "os.rename", "os.mkdir")):
            raise PermissionError()
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).absolute()
            if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                if not output or output != path or not (args[2] & os.O_EXCL):
                    raise PermissionError()
            elif path not in allowed and not any(path.is_relative_to(Path(p)) for p in (sys.prefix, sys.base_prefix)):
                raise PermissionError()
    sys.addaudithook(guard)


def main(args):
    if args not in (["test"], ["pilot"], ["confirm"]):
        raise SystemExit("Choose test, pilot or confirm with no other argument.")
    stage = args[0]
    target = None if stage == "test" else HOME / (stage + ".json")
    if target is not None and (target.exists() or target.is_symlink()):
        raise SystemExit("The requested stage is already on file.")
    import test_transfer
    deny_external(target)
    code = hashes()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_transfer)
    report = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
    if not report.wasSuccessful() or report.skipped:
        for case, trace in report.failures + report.errors:
            print(case.id(), trace.splitlines()[-1].split(":")[0])
        raise SystemExit("Tests stopped the experiment.")
    print("Passed", report.testsRun, "checks. Program", code, flush=True)
    if stage == "test":
        return 0
    if stage == "confirm":
        pilot = HOME / "pilot.json"
        if pilot.is_symlink() or not pilot.is_file():
            raise ValueError("Pilot evidence unavailable")
        evidence = json.loads(pilot.read_bytes())
        if evidence["program"] != code or evidence["design"] != DESIGN or evidence["stage"] != "pilot":
            raise ValueError("Changed pilot evidence")
    identity = {world: transfer.oracle_shift(world) for world in settings.WORLDS}
    results = []
    seeds = settings.PILOT if stage == "pilot" else settings.CONFIRM
    for k, seed in enumerate(seeds, 1):
        worlds = {w: transfer.simulate(seed, w) for w in settings.WORLDS}
        results.append({"seed": seed, "worlds": worlds})
        if k % 8 == 0:
            print("Completed", k, "of", len(seeds), flush=True)
    record = {"stage": stage, "scope": "Artificial signals only. No resident data.", "program": code,
              "design": DESIGN, "parent": settings.PARENT_PROGRAM, "identity": identity,
              "versions": {"python": list(sys.version_info[:3]), "numpy": base.np.__version__, "scipy": base.scipy.__version__},
              "replicates": results, "summary": transfer.summary(results, stage)}
    if code != hashes():
        raise ValueError("Changed program")
    with target.open("x", encoding="utf8", newline="\n") as output:
        json.dump(record, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")
    print("Aggregate record preserved.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
