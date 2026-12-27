"""Offline, fixed-stage runner for the synthetic channel study."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "ContentResearch"
DESIGN = "0ea2d58311471c15392d33228f442023f3acf06e36d36722272f3af951df1dbf"
PROGRAM = ("invented.py","encoding.py","channel_study.py","test_channels.py","run_channels.py")
if not sys.flags.isolated or not sys.dont_write_bytecode or not __debug__:
    raise SystemExit("Run python -I -B run_channels.py test in a separate interpreter.")
for name in list(os.environ):
    if name.startswith(("GH_", "B311_", "GITHUB_", "OPENAI_", "AWS_", "RENDER_")) or "TOKEN" in name:
        del os.environ[name]
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.path[:0] = [str(HERE), str(BASE)]
import run_lab as parent
import lightgbm
import sklearn
import settings_channels as spec
import channel_study as experiment


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def source():
    for path in (HERE,BASE,*(HERE/n for n in (*PROGRAM,"settings_channels.py","PROTOCOL.md","DESIGN.sha256"))):
        if path.resolve(strict=True) != path or path.is_symlink():
            raise ValueError("Invalid program layout")
    if parent.source_digest()!=spec.BASE_PROGRAM or parent.commitment()!=spec.BASE_DESIGN:
        raise ValueError("Parent experiment changed")
    signature = "".join(sha((HERE/n).read_bytes())+"  "+n+"\n" for n in ("PROTOCOL.md","settings_channels.py")).encode("ascii")
    if signature != (HERE/"DESIGN.sha256").read_bytes() or sha(signature)!=DESIGN:
        raise ValueError("Study design changed")
    return sha(b"".join(k.encode()+b"\0"+hashlib.sha256((HERE/k).read_bytes()).digest() for k in PROGRAM))


def restrict(output):
    readable = {HERE/n for n in (*PROGRAM,"pilot.json","settings_channels.py","PROTOCOL.md","DESIGN.sha256")}
    readable |= {BASE/n for n in (*parent.PROGRAM,"PROTOCOL.md","DESIGN.sha256","settings.py")}

    def gate(event,args):
        if event.startswith(("socket.","subprocess.","os.system","os.remove","os.mkdir","os.rename","os.spawn","os.exec")):
            raise PermissionError()
        if event == "open" and isinstance(args[0],(str,bytes,os.PathLike)):
            path = Path(os.fsdecode(args[0])).absolute()
            if args[2] & (os.O_CREAT|os.O_WRONLY|os.O_RDWR):
                if not output or path!=output or not args[2] & os.O_EXCL:
                    raise PermissionError()
            elif path not in readable and not any(path.is_relative_to(Path(p)) for p in (sys.prefix,sys.base_prefix)):
                raise PermissionError()
    sys.addaudithook(gate)


def main(args):
    if args not in (["test"], ["pilot"], ["confirm"]):
        raise SystemExit("Choose test, pilot or confirm only.")
    stage = args[0]
    output = HERE / (stage+".json") if stage != "test" else None
    if output and (output.exists() or output.is_symlink()):
        raise SystemExit("Stage already on file.")
    import test_channels
    restrict(output)
    digest = source()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_channels)
    tests = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
    if not tests.wasSuccessful() or tests.skipped:
        import re
        for test, why in tests.failures+tests.errors:
            where = re.findall(r'File ".*?([A-Za-z_]+\.py)", line ([0-9]+)',why)
            print(test.id(),why.splitlines()[-1].split(":")[0],where[-4:])
        raise SystemExit("Checks failed.")
    print("All",tests.testsRun,"checks passed. Program",digest,flush=True)
    if stage == "test":
        return 0
    if stage == "confirm":
        fname = HERE / "pilot.json"
        if fname.is_symlink() or not fname.is_file():
            raise ValueError("Missing pilot")
        pilot = json.loads(fname.read_bytes())
        if pilot["stage"]!="pilot" or pilot["design"]!=DESIGN or pilot["program"]!=digest:
            raise ValueError("Pilot and confirmation must match")
        if pilot["summary"] != experiment.summarize(pilot["replicates"], "pilot"):
            raise ValueError("Pilot arithmetic changed")
    seeds = spec.CONFIRM if stage=="confirm" else spec.PILOT
    records=[]
    for k, seed in enumerate(seeds,1):
        worlds = {world:experiment.simulate(seed,world) for world in spec.WORLDS}
        records.append({"seed":seed,"worlds":worlds})
        print("Completed artificial population",k,"of",len(seeds),flush=True)
    result = {"stage":stage,"scope":"Invented English and numerical textures only. No Boston data.",
              "design":DESIGN,"program":digest,"parent":spec.BASE_PROGRAM,"replicates":records,
              "versions":{"python":list(sys.version_info[:3]),"numpy":parent.np.__version__,
                          "scipy":parent.scipy.__version__,"lightgbm":lightgbm.__version__,"sklearn":sklearn.__version__},
              "summary":experiment.summarize(records,stage)}
    if digest!=source():
        raise ValueError("Program changed during measurement")
    payload = json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n"
    with output.open("x",encoding="utf8",newline="\n") as handle:
        handle.write(payload)
    print("Only aggregate evidence was saved.",flush=True)
    return 0


if __name__=="__main__":
    sys.exit(main(sys.argv[1:]))
