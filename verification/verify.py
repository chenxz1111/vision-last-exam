"""Usage: python3 verify.py PR_NUMBER TASK_DIRECTORY NEW_OUTPUT_DIRECTORY"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys


def main():
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / 'manifest.json').read_text())
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pr", choices=list(manifest))
    ap.add_argument("task", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    src = args.task.resolve()
    dest = args.out.resolve()
    info = manifest[args.pr]
    for name, expected in info["sha256"].items():
        data = (src / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"Unexpected file {name}, check task revision {info['commit']}")
    print("Input and verifier hashes match", info["commit"], flush=True)
    dest.mkdir(exist_ok=False, parents=True)
    assets = src / "environment/assets"

    def run(script, *params):
        subprocess.run([sys.executable, '-B', here / script, *params], cwd=dest, check=True)

    if args.pr == "85":
        run("tide_independent.py", assets, "--compare", src / "tests/gt.json")
    elif args.pr == "86":
        run("relay_independent.py", assets / "bench.mp4", "--compare", src / "tests/gt.json")
    elif args.pr == "95":
        run("traffic_envelope.py", src)
    elif args.pr == "119":
        run("independent_stn.py", assets, dest)
        run("textile_rounding.py", src, dest / "audit.json")
    print("Checks passed for", info["task"], flush=True)


if __name__ == "__main__":
    main()
