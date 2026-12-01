"""Prepare all 99 episodes and compare every live MCP schema with its frozen counterpart."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

from phmforge_bench.ibm99 import MANIFEST, prepare, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for isolated episodes and results")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    index = read(MANIFEST)
    args.output.mkdir(parents=True)
    def check(tid):
        root = prepare(index, tid, args.output / tid, args.inputs)
        cmd = [sys.executable, "-B", "-m", "phmforge_bench.ibm99", "check", "--episode", str(root)]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if result.returncode:
            (root / "check-error.log").write_text(result.stderr)
            raise RuntimeError(f"See {root}/check-error.log and the MCP backend logs")
        return json.loads(result.stdout)
    results = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        submitted = {pool.submit(check, tid): tid for tid in index["tasks"]}
        for f in as_completed(submitted):
            tid = submitted[f]
            try:
                results[tid] = f.result()
            except Exception as exc:
                results[tid] = {"matching_experimental_schema":False, "error":str(exc)}
            print(tid, results[tid]["matching_experimental_schema"], flush=True)
    (args.output / "checks.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return 0 if all(v["matching_experimental_schema"] for v in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
