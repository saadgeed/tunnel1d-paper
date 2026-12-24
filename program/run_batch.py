"""Run a list of cases, several at a time.

    python run_batch.py jobs.txt 12

jobs.txt: one line per run = the arguments of run_case.py
          (blank lines and lines starting with # are skipped).
A run whose result file already exists is skipped.  Each run writes its
screen output to ../data/runs/logs/<result name>.log.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "data" / "runs"
LOGS = RUNS / "logs"


def result_name(args):
    """The file name run_case.py will use for these arguments."""
    a = args.split()
    case, scheme, dx = a[0], a[1], float(a[2])
    opt = {a[i]: a[i + 1] for i in range(3, len(a)) if a[i].startswith("--") and i + 1 < len(a)}
    name = case
    if "--ramp" in opt:
        name += f"_ramp{float(opt['--ramp']):g}"
    if "--speed" in opt:
        name += f"_v{float(opt['--speed']):g}"
    if "--accel" in opt:
        name += f"_a{float(opt['--accel']):g}"
    if "--cf" in opt:
        name += "_fric"
    tag = f"{name}_{scheme}_dx{dx:g}"
    if "--tag" in opt:
        tag += f"_{opt['--tag']}"
    return tag


def one(args):
    tag = result_name(args)
    if (RUNS / f"{tag}.npz").exists():
        return tag, "kept", 0.0
    t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(LOGS / f"{tag}.log", "w") as log:
        rc = subprocess.call([sys.executable, str(HERE / "run_case.py"), *args.split()],
                             stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    return tag, "ok" if rc == 0 else f"FAILED ({rc})", time.time() - t0


def main():
    jobs = [ln.strip() for ln in Path(sys.argv[1]).read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    LOGS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for tag, state, secs in pool.map(one, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] {tag}: {state} ({secs:.0f} s; total {time.time() - t0:.0f} s)",
                  flush=True)


if __name__ == "__main__":
    main()
