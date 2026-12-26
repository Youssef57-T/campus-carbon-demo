"""Run independent CLI jobs (e.g. one training seed each) as parallel subprocesses with per-job log files."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Sequence, Tuple

from utils.config import ROOT

Job = Tuple[str, Sequence[str]]  # (name, argv after `python`)


def run_jobs(jobs: List[Job], max_workers: int = 3, log_dir: Path | None = None, poll: float = 5.0) -> dict:
    """Run `python <argv>` for every job, at most `max_workers` at a time. Returns {name: exit code}."""
    log_dir = Path(log_dir or ROOT / "results" / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    # One BLAS/OpenMP thread per job: OpenBLAS otherwise reserves per-thread buffers for every core in every
    # process, which exhausted RAM with several parallel jobs on an 8 GB laptop.
    env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    pending, running, codes = list(jobs), {}, {}
    while pending or running:
        while pending and len(running) < max_workers:
            name, argv = pending.pop(0)
            log = open(log_dir / f"{name}.log", "w", encoding="utf8")
            proc = subprocess.Popen([sys.executable, *argv], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
            running[name] = (proc, log, time.time())
            print(f"[start] {name}: python {' '.join(argv)}", flush=True)
        for name in list(running):
            proc, log, t0 = running[name]
            if proc.poll() is not None:
                log.close()
                codes[name] = proc.returncode
                status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode}), see {log_dir / (name + '.log')}"
                print(f"[done ] {name} in {(time.time() - t0) / 60:.1f} min: {status}", flush=True)
                del running[name]
        if running:
            time.sleep(poll)
    return codes


def seed_jobs(module: str, config: str, mode: str, seeds: Sequence[int], prefix: str,
              extra: Sequence[str] = ()) -> List[Job]:
    """One job per seed: python -m <module> --config <config> --mode <mode> --seeds <seed> [extra]."""
    return [(f"{prefix}_s{s}", ["-m", module, "--config", config, "--mode", mode, "--seeds", str(s), *extra])
            for s in seeds]
