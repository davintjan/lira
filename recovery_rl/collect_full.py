"""
Full runs (full_run.py) on many training seeds with the RL policy plugged in, saving a Snapshot whenever an
arm stays RL-driven past EPISODE_TIME: the states the policy gets itself into, to train on. Each seed runs
in its own full_run.py process, --workers at a time, its log in OUT/logs/.

  --seeds 0:100 --pick 20   20 seeds drawn at random (fixed --rng) from 0-99; --pick 0: all of them

From this directory:
  ../lira/.venv/bin/python collect_full.py runs/ppo_joint/best/ppo_best.zip --seeds 0:100 --pick 20 --out data/full_run
Then keep the distinct ones: unique_snapshots.py.
"""
import argparse
import concurrent.futures
import os
import pathlib
import subprocess
import sys
import time

import numpy as np


def run_seed(policy, seed, out, max_time):
    log = out / "logs" / f"seed_{seed:05d}.log"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    start = time.time()
    with open(log, "w") as f:
        code = subprocess.call([sys.executable, "full_run.py", policy, "--seed", str(seed), "--max-time",
                                str(max_time), "--quiet", "--snapshots", str(out)], stdout=f, stderr=subprocess.STDOUT,
                               env=env)
    lines = log.read_text().strip().splitlines()
    return seed, code, time.time() - start, lines[-1] if lines else ""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", help="a train.py checkpoint .zip")
    parser.add_argument("--seeds", default="0:100", help="a range a:b of seeds to draw from")
    parser.add_argument("--pick", type=int, default=20, help="seeds drawn at random from the range; 0: all")
    parser.add_argument("--rng", type=int, default=0, help="seed of the draw, so it can be repeated")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/full_run"))
    parser.add_argument("--max-time", type=float, default=600.0, help="s of sim time per seed")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)

    a, b = map(int, args.seeds.split(":"))
    seeds = np.arange(a, b)
    if args.pick:
        seeds = np.sort(np.random.default_rng(args.rng).choice(seeds, args.pick, replace=False))
    seeds = [int(s) for s in seeds]
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    print(f"{len(seeds)} seeds: {seeds}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run_seed, args.policy, seed, args.out, args.max_time) for seed in seeds]
        for job in concurrent.futures.as_completed(jobs):
            seed, code, wall, last = job.result()
            print(f"seed {seed} ({wall / 60:.1f} min{'' if code == 0 else f', exit {code}'}): {last}", flush=True)
    total = len(list(args.out.glob("seed_*.npz")))
    print(f"{total} snapshots in {args.out}")


if __name__ == "__main__":
    main()
