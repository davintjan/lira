"""
Sorts a collection's snapshots by whether holding still gets the arms out: each one runs a RecoveryEnv
episode with zero action -- every probe target at its probe, the CBF and Push-T doing the rest.

  <out>/easy/          recovered anyway: the obstacle moved on, or the CBF let go in time
  <out>/hard/          timed out: without help, the arms stay stuck
  <out>/sorted.jsonl   one line per snapshot: where it went, RL steps, arms stuck again after handback

Nothing is dropped: training can use hard/ alone and keep easy/ for checking it generalizes. Each
snapshot's episode is seeded from its name, so sorting it again gives the same answer. Files move out of
snapshots/ as they're sorted, so an interrupted run picks up where it stopped.

Run from this directory:
  ../lira/.venv/bin/python sort_snapshots.py data/train data/test
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per worker: the workers already fill the cores

import argparse  # noqa: E402
import collections  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402

from env import RecoveryEnv  # noqa: E402
from rollout import load_shared_policy  # noqa: E402

FOLDERS = {"recovered": "easy", "timeout": "hard"}
_env = None  # each worker's env (_init_worker)


def _init_worker():
    import torch
    torch.set_num_threads(1)
    global _env
    _env = RecoveryEnv([], load_shared_policy())


def hold_still(path):
    """One zero-action episode from the snapshot at path: its line for sorted.jsonl."""
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # Push-T's own log lines
            _env.reset(seed=zlib.crc32(path.name.encode()), snapshot=path)
            zero = np.zeros(_env.action_shape)
            while True:
                _, _, terminated, truncated, info = _env.step(zero)
                if terminated or truncated:
                    break
    except Exception as error:  # one bad snapshot shouldn't end the sort; it stays in snapshots/
        traceback.print_exc()
        return {"snapshot": path.name, "path": str(path), "outcome": "error", "error": repr(error)}
    return {"snapshot": path.name, "path": str(path), "outcome": info["outcome"], "steps": _env.steps,
            "restuck": info["restuck"], "wall": round(time.perf_counter() - t0, 1)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("outs", type=pathlib.Path, nargs="+", help="collect.py out dirs")
    parser.add_argument("--workers", type=int, default=4, help="parallel episodes, each with its own policy copy")
    args = parser.parse_args(argv)

    todo = [path for out in args.outs for path in sorted((out / "snapshots").glob("seed_*.npz"))]
    print(f"{len(todo)} snapshots to sort in {', '.join(str(out) for out in args.outs)}")
    for out in args.outs:
        for folder in FOLDERS.values():
            (out / folder).mkdir(exist_ok=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers, _init_worker) as pool:
        for k, result in enumerate(pool.imap_unordered(hold_still, todo), 1):
            path = pathlib.Path(result.pop("path"))
            out = path.parent.parent
            if result["outcome"] in FOLDERS:
                result["folder"] = FOLDERS[result["outcome"]]
                path.rename(out / result["folder"] / path.name)
            with open(out / "sorted.jsonl", "a") as log:
                log.write(json.dumps(result) + "\n")
            if k % 100 == 0 or k == len(todo):
                elapsed = time.perf_counter() - t0
                print(f"[{k}/{len(todo)}] {elapsed / 60:.0f} min, ~{elapsed / k * (len(todo) - k) / 60:.0f} min to go",
                      flush=True)

    for out in args.outs:
        lines = [json.loads(line) for line in (out / "sorted.jsonl").read_text().splitlines() if line.strip()]
        counts = collections.Counter(line.get("folder", line["outcome"]) for line in lines)
        print(f"{out}: " + ", ".join(f"{name} {count}" for name, count in sorted(counts.items())))


if __name__ == "__main__":
    main()
