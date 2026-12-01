"""
Copies the distinct snapshots of a folder to another: a long RL-driven stretch saves many snapshots of one
frozen pose. Per seed, in time order, a snapshot is kept unless one already kept has
  the same phases, each probe within PROBE_TOL, and each T's coverage within COVERAGE_TOL

From this directory:
  ../lira/.venv/bin/python unique_snapshots.py data/full_run data/full_run_unique
"""
import argparse
import collections
import pathlib
import shutil

import numpy as np

import rollout  # noqa: F401  (puts ../lira on the path, for snapshot's imports)
from snapshot import Snapshot

PROBE_TOL = 0.05     # m
COVERAGE_TOL = 0.02  # fraction of the goal


def same(a, b):
    return ([arm["phase"] for arm in a.meta["arms"]] == [arm["phase"] for arm in b.meta["arms"]]
            and (np.linalg.norm(a.probe - b.probe, axis=1) < PROBE_TOL).all()
            and (np.abs(a.coverage - b.coverage) < COVERAGE_TOL).all())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", type=pathlib.Path)
    parser.add_argument("dst", type=pathlib.Path)
    args = parser.parse_args(argv)

    by_seed = collections.defaultdict(list)
    for path in sorted(args.src.glob("seed_*.npz")):
        by_seed[int(path.stem.split("_")[1])].append(path)
    args.dst.mkdir(parents=True, exist_ok=True)
    total = kept_total = 0
    for seed, paths in sorted(by_seed.items()):
        snaps = sorted(((Snapshot.load(p), p) for p in paths), key=lambda sp: sp[0].meta["time"])
        kept = []
        for snap, path in snaps:
            if not any(same(snap, k) for k in kept):
                kept.append(snap)
                shutil.copy2(path, args.dst / path.name)
        total, kept_total = total + len(snaps), kept_total + len(kept)
        print(f"seed {seed}: {len(kept)} of {len(snaps)} kept")
    print(f"{kept_total} of {total} snapshots kept in {args.dst}")


if __name__ == "__main__":
    main()
