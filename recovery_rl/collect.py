"""
Collects stuck states: runs two-arm Push-T (rollout.DualPushT) headless over a range of seeds, each to the
end -- both arms done pushing, or --max-time -- whatever the outcome. Every time an arm can't follow its
target (StuckTrigger), it saves a Snapshot, then another every SNAP_EVERY while that arm stays stuck, up to
SNAPS_PER_STUCK; once the arm has followed its target again for REARM_AFTER, the next stuck stretch gets
its own.

  <out>/config.json                   what the runs were made with; a resumed collection must match it
  <out>/runs.jsonl                    one line per seed: outcome (success / done / timeout / error), sim and
                                      wall time, each arm's coverage, and every snapshot taken
  <out>/snapshots/seed_XXXXX_NN.npz   the stuck moments, NN in the order they were taken
  <out>/logs/seed_XXXXX.txt           that run's printout (plans, push log)

Seeds already in runs.jsonl are skipped, so an interrupted collection picks up where it stopped. Keep
training and test seeds in separate ranges and separate out dirs, e.g. 0:100 and 1000:1020.

Run from this directory:
  ../lira/.venv/bin/python collect.py --seeds 0:100 --zigzag --out data/train
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per worker: the workers already fill the cores

import argparse  # noqa: E402
import collections  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import functools  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

from rollout import DDIM_STEPS, DEVICE, REFERENCE_CHECKPOINT, DualPushT, load_shared_policy  # noqa: E402
from snapshot import Snapshot  # noqa: E402
from trigger import TRIGGER_DT, StuckTrigger, TriggerConfig  # noqa: E402

TRIGGER = TriggerConfig()
SNAP_EVERY = 2.0     # s between snapshots while an arm stays stuck
SNAPS_PER_STUCK = 3  # snapshots per stuck stretch of one arm: past that, a stuck arm barely changes
REARM_AFTER = 1.0    # s an arm must follow its target before its next stuck stretch counts as a new one
_policy = None  # each worker's loaded policy (_init_worker)


def _init_worker(checkpoint, device, ddim_steps):
    import torch
    torch.set_num_threads(1)
    global _policy
    _policy = load_shared_policy(checkpoint, device, ddim_steps)


def run(sim, triggers, max_time, snapshot):
    """Steps sim to the end, calling snapshot(stuck) whenever one is due -- stuck: which arms are. Returns
    the outcome: "success" (both arms reached their goal), "done" (both done pushing, not both at the goal),
    or "timeout" (max_time)."""
    taken = [0] * len(triggers)       # snapshots so far in each arm's current stuck stretch
    last = [0.0] * len(triggers)      # sim time of the last of them
    free_since = [None] * len(triggers)  # sim time each arm last started following its target again
    next_check = sim.time
    while sim.time < max_time and not sim.finished:
        sim.step()
        if sim.time < next_check:
            continue
        next_check += TRIGGER_DT
        sim.sync()  # the arms' models to the state after this tick's physics
        clearances = sim.obstacle_clearances()
        stuck = [trigger.check(sim.time, clearance) for trigger, clearance in zip(triggers, clearances)]
        due = []
        for k, is_stuck in enumerate(stuck):
            if not is_stuck:
                if free_since[k] is None:
                    free_since[k] = sim.time
                if sim.time - free_since[k] >= REARM_AFTER:
                    taken[k] = 0  # following its target again: the next stuck stretch starts over
                continue
            free_since[k] = None
            if taken[k] < SNAPS_PER_STUCK and (taken[k] == 0 or sim.time - last[k] >= SNAP_EVERY):
                due.append(k)
        if due:
            snapshot(stuck)
            for k in due:
                taken[k] += 1
                last[k] = sim.time
    if sim.finished:
        return "success" if all(push_arm.succeeded for push_arm in sim.arms) else "done"
    return "timeout"


def run_seed(seed, cfg):
    """One run, in a worker: its line for runs.jsonl. Saves its snapshots as it goes."""
    out = pathlib.Path(cfg["out"])
    for stale in (out / "snapshots").glob(f"seed_{seed:05d}_*.npz"):  # left by an interrupted earlier try
        stale.unlink()
    events = []
    t0 = time.perf_counter()
    with open(out / "logs" / f"seed_{seed:05d}.txt", "w") as log, contextlib.redirect_stdout(log):
        try:
            sim = DualPushT(_policy, seed, zigzag=cfg["zigzag"], obstacle=cfg["obstacle"], planner=cfg["planner"],
                            device=cfg["device"])
            triggers = [StuckTrigger(push_arm, TRIGGER) for push_arm in sim.arms]

            def snapshot(stuck):
                Snapshot.capture(sim, triggers).save(out / "snapshots" / f"seed_{seed:05d}_{len(events):02d}.npz")
                events.append({"time": round(sim.time, 3), "arms": [
                    {"phase": push_arm.phase, "stuck": is_stuck, "reasons": sorted(trigger.reasons)}
                    for push_arm, trigger, is_stuck in zip(sim.arms, triggers, stuck)]})

            outcome = run(sim, triggers, cfg["max_time"], snapshot)
        except Exception as error:  # one bad seed (e.g. a planner failure) shouldn't end the collection
            traceback.print_exc()
            return {"seed": seed, "outcome": "error", "error": repr(error), "snapshots": len(events),
                    "wall": round(time.perf_counter() - t0, 1)}
    return {
        "seed": seed, "outcome": outcome, "time": round(sim.time, 3), "wall": round(time.perf_counter() - t0, 1),
        "arm_contact_ticks": sim.arm_monitor.contact_ticks, "snapshots": len(events),
        "arms": [{"name": push_arm.name, "phase": push_arm.phase,
                  "coverage": round(push_arm.frame.coverage(push_arm.arm.data), 4)} for push_arm in sim.arms],
        "events": events,
    }


def parse_seeds(text):
    start, end = (int(part) for part in text.split(":"))
    return range(start, end)


def check_config(out, cfg):
    """Writes config.json, or checks a resumed collection was made the same way."""
    path = out / "config.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != cfg:
            changed = sorted(k for k in saved.keys() | cfg.keys() if saved.get(k) != cfg.get(k))
            raise SystemExit(f"{out} was collected with different settings ({', '.join(changed)}): "
                             f"use another --out")
    else:
        path.write_text(json.dumps(cfg, indent=2) + "\n")


def summarize(runs_path):
    runs = [json.loads(line) for line in runs_path.read_text().splitlines() if line.strip()]
    outcomes = collections.Counter(run["outcome"] for run in runs)
    print(f"\n{len(runs)} runs: " + ", ".join(f"{name} {count}" for name, count in sorted(outcomes.items())))
    counts = sorted(run["snapshots"] for run in runs)
    print(f"{sum(counts)} snapshots: {counts[len(counts) // 2]} per run (median), {counts[-1]} at most, "
          f"{sum(1 for c in counts if c == 0)} runs without any")
    names = {}
    for run in runs:
        for k, arm in enumerate(run.get("arms", [])):
            names[k] = arm["name"]
    stuck = collections.Counter(f"{names.get(k, k)} {arm['phase']} ({'+'.join(arm['reasons'])})"
                                for run in runs for event in run.get("events", [])
                                for k, arm in enumerate(event["arms"]) if arm["stuck"])
    if stuck:
        print("stuck arms: " + ", ".join(f"{name} {count}" for name, count in stuck.most_common()))
    walls = [run["wall"] for run in runs]
    print(f"wall time per run {sum(walls) / len(walls):.0f} s (mean)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=parse_seeds, required=True, help="START:END, END excluded")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--zigzag", action="store_true", help="each arm plays the other's board")
    parser.add_argument("--no-obstacle", action="store_true", help="leave the obstacle parked off the table")
    parser.add_argument("--max-time", type=float, default=300.0, help="s of sim time per run")
    parser.add_argument("--workers", type=int, default=3,
                        help="parallel runs, each with its own policy copy (~1.5 GB RAM); 0 runs in this process")
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--ddim-steps", type=int, default=DDIM_STEPS, help="0 = the checkpoint's DDPM")
    parser.add_argument("--planner", choices=("sqp", "gd"), default="sqp")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=REFERENCE_CHECKPOINT)
    args = parser.parse_args(argv)

    for sub in ("snapshots", "logs"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    cfg = {"out": str(args.out), "zigzag": args.zigzag, "obstacle": not args.no_obstacle, "max_time": args.max_time,
           "device": args.device, "ddim_steps": args.ddim_steps, "planner": args.planner,
           "checkpoint": str(args.checkpoint), "trigger": dataclasses.asdict(TRIGGER),
           "snap_every": SNAP_EVERY, "snaps_per_stuck": SNAPS_PER_STUCK, "rearm_after": REARM_AFTER}
    check_config(args.out, {k: v for k, v in cfg.items() if k not in ("out", "device")})

    runs_path = args.out / "runs.jsonl"
    done = ({json.loads(line)["seed"] for line in runs_path.read_text().splitlines() if line.strip()}
            if runs_path.exists() else set())
    todo = [seed for seed in args.seeds if seed not in done]
    print(f"{len(todo)} runs to go ({len(args.seeds) - len(todo)} already in {runs_path})")

    init_args = (args.checkpoint, args.device, args.ddim_steps)
    job = functools.partial(run_seed, cfg=cfg)
    with open(runs_path, "a") as runs, contextlib.ExitStack() as stack:
        if args.workers == 0:
            _init_worker(*init_args)
            results = map(job, todo)
        else:
            pool = stack.enter_context(mp.get_context("spawn").Pool(args.workers, _init_worker, init_args))
            results = pool.imap_unordered(job, todo)
        for k, result in enumerate(results, 1):
            runs.write(json.dumps(result) + "\n")
            runs.flush()
            coverage = " ".join(f"{arm['coverage'] * 100:.0f}%" for arm in result.get("arms", []))
            print(f"[{k}/{len(todo)}] seed {result['seed']}: {result['outcome']}"
                  + (f" at {result['time']:.1f} s, coverage {coverage}" if "time" in result else "")
                  + f", {result['snapshots']} snapshots ({result['wall']:.0f} s wall)")
    if runs_path.exists():
        summarize(runs_path)


if __name__ == "__main__":
    main()
