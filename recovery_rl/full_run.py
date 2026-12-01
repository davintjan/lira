"""
Two-arm Push-T from start to finish with the recovery policy plugged in, as it would run for real: Push-T's
diffusion policy drives both arms, and when an arm's StuckTrigger fires the RL policy takes over, then hands
back -- by the same rules as its training episodes (env.py), and seeing the same observations:

  takeover   an arm gets stuck: the RL policy drives every arm still at work, as each episode starts
  handback   an arm goes back to Push-T after HANDBACK_STEPS clear checks in a row (Push-T's command barely
             changed by the CBF; pushing, the probe near the T), or once its push is over
  probation  for PROBATION after the last handback, an arm stuck again goes back to the RL policy on its own;
             past that, the takeover counts as recovered and the next stuck arm starts a new one
  no limit   the RL policy drives until it hands back (training cut episodes off after EPISODE_TIME)
  snapshots  with --snapshots DIR: once an arm has been RL-driven EPISODE_TIME without handing back (where
             training would have cut the episode off), a Snapshot, then one every SNAP_EVERY while it lasts --
             the states the policy gets itself into, to train on

none instead of a checkpoint: Push-T and the CBF alone -- to compare. --posture-gain (env.py) applies to
Push-T's command as well as the RL policy's; 0: Push-T as LiRA's, as collect.py ran it.
Red spheres: the RL policy's probe targets. Blue: Push-T's own.

Run from this directory, on a test seed (training used 0-99, its test snapshots 1000-1019):
  ../lira/.venv/bin/python full_run.py runs/ppo/best/ppo_best.zip --seed 1000 --view
  ../lira/.venv/bin/python full_run.py runs/ppo/best/ppo_best.zip --seed 1000 --record videos/full.mp4
  ../lira/.venv/bin/python full_run.py none --seed 1000 --view
  ../lira/.venv/bin/python full_run.py runs/ppo_joint/best/ppo_best.zip --seed 0 --max-time 600 --quiet --snapshots data/full_run
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering for --record; must precede `import mujoco`
os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")  # the viewer window, as dual_pusht_sim.py

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from env import (EPISODE_TIME, HANDBACK_STEPS, MAX_OFFSET, PHASES, POSTURE_GAIN, PROBATION, PROBE_Z, RL_DT,  # noqa: E402
                 RecoveryEnv)
from episode import draw_targets  # noqa: E402
from rollout import DualPushT, load_shared_policy  # noqa: E402
from snapshot import Snapshot  # noqa: E402
from trigger import StuckTrigger  # noqa: E402

SNAP_EVERY = 2.0  # s between snapshots while an arm stays RL-driven past EPISODE_TIME


class FullRun(RecoveryEnv):
    """One seed's run. act(obs) -> action (6,) in [-1, 1], as a checkpoint's (evaluate.checkpoint_policy);
    None: no recovery. Reuses RecoveryEnv's observation and probe driver, so the policy sees what it
    trained on."""

    def __init__(self, policy, seed, act, zigzag=True, obstacle=True, quiet=False, posture_gain=POSTURE_GAIN,
                 push_from_stem=True):
        super().__init__([], policy, posture_gain=posture_gain)
        self.act, self.quiet = act, quiet
        with self._pusht_log():
            self.sim = DualPushT(policy, seed, zigzag=zigzag, obstacle=obstacle,  # plans both reaches
                                 posture_gain=posture_gain, push_from_stem=push_from_stem)
        n = len(self.sim.arms)
        self.driven, self.clear_steps, self.handed_at = [False] * n, [0] * n, [-np.inf] * n
        self.triggers = [StuckTrigger(push_arm) for push_arm in self.sim.arms]
        self.clock = self.sim.time
        self.stop = lambda: False  # True ends the run early (the viewer window closed)
        self.takeovers = self.recovered = self.restuck = self.stuck = 0
        self.rl_time = 0.0  # s the RL policy drove at least one arm
        self.started = None  # sim time of the current takeover
        self.driven_since = [None] * n  # sim time each RL-driven arm was taken
        self.snapshot_dir, self.snapshots, self.last_snap = None, 0, -np.inf  # --snapshots

    def _pusht_log(self):
        return contextlib.redirect_stdout(io.StringIO()) if self.quiet else contextlib.nullcontext()

    def log(self, message):
        print(f"[{self.sim.time:6.2f}s] >> {message}")

    def run(self, max_time):
        """To the end: both arms done pushing, or max_time. Returns success / done / timeout, as collect.py."""
        sim, arms = self.sim, self.sim.arms
        recovering = False  # from a takeover until it's recovered: a stuck arm then goes back to RL alone
        was_stuck = [False] * len(arms)
        while sim.time < max_time and not sim.finished and not self.stop():
            if any(self.driven):  # as RecoveryEnv.step
                action = np.clip(np.asarray(self.act(self._obs()), dtype=float).reshape(self.action_shape), -1, 1)
                for k, push_arm in enumerate(arms):
                    target = push_arm.arm.probe_pos() + MAX_OFFSET * action[k]
                    target[2] = np.clip(target[2], *PROBE_Z)
                    self.targets[k] = target if self.driven[k] else np.nan
                drive = [self._driver(self.targets[k]) if self.driven[k] else None for k in range(len(arms))]
                self.rl_time += RL_DT
            else:
                self.targets[:] = np.nan
                drive = (None,) * len(arms)
            with self._pusht_log():
                self._advance(drive)

            stuck = [not self.driven[k] and trigger.check(sim.time) for k, trigger in enumerate(self.triggers)]
            if self.act is None:  # no recovery: just count each stuck stretch
                new = [push_arm.name for push_arm, s, w in zip(arms, stuck, was_stuck) if s and not w]
                if new:
                    self.stuck += len(new)
                    self.log(f"{', '.join(new)} stuck (no recovery)")
                was_stuck = stuck
            elif any(stuck):
                names = ", ".join(push_arm.name for push_arm, s in zip(arms, stuck) if s)
                if recovering:  # stuck again after handback: that arm alone, as RecoveryEnv._watch
                    take = [k for k, s in enumerate(stuck) if s]
                    self.restuck += len(take)
                    self.log(f"{names} stuck again: back to RL")
                else:  # a new takeover: every arm still at work, as RecoveryEnv.reset
                    take = [k for k, push_arm in enumerate(arms) if push_arm.phase in PHASES]
                    recovering, self.takeovers, self.started = True, self.takeovers + 1, sim.time
                    self.log(f"{names} stuck: RL takes over " + ", ".join(arms[k].name for k in take))
                for k in take:
                    self.driven[k], self.clear_steps[k], self.driven_since[k] = True, 0, sim.time

            for k, push_arm in enumerate(arms):  # handback, as RecoveryEnv.step (RecoveryEnv._clear)
                if not self.driven[k]:
                    continue
                done = push_arm.phase not in PHASES
                clear = done or self._clear(push_arm)
                self.clear_steps[k] = self.clear_steps[k] + 1 if clear else 0
                if self.clear_steps[k] >= HANDBACK_STEPS or done:
                    self.driven[k], self.handed_at[k], self.driven_since[k] = False, sim.time, None
                    self.triggers[k].reset()
                    self.log(f"{push_arm.name} back to Push-T")
            self._maybe_snapshot()
            if recovering and not any(self.driven) and sim.time - max(self.handed_at) >= PROBATION - 1e-9:
                recovering = False
                self.recovered += 1
                self.log(f"recovered: {PROBATION:.0f} s on Push-T without getting stuck "
                         f"({sim.time - self.started:.1f} s since the takeover)")
        if sim.finished:
            return "success" if all(push_arm.succeeded for push_arm in arms) else "done"
        return "timeout"

    def _maybe_snapshot(self):
        """With --snapshots: a Snapshot if an arm has been RL-driven EPISODE_TIME or more, SNAP_EVERY apart."""
        sim = self.sim
        late = [push_arm.name for push_arm, since in zip(sim.arms, self.driven_since)
                if since is not None and sim.time - since >= EPISODE_TIME - 1e-9]
        if self.snapshot_dir is None or not late or sim.time - self.last_snap < SNAP_EVERY - 1e-9:
            return
        path = self.snapshot_dir / f"seed_{sim.seed:05d}_{self.snapshots:03d}.npz"
        Snapshot.capture(sim, self.triggers).save(path)
        self.snapshots, self.last_snap = self.snapshots + 1, sim.time
        self.log(f"snapshot {path.name}: {', '.join(late)} RL-driven {EPISODE_TIME:.0f}+ s")

    def summary(self, outcome):
        sim = self.sim
        coverage = ", ".join(f"{push_arm.name} {push_arm.frame.coverage(push_arm.arm.data) * 100:.0f}%"
                             for push_arm in sim.arms)
        text = f"{outcome} at {sim.time:.1f} s, coverage {coverage}; "
        if self.act is None:
            text += f"arms got stuck {self.stuck} times"
        else:
            text += (f"{self.takeovers} takeovers, {self.recovered} recovered, RL drove {self.rl_time:.1f} s, "
                     f"{self.restuck} arm(s) stuck again after handback")
            if self.snapshot_dir is not None:
                text += f", {self.snapshots} snapshots"
        return text + f"; arm contact ticks {sim.arm_monitor.contact_ticks}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", help="a train.py checkpoint .zip, or none: no recovery")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-time", type=float, default=300.0, help="s of sim time")
    parser.add_argument("--view", action="store_true", help="watch in a window, about real time")
    parser.add_argument("--record", metavar="PATH", help="PATH=out.mp4 writes out_front.mp4 and out_top.mp4")
    parser.add_argument("--quiet", action="store_true", help="hide Push-T's own log lines")
    parser.add_argument("--posture-gain", type=float, default=POSTURE_GAIN,
                        help="posture pull on Push-T's and the RL policy's commands (env.py); 0: off, as "
                             "LiRA's Push-T and the policies trained before it")
    parser.add_argument("--snapshots", metavar="DIR", type=pathlib.Path,
                        help="save a Snapshot here every SNAP_EVERY while an arm is RL-driven past EPISODE_TIME")
    args = parser.parse_args(argv)

    if args.policy == "none":
        act = None
    else:
        from evaluate import checkpoint_policy
        act = checkpoint_policy(args.policy)
    print(f"seed {args.seed}, recovery: {args.policy}")
    runner = FullRun(load_shared_policy(), args.seed, act, quiet=args.quiet, posture_gain=args.posture_gain)
    sim = runner.sim
    if args.snapshots is not None:
        args.snapshots.mkdir(parents=True, exist_ok=True)
        runner.snapshot_dir = args.snapshots

    if args.view:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
            def on_tick(runner):
                start = time.perf_counter()
                viewer.user_scn.ngeom = 0
                draw_targets(runner, viewer.user_scn)
                viewer.sync()
                time.sleep(max(0.0, 0.008 - (time.perf_counter() - start)))  # about real time
            runner.on_tick, runner.stop = on_tick, lambda: not viewer.is_running()
            outcome = runner.run(args.max_time)
            print(runner.summary(outcome) + "\nclose the window to exit")
            while viewer.is_running():
                time.sleep(0.1)
        return

    if args.record:
        from mj.recorder import Recorder
        pathlib.Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        with Recorder(sim.model, args.record) as recorder:
            runner.on_tick = lambda runner: recorder.capture(sim.data, lambda scn: draw_targets(runner, scn))
            outcome = runner.run(args.max_time)
    else:
        outcome = runner.run(args.max_time)
    print(runner.summary(outcome))


if __name__ == "__main__":
    main()
