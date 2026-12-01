"""
Runs RecoveryEnv episodes with a stand-in policy (no trained one yet) and prints each step, to watch an
episode and time the env.

  random   uniform actions: what PPO's first episodes look like
  zero     every probe target at its probe: the arms held still, the CBF dodging on its own

Red spheres: the RL policy's probe targets (driven arms only). Blue: Push-T's own targets.

Run from this directory:
  ../lira/.venv/bin/python episode.py --record videos/episode.mp4   one episode, on video
  ../lira/.venv/bin/python episode.py --view                         episodes in a window
  ../lira/.venv/bin/python episode.py --episodes 20 --quiet          timing only
--data picks the snapshot folders (default the hard training ones), e.g. --data data/train/hard data/train/easy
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

from env import RecoveryEnv  # noqa: E402
from rollout import load_shared_policy  # noqa: E402

from mj.utils import draw_sphere  # noqa: E402
from pusht.task import PUSH_HEIGHT  # noqa: E402

RL_COLOR = (0.9, 0.1, 0.1, 0.9)
PUSHT_COLOR = (0.1, 0.4, 1.0, 0.9)


def draw_targets(env, scn):
    for k, push_arm in enumerate(env.sim.arms):
        if env.driven[k] and not np.isnan(env.targets[k]).any():
            draw_sphere(scn, env.targets[k], 0.012, RL_COLOR)
        if push_arm.phase == "push" and push_arm.policy.target is not None:
            draw_sphere(scn, np.append(push_arm.frame.to_table(push_arm.policy.target), PUSH_HEIGHT), 0.008,
                        PUSHT_COLOR)


def run_episode(env, act, rng, snapshot=None, quiet=False, on_step=None):
    """One episode: (return, steps, outcome, wall s)."""
    with contextlib.redirect_stdout(io.StringIO()):  # Push-T's own log lines
        obs, info = env.reset(snapshot=snapshot)
    meta_arms = [f"{push_arm.name} {push_arm.phase}" for push_arm in env.sim.arms]
    if not quiet:
        print(f"\n{info['snapshot']} at {info['time']:.1f} s: {', '.join(meta_arms)}; obs {obs.shape[0]} numbers")
    total, t0 = 0.0, time.perf_counter()
    while True:
        action = act(obs, rng)
        with contextlib.redirect_stdout(io.StringIO()):
            obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if on_step is not None:
            on_step()
        if not quiet:
            arms = "  ".join(f"{push_arm.name}: {'RL ' if driven else 'PT '}{push_arm.phase:7s} "
                             f"cbf {obs_cbf:4.2f}"
                             for push_arm, driven, obs_cbf in zip(env.sim.arms, info["driven"], _cbf_share(env)))
            print(f"  step {env.steps:2d}  reward {reward:+.2f}  {arms}")
            if info["push_t_alone"] > 0:
                print(f"           Push-T alone for {info['push_t_alone']:.1f} s -> "
                      + ("recovered" if terminated else "stuck again: " + ", ".join(
                          push_arm.name for push_arm, driven in zip(env.sim.arms, info["driven"]) if driven)))
        if terminated or truncated:
            outcome = info["outcome"]
            wall = time.perf_counter() - t0
            if not quiet:
                print(f"  -> {outcome} after {env.steps} RL steps, return {total:+.2f}, "
                      f"{info['restuck']} arm(s) stuck again after handback, "
                      f"arm contact ticks {info['arm_contact_ticks']}, {wall:.1f} s wall")
            return total, env.steps, outcome, wall


def _cbf_share(env):
    from trigger import _intervention
    return [_intervention(push_arm.last_u_des, push_arm.last_u) for push_arm in env.sim.arms]


POLICIES = {
    "random": lambda obs, rng: rng.uniform(-1.0, 1.0, (2, 3)),
    "zero": lambda obs, rng: np.zeros((2, 3)),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, nargs="+", default=[pathlib.Path("data/train/hard")],
                        help="snapshot folders to pick from")
    parser.add_argument("--snapshot", type=pathlib.Path, help="start from this snapshot (default: a random one)")
    parser.add_argument("--policy", choices=sorted(POLICIES), default="random")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record", metavar="PATH", help="video of the first episode: PATH=out.mp4 writes "
                                                         "out_front.mp4 and out_top.mp4")
    parser.add_argument("--view", action="store_true", help="watch in a window, episode after episode, until closed")
    parser.add_argument("--quiet", action="store_true", help="only the summary")
    args = parser.parse_args(argv)

    policy = load_shared_policy()
    env = RecoveryEnv(args.data, policy, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    act = POLICIES[args.policy]

    if args.view:
        import mujoco.viewer
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset(snapshot=args.snapshot)
        with mujoco.viewer.launch_passive(env.sim.model, env.sim.data) as viewer:
            def on_tick(env):
                start = time.perf_counter()
                viewer.user_scn.ngeom = 0
                draw_targets(env, viewer.user_scn)
                viewer.sync()
                time.sleep(max(0.0, 0.008 - (time.perf_counter() - start)))  # about real time
            env.on_tick = on_tick
            while viewer.is_running():
                run_episode(env, act, rng, args.snapshot)
                time.sleep(1.0)
        return

    results = []
    for episode in range(args.episodes):
        if args.record and episode == 0:
            from mj.recorder import Recorder
            with contextlib.redirect_stdout(io.StringIO()):
                env.reset(snapshot=args.snapshot)  # builds the sim, so the recorder has its model
            pathlib.Path(args.record).parent.mkdir(parents=True, exist_ok=True)
            with Recorder(env.sim.model, args.record) as recorder:
                snapshot = env.snapshot_path
                first = True

                def on_tick(env):
                    nonlocal first
                    if first:  # frames on sim time, from this episode's start
                        recorder.next_time, first = env.sim.time, False
                    recorder.capture(env.sim.data, lambda scn: draw_targets(env, scn))
                env.on_tick = on_tick
                results.append(run_episode(env, act, rng, snapshot, args.quiet))
            env.on_tick = None
        else:
            results.append(run_episode(env, act, rng, args.snapshot, args.quiet))

    returns, steps, outcomes, walls = zip(*results)
    recovered = sum(o == "recovered" for o in outcomes)
    print(f"\n{len(results)} episodes ({args.policy}): {recovered} recovered, {len(results) - recovered} timeouts, "
          f"mean return {np.mean(returns):+.2f}; {sum(steps)} steps in {sum(walls):.0f} s wall = "
          f"{sum(steps) / sum(walls):.1f} steps/s")


if __name__ == "__main__":
    main()
