"""
Scores a policy on fixed sets of snapshots: the same snapshots every time, each episode seeded from its
snapshot's name, so checkpoints are compared on equal terms. The policy acts deterministically (its mean
action).

  pick(folder, n)            n snapshots spread over the folder's seeds, round-robin, so no seed dominates
  evaluate(env, act, snaps)  success rate, mean return, mean RL steps, mean arms stuck again after handback,
                             mean near-singular arm-steps, near-joint-limit arm-steps, mean distance from
                             the T while pushing (env.py's reward terms)

train.py runs it on data/test/hard and easy/ every --eval-every steps. As a script, on a checkpoint or a
stand-in policy (zero: hold still, random), from this directory:
  ../lira/.venv/bin/python evaluate.py runs/ppo/best/ppo_best.zip
  ../lira/.venv/bin/python evaluate.py zero
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import collections  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import pathlib  # noqa: E402
import pickle  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402

SETS = {"hard": 40, "easy": 20}  # snapshots per set: ~5 min of episodes in all


def pick(folder, n, seed=0):
    """n snapshots from folder, one per seed in turn (shuffled within each seed), the same every call."""
    by_seed = collections.defaultdict(list)
    for path in sorted(pathlib.Path(folder).glob("seed_*.npz")):
        by_seed[int(path.stem.split("_")[1])].append(path)
    rng = np.random.default_rng(seed)
    for paths in by_seed.values():
        rng.shuffle(paths)
    picked = []
    while len(picked) < n and any(by_seed.values()):
        for run in sorted(by_seed):
            if by_seed[run] and len(picked) < n:
                picked.append(by_seed[run].pop())
    return picked


KEYS = ("success", "return", "steps", "restuck", "singular", "near_limit", "t_distance")


def episode(env, act, snapshot):
    """One episode from snapshot, its KEYS: recovered, return, RL steps, arms stuck again after handback,
    RL-driven arm-steps near-singular, and with a joint near its limit, mean m from the probe to the T
    while RL-driven and pushing."""
    total = 0.0
    with contextlib.redirect_stdout(io.StringIO()):  # Push-T's own log lines
        obs, _ = env.reset(seed=zlib.crc32(snapshot.name.encode()), snapshot=snapshot)
        while True:
            obs, reward, terminated, truncated, info = env.step(act(obs))
            total += reward
            if terminated or truncated:
                return (info["outcome"] == "recovered", total, env.steps, info["restuck"], info["singular_steps"],
                        info["limit_steps"], info["t_distance"])


def evaluate(env, act, snapshots):
    results = np.array([episode(env, act, snapshot) for snapshot in snapshots], dtype=float)
    return dict(zip(KEYS, results.mean(axis=0)))


def make_env(**reward):
    """A RecoveryEnv for evaluation, in this process: it loads its own copy of Push-T's policy. reward:
    RecoveryEnv's shaping costs, if not its defaults."""
    from env import RecoveryEnv
    from rollout import load_shared_policy
    return RecoveryEnv([], load_shared_policy(), **reward)


def vecnormalize_path(path):
    """A train.py checkpoint's observation scaling: ppo_X.zip -> ppo_vecnormalize_X.pkl."""
    path = pathlib.Path(path)
    return path.with_name(path.name.replace("ppo_", "ppo_vecnormalize_", 1).replace(".zip", ".pkl"))


def checkpoint_policy(path):
    """act(obs) for a train.py checkpoint: its observation scaling, then its mean action."""
    from stable_baselines3 import PPO
    model = PPO.load(path, device="cpu")
    with open(vecnormalize_path(path), "rb") as f:
        norm = pickle.load(f)
    return lambda obs: model.predict(norm.normalize_obs(obs), deterministic=True)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", help="a checkpoint .zip, or zero / random")
    parser.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data/test"),
                        help="a sorted collection: its hard/ and easy/ are scored")
    args = parser.parse_args(argv)

    if args.policy == "zero":
        act = lambda obs: np.zeros(6)  # noqa: E731
    elif args.policy == "random":
        rng = np.random.default_rng(0)
        act = lambda obs: rng.uniform(-1.0, 1.0, 6)  # noqa: E731
    else:
        act = checkpoint_policy(args.policy)
    env = make_env()
    for name, n in SETS.items():
        snapshots = pick(args.data / name, n)
        scores = evaluate(env, act, snapshots)
        print(f"{args.data / name} ({len(snapshots)} snapshots): " + ", ".join(
            f"{key} {value:.2f}" for key, value in scores.items()))


if __name__ == "__main__":
    main()
