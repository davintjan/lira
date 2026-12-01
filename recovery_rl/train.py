"""
Trains the recovery policy: PPO (Stable-Baselines3) on RecoveryEnv, --envs episodes at a time, one process
each (each with its own copy of Push-T's diffusion policy, ~1 GB RAM and ~0.4 GB GPU).

  runs/<name>/checkpoints/   ppo_<steps>_steps.zip + ppo_vecnormalize_<steps>_steps.pkl: the policy, and
                             the observation scaling it was trained with -- every --save-every steps
  runs/<name>/best/          ppo_best.zip + ppo_vecnormalize_best.pkl: the checkpoint with the best test
                             success on hard snapshots so far (best.json: when, and its scores)
  runs/<name>/progress.csv   per update: mean return, episode length, success rate, losses; eval/ rows
  runs/<name>/events.*       the same for TensorBoard:  ../lira/.venv/bin/tensorboard --logdir runs
  runs/<name>/config.json    what it was started with

Eval: every --eval-every steps, training pauses (~5 min) for evaluate.py's fixed test snapshots -- 40 from
--eval-data's hard/, 20 from its easy/ -- with the policy's mean action, in this process. Logged as
eval/hard_success, eval/easy_success, ... Train success rising while eval/hard_success stalls: overfitting.

Stop:    Ctrl+C, or  touch runs/<name>/STOP  -- either way it saves a checkpoint first
Resume:  the same command again: it picks up from the newest checkpoint

Data: --data folders, all mixed: a seed at random, then one of its snapshots. With --data-weights, one
weight per --data item: each item is a group (folders joined by commas), picked with that weight first --
so a small folder isn't drowned out by a big one with the same seeds.

Run from this directory:
  ../lira/.venv/bin/python train.py --name ppo
  ../lira/.venv/bin/python train.py --name ppo_dagger --init runs/ppo_joint/best/ppo_best.zip --data data/train/hard,data/train/easy data/full_run_unique --data-weights 0.7 0.3
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per process: the env processes already fill the cores

import argparse  # noqa: E402
import contextlib  # noqa: E402
import functools  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402

import evaluate  # noqa: E402
from env import DISTANCE_COST, JOINT_LIMIT_COST, NEAR_T, POSTURE_GAIN, SINGULARITY_COST  # noqa: E402

RUNS = pathlib.Path("runs")
ENV_SETTINGS = ("singularity_cost", "joint_limit_cost", "distance_cost", "near_t", "posture_gain")  # RecoveryEnv's, in config.json


class RecoveryGym(gym.Env):
    """env.RecoveryEnv as a Gymnasium env: the action flattened to 6 numbers, Push-T's printout muted, and
    info["is_success"] at the end of an episode (SB3 logs its mean as rollout/success_rate)."""

    def __init__(self, data, seed, settings, weights=None):
        import ctypes
        import gc

        import torch

        from env import RecoveryEnv
        from rollout import load_shared_policy
        torch.set_num_threads(1)
        policy = load_shared_policy()
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)  # hand back what loading the 1 GB checkpoint left behind
        self.env = RecoveryEnv(data_groups(data, weights), policy, seed=seed, weights=weights, **settings)
        obs, _ = self._quiet(self.env.reset)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, obs.shape, np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (int(np.prod(self.env.action_shape)),), np.float32)

    @staticmethod
    def _quiet(fn, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self._quiet(self.env.reset)

    def step(self, action):
        obs, reward, terminated, truncated, info = self._quiet(self.env.step, action)
        if terminated or truncated:
            info["is_success"] = info["outcome"] == "recovered"
        return obs, reward, terminated, truncated, info


def data_groups(data, weights):
    """--data as RecoveryEnv's snapshot_dirs: every folder in one mix, or with weights, a group per item."""
    groups = [[pathlib.Path(folder) for folder in item.split(",")] for item in data]
    return [folder for group in groups for folder in group] if weights is None else groups


def make_env(data, seed, settings, weights=None):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is the main process's to handle: it saves first
    return Monitor(RecoveryGym(data, seed, settings, weights))


class StopFile(BaseCallback):
    """Ends training once `path` exists (and removes it)."""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self):
        if self.path.exists():
            self.path.unlink()
            print(f"{self.path} found: stopping")
            return False
        return True


class EvalOnTest(BaseCallback):
    """Every `every` steps: evaluate.py's scores on each set of snapshots ({name: [paths]}), logged as
    eval/<name>_<score>; keeps the best checkpoint by sets' first one's success (then return) in best_dir."""

    def __init__(self, sets, every, best_dir, settings):
        super().__init__()
        self.sets, self.every, self.best_dir, self.settings = sets, every, best_dir, settings
        self.env = None  # made at the first eval: it loads a copy of Push-T's policy
        best = best_dir / "best.json"
        self.best = json.loads(best.read_text())["key"] if best.exists() else None

    def _init_callback(self):
        self.last = self.num_timesteps

    def _on_step(self):
        if self.num_timesteps - self.last >= self.every:
            self.last = self.num_timesteps
            self.run()
        return True

    def run(self):
        if self.env is None:
            self.env = evaluate.make_env(**self.settings)  # as training: returns compare
        model, norm = self.model, self.model.get_vec_normalize_env()
        act = lambda obs: model.predict(norm.normalize_obs(obs), deterministic=True)[0]  # noqa: E731
        t0 = time.perf_counter()
        scores = {}
        for name, snapshots in self.sets.items():
            scores[name] = evaluate.evaluate(self.env, act, snapshots)
            for key, value in scores[name].items():
                self.logger.record(f"eval/{name}_{key}", value)
        first = scores[next(iter(self.sets))]
        key = [first["success"], first["return"]]
        print(f"eval at {self.num_timesteps} steps ({time.perf_counter() - t0:.0f} s): " + "; ".join(
            f"{name} success {s['success']:.2f} return {s['return']:+.2f}" for name, s in scores.items()))
        if self.best is None or key > self.best:
            self.best = key
            self.best_dir.mkdir(exist_ok=True)
            model.save(self.best_dir / "ppo_best.zip")
            norm.save(str(self.best_dir / "ppo_vecnormalize_best.pkl"))
            (self.best_dir / "best.json").write_text(json.dumps(
                {"steps": self.num_timesteps, "key": key, "scores": scores}, indent=2) + "\n")
            print(f"new best: saved in {self.best_dir}")


def newest_checkpoint(folder):
    """(steps, model zip, vecnormalize pkl) of the newest checkpoint in folder, or None."""
    found = sorted((int(m.group(1)), path) for path in folder.glob("ppo_*_steps.zip")
                   if (m := re.fullmatch(r"ppo_(\d+)_steps\.zip", path.name)))
    if not found:
        return None
    steps, path = found[-1]
    return steps, path, folder / f"ppo_vecnormalize_{steps}_steps.pkl"


def save(model, folder):
    steps = model.num_timesteps
    model.save(folder / f"ppo_{steps}_steps.zip")
    model.get_vec_normalize_env().save(str(folder / f"ppo_vecnormalize_{steps}_steps.pkl"))
    print(f"saved checkpoint at {steps} steps in {folder}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="ppo", help="run folder under runs/")
    parser.add_argument("--data", nargs="+", default=["data/train/hard"],
                        help="snapshot folders to train on; with --data-weights, each a group: folders joined by commas")
    parser.add_argument("--data-weights", nargs="+", type=float,
                        help="one per --data item: how often an episode starts from that group")
    parser.add_argument("--envs", type=int, default=4, help="parallel episodes (RAM: ~1 GB each, 13 GB total)")
    parser.add_argument("--steps", type=int, default=2_000_000, help="total env steps to train for")
    parser.add_argument("--save-every", type=int, default=20_000, help="env steps between checkpoints")
    parser.add_argument("--eval-every", type=int, default=50_000, help="env steps between evals; 0: none")
    parser.add_argument("--eval-data", type=pathlib.Path, default=pathlib.Path("data/test"),
                        help="a sorted collection: evals use its hard/ and easy/")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--singularity-cost", type=float, default=SINGULARITY_COST,
                        help="reward shaping, see env.py; 0: off. A resumed run keeps what it started with")
    parser.add_argument("--joint-limit-cost", type=float, default=JOINT_LIMIT_COST,
                        help="reward shaping, see env.py; 0: off. A resumed run keeps what it started with")
    parser.add_argument("--distance-cost", type=float, default=DISTANCE_COST,
                        help="reward shaping, see env.py; 0: off. A resumed run keeps what it started with")
    parser.add_argument("--near-t", type=float, default=NEAR_T,
                        help="m: pushing, handback needs the probe this near the T, and the distance cost "
                             "starts here; see env.py. 0: off. A resumed run keeps what it started with")
    parser.add_argument("--posture-gain", type=float, default=POSTURE_GAIN,
                        help="1/s: the RL driver's posture pull toward Push-T's planned reach end, in the "
                             "probe task's null space; see env.py. 0: off. A resumed run keeps what it started with")
    parser.add_argument("--init", type=pathlib.Path,
                        help="a new run starts from this checkpoint .zip (e.g. runs/ppo/best/ppo_best.zip), "
                             "not from scratch")
    args = parser.parse_args(argv)

    sys.stdout.reconfigure(line_buffering=True)  # the log file stays current when run in the background
    # Ctrl+C and kill both stop it, after saving -- even when started in the background, which ignores Ctrl+C
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    run = RUNS / args.name
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    stop = run / "STOP"
    stop.unlink(missing_ok=True)

    previous = newest_checkpoint(checkpoints)
    config = run / "config.json"
    settings = {key: getattr(args, key) for key in ENV_SETTINGS}
    if previous is not None:  # the env it started with -- runs from before these settings: all off
        saved = json.loads(config.read_text()) if config.exists() else {}
        settings = {key: saved.get(key, 0.0) for key in ENV_SETTINGS}
    print("env settings: " + ", ".join(f"{key} {value}" for key, value in settings.items()))
    if args.data_weights is not None and len(args.data_weights) != len(args.data):
        parser.error(f"--data-weights: {len(args.data_weights)} weights for {len(args.data)} --data items")
    for k, item in enumerate(args.data):
        n = sum(len(list(pathlib.Path(folder).glob("seed_*.npz"))) for folder in item.split(","))
        share = "" if args.data_weights is None else f", {args.data_weights[k] / sum(args.data_weights):.0%} of episodes"
        print(f"data: {item} ({n} snapshots{share})")
    venv = SubprocVecEnv([functools.partial(make_env, args.data, args.seed * 1000 + rank + (previous or (0,))[0],
                                            settings, args.data_weights)
                          for rank in range(args.envs)], start_method="spawn")
    if previous is None:
        config.write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
        if args.init:  # its policy and observation scaling; its step count carries on
            venv = VecNormalize.load(str(evaluate.vecnormalize_path(args.init)), venv)
            model = PPO.load(args.init, env=venv, device="cpu")
            print(f"new run in {run}, from {args.init} ({model.num_timesteps} steps)")
        else:
            venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
            model = PPO("MlpPolicy", venv, n_steps=256, batch_size=256, n_epochs=10, learning_rate=3e-4,
                        gamma=0.99, gae_lambda=0.95, clip_range=0.2, policy_kwargs={"net_arch": [256, 256]},
                        seed=args.seed, device="cpu", verbose=1)
            print(f"new run in {run}")
    else:
        steps, model_path, norm_path = previous
        venv = VecNormalize.load(str(norm_path), venv)
        model = PPO.load(model_path, env=venv, device="cpu")
        print(f"resuming {run} from {steps} steps")
    model.set_logger(configure(str(run), ["stdout", "csv", "tensorboard"]))

    callbacks = [
        CheckpointCallback(save_freq=max(args.save_every // args.envs, 1), save_path=str(checkpoints), name_prefix="ppo",
                           save_vecnormalize=True),
        StopFile(stop),
    ]
    if args.eval_every > 0:
        sets = {name: evaluate.pick(args.eval_data / name, n) for name, n in evaluate.SETS.items()}
        callbacks.append(EvalOnTest(sets, args.eval_every, run / "best", settings))
    callbacks = CallbackList(callbacks)
    try:
        model.learn(total_timesteps=max(args.steps - model.num_timesteps, 0), callback=callbacks,
                    reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("interrupted: stopping")
    finally:
        save(model, checkpoints)
        # not venv.close(): after an interrupt mid-step it waits, forever, for replies already taken. The
        # env processes hold nothing worth saving
        for process in venv.venv.processes:
            process.terminate()


if __name__ == "__main__":
    main()
