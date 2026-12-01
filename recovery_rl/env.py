"""
RecoveryEnv: the RL policy's episodes. Each starts from a saved stuck moment (snapshot.py) and the policy
drives both probes until Push-T can take over again.

  reset    a seed at random, then one of its snapshots: a few seeds hold most snapshots, so picking
           seeds first keeps them from dominating. Every arm still at work starts out RL-driven
  step     action (2, 3) in [-1, 1]: per arm, where its probe heads for the next 0.1 s --
               target = probe + MAX_OFFSET · action      (z kept in PROBE_Z)
           through LiRA's probe DS and the CBF, so safety stays with the CBF. Plus a posture pull, in the
           probe task's null space -- joint motion that moves neither the probe nor the rod's tilt:
               u_des += (I − J⁺J) · posture_gain · (q_ref − q)      q_ref: Push-T's planned reach end
           The DS alone takes the smallest joint step each time, so the posture drifts, folding the arm
           (iiwa14: 2 such directions; ur5e: 1, the spin about the rod). Push-T's own command gets the same
           pull (rollout.RecordingPushTArm), so the arm it hands back to holds its posture too. Push-T keeps running
           alongside (rollout.DualPushT.step's drive): its policy keeps inferring, its phases keep
           advancing, and its own command goes through the CBF too, just unsent
  handback an arm goes back to Push-T once, for HANDBACK_STEPS checks in a row (or once its push is over),
           the CBF would leave Push-T's own command nearly as is -- and, pushing, the probe is near the T:
               ‖u − u_des‖ / ‖u_des‖ < HANDBACK_INTERVENTION
               d_T < near_t                                       push only
           Push-T's command: the path field in reach, the DS to the pre-push spot in descend, the DS to
           the policy's current target in push. The diffusion policy only saw the probe near the T (in
           its demos, 95% of frames within 0.18 m, 99% within 0.28 m): handed back farther, it's guessing.
           Reach and descend follow a planned path and a DS, which work from anywhere
  probation a clear command isn't a free arm, so from handback on, the arm's StuckTrigger watches it
           as in collect.py; if it fires, the arm goes back to the RL policy. Recovered: every arm
           on Push-T, PROBATION since the last handback, none stuck again. Once no arm is RL-driven,
           step() runs Push-T on its own until one of the two, so no step is spent on an ignored action
  reward   −STEP_COST every step; +SUCCESS_REWARD on recovery (the episode ends); −TIMEOUT_PENALTY
           after EPISODE_TIME of RL-driven steps without it (the episode is cut off). And per RL-driven
           arm, after each step:
               −singularity_cost · max(0, 1 − σ_min / SINGULAR_BELOW)
               −joint_limit_cost · max(0, 1 − margin / JOINT_MARGIN)
               −distance_cost · max(0, min(d_T, MAX_T_DISTANCE) − near_t)    push only
           σ_min: the smallest singular value of probe_ds's task Jacobian (probe position + rod tilt);
           near 0 its damped IK stalls. margin: rad from the joint nearest its limit to that limit --
           nothing else keeps the joints off their limits (the CBF caps joint speed only, the probe DS
           ignores them; only IK and the reach planner respect them), so an arm driven into one just
           stops at MuJoCo's hard stop, and reads as stuck. d_T: m from the probe to its T's centre, horizontally -- lifting
           the probe over the other arm costs nothing extra. Free within near_t, where handback needs it
           anyway: only wandering off costs, and it pulls the probe back toward where handback can happen

The API is Gymnasium's (reset -> obs, info; step -> obs, reward, terminated, truncated, info), without
importing it yet.
"""
import collections
import pathlib

import numpy as np
import torch

from rollout import DEVICE, POSTURE_GAIN, DualPushT, posture_pull, task_jacobian
from snapshot import Snapshot

# importing rollout put ../lira on the path
from mj.monitor import closest_distance
from mj.tasks import IK_DAMPING, probe_ds
from pusht.task import PROBE_GAIN, PROBE_MAX_SPEED, PUSH_HEIGHT, TASK_METRIC_REG
from trigger import TRIGGER_DT, StuckTrigger, _intervention

RL_DT = TRIGGER_DT          # s per step: Push-T's 10 Hz, and the trigger's
EPISODE_TIME = 5.0          # s of RL-driven steps: the time on Push-T alone doesn't count
PROBATION = 3.0             # s every arm must stay on Push-T, unstuck, to count as recovered
MAX_OFFSET = 0.05           # m: the probe target's farthest from the probe; the DS caps the speed at 0.3 m/s anyway
PROBE_Z = (PUSH_HEIGHT, 0.40)  # m: the probe target's height range
HANDBACK_INTERVENTION = 0.2
HANDBACK_STEPS = 3          # checks in a row, 0.1 s apart
NEAR_T = 0.35               # m from the T, horizontally: pushing, handback needs the probe within it
STEP_COST = 0.01
SUCCESS_REWARD = 1.0
TIMEOUT_PENALTY = 1.0
SINGULAR_BELOW = 0.08       # σ_min counted as near-singular below this: Push-T's own arms stay above ~0.06,
                            # the first PPO policy took wrists down to 0
SINGULARITY_COST = 0.05     # per RL-driven arm and step at σ_min = 0, falling linearly to 0 at SINGULAR_BELOW
JOINT_MARGIN = 0.2          # rad from a joint limit where the joint-limit cost starts
JOINT_LIMIT_COST = 0.05     # per RL-driven arm and step at a limit, falling linearly to 0 at JOINT_MARGIN
DISTANCE_COST = 0.2         # per pushing RL-driven arm and step, per m past near_t: 0.05 at 0.6 m, 5× the step cost
MAX_T_DISTANCE = 1.0        # m: d_T's cap, should the T leave the table
PHASES = ("reach", "descend", "push")  # anything else (lift, hover) counts as done


class RecoveryEnv:
    """snapshot_dirs: a folder of snapshots, or a list of them -- e.g. sort_snapshots.py's hard/, or both
    its hard/ and easy/; none, if every reset names its snapshot. A reset picks a seed, then one of its
    snapshots. weights: snapshot_dirs is then a list of groups, each a folder or a list of folders, and a
    reset first picks a group with these odds -- so a small group isn't drowned out by a big one sharing its
    seeds. policy: the loaded diffusion policy
    (rollout.load_shared_policy), for Push-T running alongside. singularity_cost, joint_limit_cost,
    distance_cost: the reward's shaping terms; near_t: the handback's distance check, and the distance
    cost's free zone; posture_gain: the driver's posture pull. 0 turns any of them off."""

    def __init__(self, snapshot_dirs, policy, seed=None, device=DEVICE, singularity_cost=SINGULARITY_COST,
                 joint_limit_cost=JOINT_LIMIT_COST, distance_cost=DISTANCE_COST, near_t=NEAR_T,
                 posture_gain=POSTURE_GAIN, weights=None):
        self.singularity_cost, self.joint_limit_cost = singularity_cost, joint_limit_cost
        self.distance_cost, self.near_t, self.posture_gain = distance_cost, near_t, posture_gain
        groups = [snapshot_dirs] if weights is None else list(snapshot_dirs)
        if weights is not None and len(weights) != len(groups):
            raise ValueError(f"{len(weights)} weights for {len(groups)} groups of snapshots")
        self.groups = [_by_seed(group) for group in groups]  # each: seed -> its snapshot paths
        self.weights = None if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)
        self.policy, self.device = policy, device
        self.rng = np.random.default_rng(seed)
        self.sim = None
        self.snapshot_path = None
        self.on_tick = None  # called after every control tick, e.g. to record video
        self.targets = np.full((2, 3), np.nan)  # the RL policy's probe targets this step

    @property
    def action_shape(self):
        return (2, 3)

    def reset(self, seed=None, snapshot=None):
        """snapshot: a path to start from instead of a random one."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if snapshot is None:
            group = self.groups[0] if self.weights is None else self.groups[self.rng.choice(len(self.groups),
                                                                                             p=self.weights)]
            if not group:
                raise ValueError("no snapshots to pick from: name one")
            seeds = sorted(group)
            run = seeds[self.rng.integers(len(seeds))]
            snapshot = group[run][self.rng.integers(len(group[run]))]
        self.snapshot_path = pathlib.Path(snapshot)
        snap = Snapshot.load(snapshot)
        meta = snap.meta
        if self.sim is None or self.sim.zigzag != meta["zigzag"] or (self.sim.obstacle is not None) != meta["obstacle"]:
            self.sim = DualPushT(self.policy, 0, zigzag=meta["zigzag"], obstacle=meta["obstacle"], device=self.device,
                                 plan=False)
        torch.manual_seed(int(self.rng.integers(2 ** 31)))  # the diffusion noise
        self.sim.restore(snap)
        sim = self.sim
        for push_arm in sim.arms:
            push_arm.posture_gain = self.posture_gain
        self.driven = [push_arm.phase in PHASES for push_arm in sim.arms]
        self.clear_steps = [0] * len(self.driven)
        self.triggers = [StuckTrigger(push_arm) for push_arm in sim.arms]
        self.handed_at = [-np.inf] * len(self.driven)  # sim time each arm last went back to Push-T
        self.clock, self.steps = sim.time, 0  # the next RL_DT boundary; RL-driven steps so far
        self.restuck = 0      # handed-back arms that got stuck again, this episode
        self.alone = 0.0      # s Push-T ran on its own in the last step
        self.outcome = None   # "recovered" or "timeout" once the episode is over
        self.singular_steps = 0  # RL-driven arm-steps so far that ended near-singular (σ_min < SINGULAR_BELOW)
        self.limit_steps = 0     # ... that ended with a joint within JOINT_MARGIN of its limit
        self.push_steps = 0      # RL-driven arm-steps so far in push, and their d_T summed
        self.distance_sum = 0.0
        self.targets[:] = np.nan
        return self._obs(), self._info()

    def step(self, action):
        sim = self.sim
        action = np.clip(np.asarray(action, dtype=float).reshape(self.action_shape), -1.0, 1.0)
        for k, push_arm in enumerate(sim.arms):
            target = push_arm.arm.probe_pos() + MAX_OFFSET * action[k]
            target[2] = np.clip(target[2], *PROBE_Z)
            self.targets[k] = target if self.driven[k] else np.nan
        drive = [self._driver(self.targets[k]) if self.driven[k] else None for k in range(len(self.driven))]
        self.steps += 1
        self._advance(drive)
        shaping = self._shaping([fn is not None for fn in drive])
        self._watch()
        for k, push_arm in enumerate(sim.arms):  # handback
            if not self.driven[k]:
                continue
            done = push_arm.phase not in PHASES
            clear = done or self._clear(push_arm)
            self.clear_steps[k] = self.clear_steps[k] + 1 if clear else 0
            if self.clear_steps[k] >= HANDBACK_STEPS or done:
                self.driven[k], self.handed_at[k] = False, sim.time
                self.triggers[k].reset()

        self.alone, start = 0.0, sim.time  # no arm left to drive: Push-T alone, until recovered or stuck again
        while not any(self.driven) and sim.time - max(self.handed_at) < PROBATION - 1e-9:
            self._advance((None,) * len(self.driven))
            self._watch()
        self.alone = sim.time - start
        terminated = not any(self.driven)
        truncated = not terminated and self.steps * RL_DT >= EPISODE_TIME - 1e-9
        self.outcome = "recovered" if terminated else "timeout" if truncated else None
        reward = (-STEP_COST - shaping + (SUCCESS_REWARD if terminated else 0.0)
                  - (TIMEOUT_PENALTY if truncated else 0.0))
        return self._obs(), reward, terminated, truncated, self._info()

    def _clear(self, push_arm):
        """Push-T is fit to take the arm back: see handback."""
        if _intervention(push_arm.last_u_des, push_arm.last_u) >= HANDBACK_INTERVENTION:
            return False
        return push_arm.phase != "push" or self.near_t <= 0 or t_distance(push_arm.arm) < self.near_t

    def _shaping(self, driven):
        """This step's singularity and distance penalties, summed over the arms the RL policy drove."""
        penalty = 0.0
        for push_arm, is_driven in zip(self.sim.arms, driven):
            if not is_driven:
                continue
            sigma = task_sigma_min(push_arm.arm)
            self.singular_steps += sigma < SINGULAR_BELOW
            penalty += self.singularity_cost * max(0.0, 1.0 - sigma / SINGULAR_BELOW)
            margin = joint_margin(push_arm.arm)
            self.limit_steps += margin < JOINT_MARGIN
            penalty += self.joint_limit_cost * max(0.0, 1.0 - margin / JOINT_MARGIN)
            if push_arm.phase == "push":
                distance = min(t_distance(push_arm.arm), MAX_T_DISTANCE)
                self.push_steps += 1
                self.distance_sum += distance
                penalty += self.distance_cost * max(0.0, distance - self.near_t)
        return penalty

    def _advance(self, drive):
        """The sim on to the next RL_DT boundary, drive as rollout.DualPushT.step's."""
        sim = self.sim
        self.clock += RL_DT
        while sim.time < self.clock - 1e-9:
            sim.step(drive)
            if self.on_tick is not None:
                self.on_tick(self)
        sim.sync()

    def _watch(self):
        """The trigger on every arm Push-T drives: one stuck again goes back to the RL policy."""
        for k, trigger in enumerate(self.triggers):
            if not self.driven[k] and trigger.check(self.sim.time):
                self.driven[k], self.clear_steps[k] = True, 0
                self.restuck += 1

    def _driver(self, target):
        """drive for rollout.DualPushT.step: the probe DS toward target, plus the posture pull toward the
        arm's planned reach end (none without one), through the CBF -- as Push-T's own, the rod may touch
        the T only while pushing."""
        gain = self.posture_gain

        def drive(push_arm, caps, obstacle, others, boxes):
            arm = push_arm.arm
            u_des, metric = probe_ds(arm, target, PROBE_GAIN, PROBE_MAX_SPEED, arm.robot.k_o, IK_DAMPING,
                                     TASK_METRIC_REG)
            if gain > 0 and push_arm.path_end is not None:
                u_des = u_des + posture_pull(arm, push_arm.path_end, gain)
            return push_arm.safety.filter(u_des, caps=caps, others=others, boxes=boxes, obstacle=obstacle,
                                          metric=metric, touch_block=push_arm.phase == "push")
        return drive

    def nominal_target(self, push_arm):
        """Where Push-T would take the probe now (world, m)."""
        if push_arm.phase == "reach":
            return push_arm.hover_point
        if push_arm.phase in ("descend", "push"):
            return push_arm.push_start_point if push_arm.last_target is None else push_arm.last_target
        return push_arm.arm.probe_pos()

    def _obs(self):
        """Per arm: joint angles, probe, Push-T's target − probe, T pose (x, y, cos, sin), the CBF's share of
        Push-T's command, RL-driven or not, phase one-hot (reach, descend, push, done), clearance to the
        other arm and to the obstacle. Then the obstacle's centre and velocity."""
        sim = self.sim
        caps = [push_arm.arm.geometry.world(push_arm.arm.data).env for push_arm in sim.arms]
        obstacle = sim.obstacle.update(sim.data) if sim.obstacle is not None else None
        parts = []
        for k, push_arm in enumerate(sim.arms):
            arm = push_arm.arm
            probe = arm.probe_pos()
            block = arm.data.body("t_block")
            rot = block.xmat.reshape(3, 3)
            phase = np.zeros(len(PHASES) + 1)
            phase[PHASES.index(push_arm.phase) if push_arm.phase in PHASES else -1] = 1.0
            parts += [arm.q, probe, self.nominal_target(push_arm) - probe,
                      [block.xpos[0], block.xpos[1], rot[0, 0], rot[1, 0]],
                      [_intervention(push_arm.last_u_des, push_arm.last_u), float(self.driven[k])], phase,
                      [closest_distance(caps[k], caps[1 - k]),
                       closest_distance(caps[k], obstacle) if obstacle is not None else 1.0]]
        if obstacle is not None:
            parts += [0.5 * (obstacle.a[0] + obstacle.b[0]), obstacle.vel[0]]
        else:
            parts += [np.zeros(3), np.zeros(3)]
        return np.concatenate([np.asarray(p, dtype=float).ravel() for p in parts]).astype(np.float32)

    def _info(self):
        sim = self.sim
        return {"snapshot": self.snapshot_path.name, "time": sim.time, "driven": list(self.driven),
                "phases": [push_arm.phase for push_arm in sim.arms], "outcome": self.outcome,
                "push_t_alone": self.alone, "restuck": self.restuck,
                "arm_contact_ticks": sim.arm_monitor.contact_ticks,
                "singular_steps": self.singular_steps, "limit_steps": self.limit_steps,
                "t_distance": self.distance_sum / self.push_steps if self.push_steps else 0.0}


def _by_seed(folders):
    """seed -> its snapshot paths, from a folder or a list of folders."""
    if isinstance(folders, (str, pathlib.Path)):
        folders = [folders]
    by_seed = collections.defaultdict(list)
    for folder in folders:
        for path in sorted(pathlib.Path(folder).glob("seed_*.npz")):
            by_seed[int(path.stem.split("_")[1])].append(path)
    return dict(by_seed)


def task_sigma_min(arm):
    """Smallest singular value of probe_ds's task Jacobian."""
    return float(np.linalg.svd(task_jacobian(arm), compute_uv=False)[-1])


def joint_margin(arm):
    """rad from the arm's joint nearest its limit to that limit (its limited joints); inf with none."""
    model, n = arm.model, arm.nu
    lo, hi = model.jnt_range[:n].T
    margins = np.minimum(arm.q - lo, hi - arm.q)[model.jnt_limited[:n].astype(bool)]
    return float(margins.min()) if len(margins) else np.inf


def t_distance(arm):
    """m from the probe to its T's centre, horizontally."""
    return float(np.linalg.norm(arm.probe_pos()[:2] - arm.data.body("t_block").xpos[:2]))
