"""
Headless two-arm Push-T: lira/dual_pusht_sim.py's tick loop without the viewer, for collecting stuck
states and, later, as the RL environment's sim. LiRA itself stays untouched: this imports it from ../lira.

What differs from dual_pusht_sim.py:
  - no viewer: step() runs one control tick (CONTROL_EVERY physics steps) as fast as the CPU allows
  - synchronous policy: the sim waits for each inference instead of running on while it thinks, so a
    seed replays the same run (dual_pusht_sim.py's timing depends on the wall clock)
  - both arms share one loaded policy -- safe once inference is synchronous -- which halves GPU memory
  - each arm keeps its last probe target, u_des and u (what the CBF let through): what the trigger reads
  - restore(snapshot) puts the sim back in a saved stuck moment, and step(drive) lets something else
    (the RL policy) drive an arm while its Push-T keeps running alongside, unsent
  - posture_gain > 0: Push-T's probe DS gets posture_pull toward its planned reach end. The DS alone takes
    the smallest joint step each tick, so the posture drifts as it pushes -- the iiwa14 into its J2 limit
"""
import pathlib
import sys
from concurrent.futures import Future

LIRA_DIR = pathlib.Path(__file__).resolve().parents[1] / "lira"
sys.path.insert(0, str(LIRA_DIR))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import make_planner  # noqa: E402
from core.geometry import concatenate  # noqa: E402
from dual_pusht_sim import ARMS, CBF, DDIM_STEPS, PREPUSH_CLEARANCE, ZIGZAG_ARMS, PushTArm  # noqa: E402
from mj.dual import CONTROL_EVERY, make_monitors, make_obstacle  # noqa: E402
from mj.model import load_dual_model  # noqa: E402
from core.ds import clip_norm  # noqa: E402
from mj.mj_interface import site_jacobian  # noqa: E402
from mj.monitor import closest_distance  # noqa: E402
from mj.tasks import IK_DAMPING, probe_ds  # noqa: E402
from pusht.policy import DEVICE, REFERENCE_CHECKPOINT, ChunkedPolicy, load_policy  # noqa: E402
from pusht.task import (POLICY_DT, PREFETCH_ACTIONS, PROBE_GAIN, PROBE_MAX_SPEED, SUCCESS_COVERAGE,  # noqa: E402
                        TASK_METRIC_REG, lift_point)

__all__ = ["DEVICE", "DDIM_STEPS", "POSTURE_GAIN", "REFERENCE_CHECKPOINT", "DualPushT", "load_shared_policy",
           "posture_pull", "task_jacobian"]

POSTURE_GAIN = 0.5          # 1/s: the posture pull, rad/s per rad off q_ref (in the probe task's null space)
POSTURE_MAX_SPEED = 0.5     # rad/s: its cap


def task_jacobian(arm):
    """probe_ds's task Jacobian (5 × n): probe position and the rod's tilt, the arm's model synced."""
    J = site_jacobian(arm.model, arm.data, "probe")
    axis = arm.data.site("probe").xmat.reshape(3, 3)[:, 2]
    tilt_basis = np.linalg.svd(axis[None, :])[2][1:]
    return np.vstack([J[:3], tilt_basis @ J[3:]])


def posture_pull(arm, q_ref, gain):
    """Joint velocity toward q_ref that moves neither the probe nor the rod's tilt, capped at
    POSTURE_MAX_SPEED: (I − J⁺J) · gain · (q_ref − q), J⁺ the exact pseudoinverse, so J · pull = 0.
    iiwa14: 2 such directions; ur5e: 1, the spin about the rod."""
    J = task_jacobian(arm)
    null = np.eye(arm.nu) - np.linalg.pinv(J) @ J
    return clip_norm(null @ (gain * (np.asarray(q_ref) - arm.q)), POSTURE_MAX_SPEED)


def load_shared_policy(checkpoint=REFERENCE_CHECKPOINT, device=DEVICE, ddim_steps=DDIM_STEPS):
    """The diffusion policy both arms share. ddim_steps 0 or None: the checkpoint's DDPM."""
    torch.backends.cudnn.deterministic = True  # same seed, same chunks
    return load_policy(checkpoint, device, ddim_steps or None)


class _InlineExecutor:
    """Runs each job right away, on submit: the sim waits for the policy."""

    def submit(self, fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future


class SyncChunkedPolicy(ChunkedPolicy):
    """ChunkedPolicy with inference inline. A chunk is still picked up one period after its observation
    -- as on the real robot when inference takes under 0.1 s -- just the same way every run."""

    def __init__(self, policy, device):
        super().__init__(policy, device, period=POLICY_DT, prefetch=PREFETCH_ACTIONS)
        self._executor.shutdown()
        self._executor = _InlineExecutor()


class RecordingPushTArm(PushTArm):
    """dual_pusht_sim.PushTArm that keeps its last command: what the nominal controller asked for (u_des:
    the path field's in reach, the probe DS's after) and what the CBF let through (u); and the probe
    target, once there is one (None while reaching). posture_gain: the posture pull on its probe DS."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_target = self.last_u_des = self.last_u = None
        self.posture_gain = 0.0

    def control(self, now, caps, obstacle=None, others=None, boxes=()):
        reaching = self.phase == "reach"
        if reaching:  # PushTTask.control filters the field's u_des inline: evaluate it here as well
            self.last_u_des = self.field(self.arm.q)
        u = super().control(now, caps, obstacle, others, boxes)
        if reaching:
            self.last_u = u
        return u

    def _probe_cmd(self, target, touch_block, caps, others, boxes, obstacle):
        arm = self.arm
        u_des, metric = probe_ds(arm, target, PROBE_GAIN, PROBE_MAX_SPEED, arm.robot.k_o, IK_DAMPING, TASK_METRIC_REG)
        if self.posture_gain > 0 and self.path_end is not None:
            u_des = u_des + posture_pull(arm, self.path_end, self.posture_gain)
        u = self.safety.filter(u_des, caps=caps, others=others, boxes=boxes, obstacle=obstacle, metric=metric,
                               touch_block=touch_block)
        self.last_target, self.last_u_des, self.last_u = np.array(target), u_des, u
        return u


class DualPushT:
    """Both arms playing Push-T, headless. Built like dual_pusht_sim.main: plans both reaches up front.

    policy: the loaded diffusion policy (load_shared_policy), shared by both arms.
    zigzag: each arm plays the other's board. obstacle: False leaves it parked off the table.
    plan: False skips planning, for a sim that restore() will set up instead.
    posture_gain: Push-T's posture pull (RecordingPushTArm); 0, as LiRA's own Push-T. Settable later per arm.
    push_from_stem: each arm starts pushing just past the end of its T's stem (past_stem), hovering straight
    above it first -- not behind the T, hovering over its centre of mass, where the two reaches get in each
    other's way."""

    def __init__(self, policy, seed, zigzag=False, obstacle=True, planner="sqp", device=DEVICE, plan=True,
                 posture_gain=0.0, push_from_stem=False):
        torch.manual_seed(seed)
        self.seed, self.zigzag = seed, zigzag
        prefixes = tuple(prefix for prefix, *_ in ARMS)
        self.model = load_dual_model(prefixes=prefixes, joint_vel_max=CBF.joint_vel_max)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.arms = [RecordingPushTArm(self.model, *spec, SyncChunkedPolicy(policy, device))
                     for spec in (ZIGZAG_ARMS if zigzag else ARMS)]
        for push_arm in self.arms:
            push_arm.posture_gain = posture_gain
        if plan:
            if push_from_stem:  # read once, by plan(); hover_spot None: hover straight above the pre-push spot
                for push_arm in self.arms:
                    push_arm.prepush_spot = lambda data, xy=self.past_stem(push_arm): xy.copy()
                    push_arm.hover_spot = None
            path_planner = make_planner(planner, CBF.margin)
            for k, push_arm in enumerate(self.arms):
                push_arm.dual.sync(self.data)
                push_arm.plan(path_planner, np.random.default_rng([seed, k]), boxes=push_arm.dual.other_boxes)
        self.arm_monitor, self.obstacle_monitor = make_monitors(self.model, prefixes)
        self.obstacle = make_obstacle(self.model) if obstacle else None

    def past_stem(self, push_arm):
        """Table xy PREPUSH_CLEARANCE past the end of the arm's T's stem (its lower part), on the stem's line,
        where the T is now. scene_dual.xml: the stem box (t_stem_a/b) runs along its own y, away from the bar."""
        stem = push_arm.dual.target_block.replace("block", "stem")
        g = self.model.geom(stem).id
        axis = self.data.geom_xmat[g].reshape(3, 3)[:2, 1]
        return self.data.geom_xpos[g][:2] + (self.model.geom_size[g][1] + PREPUSH_CLEARANCE) * axis

    def restore(self, snapshot):
        """Puts the sim back in a snapshot.Snapshot's moment, taken from a sim built the same way (zigzag,
        obstacle): the physics exactly, each arm's Push-T as closely as the snapshot has it. Not saved, so
        reset: a chunk still being inferred (the next 10 Hz tick infers again if the queue is short), when
        pushing started (now, so PUSH_TIME_LIMIT is 300 s away), and the contact monitors."""
        snapshot.restore(self.model, self.data)
        meta = snapshot.meta
        if self.obstacle is not None:
            self.obstacle.frozen_at = meta["obstacle_frozen_at"]
        self.sync()
        for k, (push_arm, arm_meta) in enumerate(zip(self.arms, meta["arms"])):
            path = snapshot.paths[k]
            push_arm.phase = arm_meta["phase"]
            push_arm.field, push_arm.path_end = ((push_arm.arm.path_field(path), path[-1]) if len(path)
                                                 else (None, None))
            push_arm.hover_point = snapshot.hover_point[k].copy()
            push_arm.push_start_point = snapshot.push_start_point[k].copy()
            push_arm.push_start = push_arm.next_policy_time = self.data.time
            push_arm.succeeded = push_arm.finished and snapshot.coverage[k] >= SUCCESS_COVERAGE
            push_arm.lift_to = lift_point(push_arm.arm) if push_arm.phase == "lift" else None
            target = snapshot.target[k]
            push_arm.last_target = None if np.isnan(target).any() else target.copy()
            push_arm.last_u_des = push_arm.last_u = None
            policy = push_arm.policy
            history = snapshot.obs_history[k]
            policy.history = [] if np.isnan(history).any() else list(history)
            chunk = snapshot.chunk[k]
            actions = list(chunk[~np.isnan(chunk[:, 0])])
            policy.target, policy.queue, policy._pending = (actions[0] if actions else None), actions[1:], None
        self.arm_monitor, self.obstacle_monitor = make_monitors(self.model, tuple(prefix for prefix, *_ in ARMS))

    @property
    def time(self):
        return self.data.time

    @property
    def finished(self):
        """Both arms are done pushing: success or the time limit."""
        return all(push_arm.finished for push_arm in self.arms)

    def sync(self):
        """Each arm's own model to the two-arm sim's state, so its probe, Jacobians and coverage are current."""
        for push_arm in self.arms:
            push_arm.dual.sync(self.data)

    def obstacle_clearances(self):
        """m from each arm (rod included) to the obstacle, as the CBF sees them now; inf without one. Call
        after sync()."""
        if self.obstacle is None:
            return [np.inf] * len(self.arms)
        obstacle = self.obstacle.update(self.data)
        return [float(closest_distance(push_arm.arm.geometry.world(push_arm.arm.data).env, obstacle))
                for push_arm in self.arms]

    def step(self, drive=(None, None)):
        """One control tick: both arms' commands through their CBFs, then CONTROL_EVERY physics steps.
        drive: per arm, None (its Push-T drives it) or fn(push_arm, caps, obstacle, others, boxes) -> u,
        which drives it instead. Its Push-T still runs alongside -- phases, policy, its command through
        the CBF (last_u_des, last_u) -- it just isn't sent."""
        model, data = self.model, self.data
        obstacle_now = self.obstacle.update(data) if self.obstacle is not None else None
        self.sync()
        caps = [push_arm.arm.geometry.world(push_arm.arm.data) for push_arm in self.arms]
        for push_arm, own, other, fn in zip(self.arms, caps, caps[::-1], drive):
            boxes = push_arm.dual.other_boxes
            u = push_arm.control(data.time, own, obstacle_now, others=other.env, boxes=boxes)
            if fn is not None:
                u = fn(push_arm, own, obstacle_now, other.env, boxes)
            data.ctrl[push_arm.dual.ctrl_idx] = u
        self.arm_monitor.update(data, caps[0].env, caps[1].env)
        if obstacle_now is not None:
            self.obstacle_monitor.update(data, concatenate([caps[0].env, caps[1].env]), obstacle_now)
            if self.finished:
                self.obstacle.freeze(data)  # both tasks over: the obstacle stops where it is
        for _ in range(CONTROL_EVERY):
            if self.obstacle is not None:
                self.obstacle.update(data)
            mujoco.mj_step(model, data)
