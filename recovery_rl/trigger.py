"""
StuckTrigger: the hand-written rule for when an arm needs recovery, checked every TRIGGER_DT. What "stuck"
means depends on the phase, i.e. on what drives the arm (rollout.RecordingPushTArm keeps its last command):

  reach          the planned path's field. Its energy V(q) is the path still to go (core.path_field), and
                 the field alone always brings it down -- at least γ(V) = 2·tanh(V/2) rad/s with LiRA's
                 gains -- so the arm is stuck once V stops falling:
                     blocked   −dV/dt < path_slow   while V ≥ path_min                    held for blocked_hold
  descend, push  a Cartesian DS toward a probe target. The target moves (the policy's, every 0.1 s), so
                 progress is the probe's speed toward wherever the target is now:
                     blocked   ṗ_probe · (target − probe) / ‖target − probe‖ < slow
                               while ‖target − probe‖ ≥ min_gap                           held for blocked_hold
                     far       ‖target − probe‖ ≥ far                                     held for far_hold
  lift, hover    done pushing: not watched

A probe racing toward a far-off target is neither: the policy sometimes jumps its target 30+ cm, and the
probe, capped at 0.3 m/s, takes a second or so to get there.

The obstacle gets no exception: an arm it pushed back, or one stuck behind it while it's parked, can't
follow its target either, and recovery may find a way around instead of waiting for it to move on. Its
clearance is logged with the other signals, to tell those cases apart.

The CBF's share, ‖u − u_des‖ / ‖u_des‖, isn't part of the rule -- an arm can also stall against the T or
at a joint limit -- but it's logged with the rest (StuckTrigger.signals) to tell those apart and tune the
thresholds.
"""
from dataclasses import dataclass

import numpy as np

TRIGGER_DT = 0.1  # s: checked at Push-T's 10 Hz
PROBE_PHASES = ("descend", "push")


@dataclass(frozen=True)
class TriggerConfig:
    blocked_hold: float = 1.0   # s
    path_min: float = 0.05      # rad of path left: closer, the reach is as good as done
    path_slow: float = 0.02     # rad/s: γ(V) is still 0.05 rad/s at path_min, so free motion is well above this
    min_gap: float = 0.01       # m: probe this close to its target has nowhere it needs to go
    slow: float = 0.01          # m/s toward the target
    far: float = 0.05           # m from the target
    far_hold: float = 3.0       # s: at 0.3 m/s the probe crosses the whole board (0.5 m) in under 2 s


class StuckTrigger:
    """One arm's trigger: check() once per TRIGGER_DT. push_arm: a rollout.RecordingPushTArm, its model
    synced to the sim's current state."""

    def __init__(self, push_arm, cfg=TriggerConfig()):
        self.push_arm, self.cfg = push_arm, cfg
        self.reset()

    def reset(self):
        self.phase = None           # the phase the signals below belong to
        self.since = {}             # condition -> sim time it started holding
        self.prev = None            # (time, probe position or V) at the last check: for the rate of progress
        self.signals = None         # the last check's measurements
        self.reasons = frozenset()  # the conditions that have held long enough, as of the last check

    def check(self, now, obstacle_clearance=np.inf):
        """True once a condition has held long enough (and on every check after, while it still holds).
        obstacle_clearance: m from the arm to the obstacle now (rollout.DualPushT.obstacle_clearances), only
        logged."""
        push_arm = self.push_arm
        if push_arm.phase != self.phase:
            self.reset()
            self.phase = push_arm.phase
        if push_arm.phase == "reach":
            holding = self._reach(now)
        elif push_arm.phase in PROBE_PHASES and push_arm.last_target is not None:
            holding = self._probe(now)
        else:
            return False
        self.signals["intervention"] = _intervention(push_arm.last_u_des, push_arm.last_u)
        self.signals["obstacle_clearance"] = obstacle_clearance

        cfg = self.cfg
        hold_for = {"blocked": cfg.blocked_hold, "far": cfg.far_hold}
        reasons = set()
        for name, holds in holding.items():
            if not holds:
                self.since.pop(name, None)
                continue
            start = self.since.setdefault(name, now)
            if now - start >= hold_for[name]:
                reasons.add(name)
        self.reasons = frozenset(reasons)
        return bool(reasons)

    def _rate(self, now, value):
        """d(value)/dt since the last check; None on the first."""
        prev, self.prev = self.prev, (now, value)
        return None if prev is None or now <= prev[0] else (value - prev[1]) / (now - prev[0])

    def _reach(self, now):
        push_arm, cfg = self.push_arm, self.cfg
        path_left = float(push_arm.field.energy(push_arm.arm.q)[0])
        rate = self._rate(now, path_left)
        progress = np.inf if rate is None else -rate
        self.signals = {"path_left": path_left, "progress": progress}
        return {"blocked": path_left >= cfg.path_min and progress < cfg.path_slow}

    def _probe(self, now):
        push_arm, cfg = self.push_arm, self.cfg
        probe = push_arm.arm.probe_pos()
        offset = push_arm.last_target - probe
        gap = float(np.linalg.norm(offset))
        velocity = self._rate(now, probe)
        progress = np.inf if velocity is None or gap < 1e-9 else float(velocity @ offset / gap)
        self.signals = {"gap": gap, "progress": progress}
        return {"blocked": gap >= cfg.min_gap and progress < cfg.slow, "far": gap >= cfg.far}


def _intervention(u_des, u):
    """‖u − u_des‖ / ‖u_des‖: how much of the command the CBF rewrote. 0 with nothing commanded."""
    if u_des is None or u is None:
        return 0.0
    norm = np.linalg.norm(u_des)
    return float(np.linalg.norm(u - u_des) / norm) if norm > 1e-9 else 0.0
