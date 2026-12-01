"""
Snapshot: one stuck moment of a two-arm Push-T run, saved to disk. The RL environment starts its
episodes from these.

  state             the two-arm sim's full integration state (mujoco.mj_getState, mjSTATE_INTEGRATION):
                    time, both arms, both Ts, the obstacle's mocap pose, ctrl. The obstacle's sweep is a
                    function of time alone, so restoring the time puts it back on its sweep too
  per arm           its probe; where each phase sends it -- the hover point (reach), the pre-push spot
                    (descend), the policy's chunk (push) -- and its last probe target; its planned reach path;
                    the policy's observation history; goal coverage. In meta: its phase, and the trigger's
                    reasons and signals
  meta              seed, zigzag, obstacle on/off and where it froze (None while it moves)
"""
import json
from dataclasses import dataclass

import mujoco
import numpy as np

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
MAX_CHUNK = 16  # actions kept of each arm's chunk: Push-T's horizon, more than it ever has queued


@dataclass
class Snapshot:
    state: np.ndarray             # mj_getState(STATE_SPEC) of the two-arm sim
    probe: np.ndarray             # (2, 3) m, world frame
    target: np.ndarray            # (2, 3) m, world frame: the last probe target each arm headed for; nan: none yet
    hover_point: np.ndarray       # (2, 3) m: where reach takes the probe, above the pre-push spot
    push_start_point: np.ndarray  # (2, 3) m: the pre-push spot at push height, where descend takes it
    chunk: np.ndarray             # (2, MAX_CHUNK, 2) Push-T px: the policy's current action, then the ones still
                                  # queued; nan past the end
    paths: list                   # each arm's planned reach path, (N, n_dof) rad; (0, n_dof) if it had none
    obs_history: np.ndarray       # (2, n_obs_steps, 20) Push-T px, the policy's last observations; nan: none yet
    coverage: np.ndarray          # (2,) fraction of each goal the T covers
    meta: dict

    @classmethod
    def capture(cls, sim, triggers):
        """sim (rollout.DualPushT) as it is now, synced; triggers: each arm's StuckTrigger."""
        arms = sim.arms
        state = np.empty(mujoco.mj_stateSize(sim.model, STATE_SPEC))
        mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)
        n_obs = arms[0].policy.policy.n_obs_steps
        history = np.full((len(arms), n_obs, 20), np.nan, dtype=np.float32)
        chunk = np.full((len(arms), MAX_CHUNK, 2), np.nan)
        for k, push_arm in enumerate(arms):
            policy = push_arm.policy
            if policy.history:
                history[k] = np.stack(policy.history)
            actions = ([] if policy.target is None else [policy.target]) + list(policy.queue)
            if actions:
                chunk[k, :len(actions)] = np.stack(actions)[:MAX_CHUNK]
        no_target = np.full(3, np.nan)
        return cls(
            state=state,
            probe=np.stack([push_arm.arm.probe_pos() for push_arm in arms]),
            target=np.stack([no_target if push_arm.last_target is None else push_arm.last_target
                             for push_arm in arms]),
            hover_point=np.stack([push_arm.hover_point for push_arm in arms]),
            push_start_point=np.stack([push_arm.push_start_point for push_arm in arms]),
            chunk=chunk,
            paths=[np.empty((0, push_arm.arm.nu)) if push_arm.field is None else push_arm.field.path.copy()
                   for push_arm in arms],
            obs_history=history,
            coverage=np.array([push_arm.frame.coverage(push_arm.arm.data) for push_arm in arms]),
            meta={
                "seed": sim.seed, "zigzag": sim.zigzag, "time": sim.time,
                "obstacle": sim.obstacle is not None,
                "obstacle_frozen_at": None if sim.obstacle is None else sim.obstacle.frozen_at,
                "arms": [{"name": push_arm.name, "phase": push_arm.phase, "reasons": sorted(trigger.reasons),
                          "signals": trigger.signals} for push_arm, trigger in zip(arms, triggers)],
            },
        )

    def save(self, path):
        np.savez_compressed(path, state=self.state, probe=self.probe, target=self.target,
                            hover_point=self.hover_point, push_start_point=self.push_start_point, chunk=self.chunk,
                            obs_history=self.obs_history, coverage=self.coverage, meta=json.dumps(self.meta),
                            **{f"path{k}": path for k, path in enumerate(self.paths)})

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(state=f["state"], probe=f["probe"], target=f["target"], hover_point=f["hover_point"],
                       push_start_point=f["push_start_point"], chunk=f["chunk"],
                       paths=[f[f"path{k}"] for k in range(len(f["probe"]))], obs_history=f["obs_history"],
                       coverage=f["coverage"], meta=json.loads(str(f["meta"])))

    def restore(self, model, data):
        """Puts the two-arm sim (model, data) back in this moment."""
        mujoco.mj_setState(model, data, self.state, STATE_SPEC)
        mujoco.mj_forward(model, data)
