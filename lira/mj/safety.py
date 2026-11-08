"""The safety filter between every nominal command and the motors: gathers the arm's clearance constraints
(self-collision, table, the T and any other boxes, a moving obstacle, another arm) at the live state and
runs the CBF-QP on them."""
from dataclasses import dataclass, replace

from core.cbf import cbf_qp
from core.geometry import box_constraints, other_arm_constraints, clearance_constraints, obstacle_constraints
from mj.mj_interface import point_jacobian, site_jacobian


@dataclass(frozen=True)
class CBFConfig:
    alpha: float = 5.0           # class-K gain: higher = closer/faster approach allowed before braking
    margin: float = 0.03         # m: clearance held beyond the capsules' actual surfaces
    table_margin: float = 0.005  # m: much tighter -- several links rest just mm above the table by design
    # m past its margin: farther hazards get no constraint (no Jacobian, smaller QP). One that far could only
    # bind if closing faster than alpha * activation (0.75 m/s) -- raise it if links move faster
    activation: float = 0.15
    joint_vel_max: float = 10.0  # rad/s: box constraint on the solution (and the servos' ctrlrange)


class SafetyFilter:
    def __init__(self, arm, cfg=CBFConfig()):
        self.arm = arm
        self.cfg = cfg

    def _jacobian(self, body_id, point):
        return point_jacobian(self.arm.model, self.arm.data, body_id, point)

    def filter(self, u_des, caps=None, obstacle=None, others=None, boxes=(), metric=None, touch_block=False):
        """The safe joint velocity closest to u_des (see core.cbf.cbf_qp; metric: what "closest" means).
        caps: this tick's RobotGeometry.world(data), if the caller already has it.
        obstacle: MovingObstacle.update's capsule this tick, or None. The whole arm, rod included,
          stays clear of it.
        others: capsules of something else that moves, where they are now -- another arm's links
          (its RobotGeometry.world(data).env). This arm keeps its share of each clearance
          (see core.geometry.other_arm_constraints); the other arm, filtered the same way, keeps the rest.
        boxes: more boxes to keep clear of besides the T, where they are now -- e.g. another arm's T.
          Every link stays clear of them, the rod too, even with touch_block.
        touch_block: let the rod touch the T, but only as much as u_des asks for (that's the pushing, see
          _task_contact_constraints); every other link stays fully guarded."""
        arm, cfg = self.arm, self.cfg
        if caps is None:
            caps = arm.geometry.world(arm.data)
        object_boxes = arm.env.update(arm.data)
        jacobians = self._jacobian
        env = caps.env
        is_rod = env.name == "pusher"
        guarded = caps
        if touch_block:  # the rod's constraints against the T come from _task_contact_constraints instead
            guarded = replace(caps, env=replace(env, guard_objects=env.guard_objects & ~is_rod))
        constraints = clearance_constraints(
            arm.flange_pose()[0], site_jacobian(arm.model, arm.data)[:3], guarded, object_boxes + list(boxes),
            arm.env.table_height, jacobians, margin=cfg.margin, table_margin=cfg.table_margin,
            activation=cfg.activation,
        )
        if touch_block:
            constraints += self._task_contact_constraints(env[is_rod], object_boxes, u_des, jacobians)
            constraints += self._rod_constraints(env[is_rod], boxes, jacobians)  # the rod pushes its own T only
        if obstacle is not None:
            constraints += self._obstacle_constraints(env, obstacle, jacobians)
        if others is not None:
            constraints += other_arm_constraints(env, others, jacobians, margin=cfg.margin, activation=cfg.activation)
        return cbf_qp(u_des, constraints, alpha=cfg.alpha, u_max=cfg.joint_vel_max, metric=metric)

    def _task_contact_constraints(self, rod, object_boxes, u_des, jacobians):
        """The rod against the T, when the task means to push it: the filter may not bring the rod
        closer to the T than u_des itself would. Each constraint asks
            grad . u >= min(grad . u_des, -alpha * h)
        -- the usual CBF bound, or the task's own approach rate if that's faster. So pushing works
        (the task's approach is always allowed), but dodging something else can only move the rod
        along or away from the T, never into it. As cbf_qp's grad . u >= -alpha * h', that's
        h' = max(h, -grad . u_des / alpha)."""
        rod_constraints = self._rod_constraints(rod, object_boxes, jacobians)
        return [(max(h, -(grad @ u_des) / self.cfg.alpha), grad) for h, grad in rod_constraints]

    def _rod_constraints(self, rod, boxes, jacobians):
        """The plain clearance constraints of the rod against boxes."""
        return box_constraints(rod, boxes, jacobians, margin=self.cfg.margin, activation=self.cfg.activation)

    def _obstacle_constraints(self, env_capsules, obstacle, jacobians):
        """Constraints keeping every robot capsule clear of the moving obstacle. Its own motion changes the
        clearance too: grad . u + h_dot_obstacle >= -alpha * h, which is cbf_qp's grad . u >= -alpha * h'
        with h' = h + h_dot_obstacle / alpha."""
        cfg = self.cfg
        return [(h + h_dot_obstacle / cfg.alpha, grad) for h, grad, h_dot_obstacle in obstacle_constraints(
            env_capsules, obstacle, jacobians, margin=cfg.margin, activation=cfg.activation, alpha=cfg.alpha)]

