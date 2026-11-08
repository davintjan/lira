# LiRA — Lightweight Reactive Arm control

Plan once offline, then react live: a collision-free joint-space path (gradient descent or SQP)
becomes a stable velocity field, and a CBF-QP filters it every tick against self-collision, the
table, objects and moving obstacles.

```
core/      the robot-agnostic math: numpy, osqp, scipy
  planner.py       what every path planner shares (cost, scoring) + plan_trajectory
  planner_gd.py    the planner as gradient descent
  planner_sqp.py   the planner as trust-region SQP
  ik.py            numerical IK: one seed, or many for every branch; joint limits
  path_field.py    planned path -> stable velocity field (energy = path left + off-path penalty)
  ds.py            reactive DS (position, orientation) and damped-least-squares IK
  cbf.py           the CBF-QP safety filter
  geometry.py      capsule/box distances, CBF clearance constraints
mj/        MuJoCo glue
  robots.py        RobotConfig + ROBOTS: everything that differs between arms
  model.py         load_model: scene xml + pusher rod + velocity servos (MjSpec edits)
  arm.py           Arm: model, live data and collision geometry for one robot
  safety.py        SafetyFilter (clearance constraints at the live state -> cbf_qp)
  monitor.py       ContactMonitor: how close two sets of bodies come, and whether they touch
  tasks.py         nominal controllers: flange pose DS, probe DS; the reach sims' hover target
  scene.py         robot/environment capsules from the model, moving obstacle
  mj_interface.py  poses, Jacobians, differential IK
  sandbox.py       KinematicsSandbox: an arm's kinematics at any q, for planning and IK
  dual.py          the two-arm scene: DualArm (one arm's own model, synced from the two-arm sim), its obstacle
  utils.py         viewer overlays (draw_capsules: what the planner and CBF see)
pusht/     Push-T glue
  frame.py         table <-> Push-T pixels, observation, coverage, pre-push spot
  policy.py        load the diffusion policy; ChunkedPolicy runs it in a background thread
  task.py          PushTTask: one arm playing Push-T (reach, descend, push, lift, hover)
scenes/    the MuJoCo world
  world.xml        table, T, goal, obstacle -- shared by every robot
  scene_<robot>.xml  one robot (vendored from mujoco_menagerie) + world.xml
  scene_dual.xml     two arms facing each other, a Push-T board each, overlapping in the middle
common.py          setup every sim shares: CLI flags, seed, planner, plan report, viewer loop
reach_sim.py       plan to the T, follow the field, dodge the obstacle
dual_reach_sim.py  two arms (scene_dual.xml), each reaching over the other's T, kept apart by the CBF
dual_pusht_sim.py  two arms, each playing Push-T with its own policy copy; --zigzag swaps the boards
pusht_sim.py       the arm plays the Push-T diffusion policy
```

(core/planner.py still gets its kinematics from MuJoCo, through mj/sandbox.py. The joint count comes
from the model, so core/ works for any arm MuJoCo can load.)

Adding a robot: put its menagerie folder in `scenes/generate_vendor_links.py`'s `ROBOTS` (and in the
submodule's sparse checkout), write `scenes/scene_<robot>.xml` like the others, and add an entry to
`mj/robots.py`'s `ROBOTS`.

## Run

From this directory (the scripts import `core.*` / `mj.*` relative to it):

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # first time only
.venv/bin/python scenes/generate_vendor_links.py                     # first time, and after updating mujoco_menagerie
.venv/bin/python reach_sim.py                                        # --robot ur5e, --seed N, --planner gd; see --help
.venv/bin/python pusht_sim.py                                        # --no-obstacle, --checkpoint PATH
.venv/bin/python dual_reach_sim.py                                   # two arms, zig zag: each reaches the other's T; --seed 1
.venv/bin/python dual_pusht_sim.py                                   # two arms, two Push-Ts; --zigzag, --no-obstacle
```

Just the scene in the viewer (from inside `scenes/`: the vendored meshes only resolve when the scene
is opened by a relative path from there):

```
cd scenes && PYGLFW_LIBRARY_VARIANT=x11 ../.venv/bin/python -m mujoco.viewer --mjcf=scene_ur5e.xml
```

`scene_dual.xml` is the two-arm scene (iiwa14 + UR5e, a Push-T board each); load its `home` key in
the viewer for the start pose.

## Why the path field's energy is "path left"

`core/path_field.py` proves convergence with one energy that every velocity must decrease:
`V(q) = min over segments k of s_k(q) + (k_tube / 2) * d_k(q)^2`, the path still to go from the closest
point plus a penalty for being off the path. Along the path, V is exactly the path left, so any plan
decreases it -- detours, S-bends, even backing away from the goal first -- where a quadratic
`(q - q*)^T P (q - q*)` only accepts paths that keep closing in on the goal. Taking the min over segments
keeps V continuous where two parts of the path pass close to each other; `k_tube` sets where V switches
from one to the other. The filter enforces `dV/dt <= -gamma(V)`, with
`gamma(V) = min_progress * tanh(epsilon * V / min_progress)`: exponential convergence near the goal, at
least `min_progress` far from it.
