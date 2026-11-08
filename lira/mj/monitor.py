"""ContactMonitor: how close two sets of bodies come during a run -- the proof the CBF keeps them apart,
not just luck. One arm against the obstacle, two arms against each other, both against the obstacle."""
import numpy as np

from core.geometry import every_pair


class ContactMonitor:
    """The closest two sides' capsules come, and on how many ticks MuJoCo has their bodies in contact.

    bodies_a, bodies_b: the two sides' body ids in `model`, the model whose contacts update() reads.
    distance_every: updates between distance computations -- the distance only feeds the printout, so it
    may miss the closest moment by a few mm; contacts are checked on every update."""

    def __init__(self, model, bodies_a, bodies_b, distance_every=10):
        self.body_of_geom = model.geom_bodyid
        self.bodies_a = set(bodies_a)
        self.bodies_b = set(bodies_b)
        self.distance_every = distance_every
        self.updates = 0
        self.clearance = np.inf      # m, at the last distance computation
        self.min_clearance = np.inf  # m, over the whole run
        self.contact_ticks = 0

    def update(self, data, caps_a, caps_b):
        """Records this tick: how close the world-frame capsule sets caps_a and caps_b are, and whether
        the two sides touch. Returns True on the first tick they do."""
        if self.updates % self.distance_every == 0:
            self.clearance = closest_distance(caps_a, caps_b)
            self.min_clearance = min(self.min_clearance, self.clearance)
        self.updates += 1
        touching = any(self._between_sides(contact) for contact in data.contact[:data.ncon])
        first_touch = touching and self.contact_ticks == 0
        self.contact_ticks += touching
        return first_touch

    def _between_sides(self, contact):
        bodies = {self.body_of_geom[contact.geom1], self.body_of_geom[contact.geom2]}
        return bool(bodies & self.bodies_a) and bool(bodies & self.bodies_b)

    def summary(self, so_far=False):
        closest = f"closest {self.min_clearance * 100:.1f} cm"
        if so_far:
            closest += " so far"
        return f"{closest}, {self.contact_ticks} contact ticks"


def closest_distance(caps_a, caps_b):
    """The smallest distance (m) between any capsule of caps_a and any of caps_b."""
    _, _, distances, _, _ = every_pair(caps_a, caps_b)
    return distances.min()
