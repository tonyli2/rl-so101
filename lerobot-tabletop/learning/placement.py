"""Pick-and-place stage measurements and one-time milestone rewards."""

import numpy as np
from env import BOX_INNER_HALF


class PlacementReward:
    def __init__(self, world):
        self.world = world
        m = world.model
        self.cube = world.cube_bodies[0]
        self.cube_geom = int(m.body_geomadr[self.cube])
        self.fixed_geoms = {
            g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("fixed_jaw_")
        }
        self.moving_geoms = {
            g
            for g in range(m.ngeom)
            if (m.geom(g).name or "").startswith("moving_jaw_")
        }
        self.site = m.site("gripperframe").id

    def stages(self):
        w = self.world
        m, d = w.model, w.data
        cube = d.geom_xpos[self.cube_geom]
        reach = 0.1 * (1 - np.tanh(10 * np.linalg.norm(d.site_xpos[self.site] - cube)))
        touching = set()
        for contact in d.contact:
            if contact.dist > 0:
                continue
            bodies = [int(m.geom_bodyid[g]) for g in contact.geom]
            if self.cube in bodies:
                touching.update(
                    int(g) for g in contact.geom if int(m.geom_bodyid[g]) != self.cube
                )
        grasped = bool(self.fixed_geoms & touching) and bool(
            self.moving_geoms & touching
        )
        grasp = 0.35 if grasped else 0.0
        rotation = d.xmat[w.box_body].reshape(3, 3)
        local = (cube - d.xpos[w.box_body]) @ rotation
        extent = (
            np.abs(rotation.T @ d.geom_xmat[self.cube_geom].reshape(3, 3))
            @ m.geom_size[self.cube_geom]
        )
        # A cube must clear the rim, including its rotated half-height.
        clearance = 0.035 + extent[2] + 0.01
        lift = (
            grasp + (0.5 - grasp) * (1 - np.tanh(15 * max(clearance - local[2], 0)))
            if grasped
            else 0.0
        )
        hover = (
            0.5 + 0.2 * (1 - np.tanh(10 * np.linalg.norm(local[:2])))
            if grasped and local[2] >= clearance
            else 0.0
        )
        return dict(
            reach=float(reach),
            grasp=grasp,
            lift=float(lift),
            hover=float(hover),
            grasped=grasped,
        )

    def potential(self):
        stages = self.stages()
        return max(stages[k] for k in ("reach", "grasp", "lift", "hover"))


class PlacementMilestones:
    bonuses = {"grasp": 2.0, "lift": 4.0, "above_bin": 8.0}
    success_bonus = 12.0
    failure_cost = 12.0
    time_cost = 0.005

    def __init__(self):
        self.reset()

    def reset(self):
        self.achieved = set()
        self.done = False

    def tick(self, *, grasped, lifted, above_bin, success=False, invalid=False):
        if self.done:
            raise RuntimeError("Reward requested after terminal event")
        milestone = 0.0
        task = 0.0
        if invalid:
            task, self.done = -self.failure_cost, True
        else:
            for name, eligible, previous in (
                ("grasp", grasped, None),
                ("lift", lifted, "grasp"),
                ("above_bin", above_bin, "lift"),
            ):
                if (
                    eligible
                    and name not in self.achieved
                    and (previous is None or previous in self.achieved)
                ):
                    self.achieved.add(name)
                    milestone += self.bonuses[name]
            if success:
                task, self.done = self.success_bonus, True
        return dict(
            task_reward=task, milestone_reward=milestone, time_penalty=self.time_cost
        )

    def score_state(self, world, reward_model, *, success=False, invalid=False):
        stages = reward_model.stages()
        geom = reward_model.cube_geom
        rotation = world.data.xmat[world.box_body].reshape(3, 3)
        local = (
            world.data.geom_xpos[geom] - world.data.xpos[world.box_body]
        ) @ rotation
        extent = (
            np.abs(rotation.T @ world.data.geom_xmat[geom].reshape(3, 3))
            @ world.model.geom_size[geom]
        )
        return self.tick(
            grasped=stages["grasped"],
            lifted=stages["lift"] >= 0.5,
            above_bin=stages["hover"] > 0
            and bool(np.all(np.abs(local[:2]) + extent[:2] < BOX_INNER_HALF)),
            success=success,
            invalid=invalid,
        )
