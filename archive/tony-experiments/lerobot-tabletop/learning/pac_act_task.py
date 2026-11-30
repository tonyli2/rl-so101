"""Explicit SO-101 task adaptation of PAC-ACT's one-time milestone rewards.

These rewards are not published SO-101 hyperparameters. The original placement
gate, collision checker, scene, and control dynamics remain in shared code.
"""

import numpy as np
from env import BOX_INNER_HALF

from learning.act_ppo_task import ChunkEnv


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
        local = (world.data.geom_xpos[geom] - world.data.xpos[world.box_body]) @ rotation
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


class PaperChunkEnv(ChunkEnv):
    """Raw Gaussian servo commands executed sequentially at 30 Hz."""

    def __init__(self, scene, bundle, *, horizon=8, visual=True, jerk_weight=0.0):
        super().__init__(
            scene,
            bundle,
            np.zeros(6),
            np.ones(6),
            horizon=horizon,
            gamma=0.99,
            visual=visual,
            shaping=False,
            smoothness_weight=0.1,
            jerk_weight=jerk_weight,
        )
        w = self.world
        span = w.hi[5] - w.lo[5]
        self.action_mean = np.array([0.0] * 5 + [-w.lo[5] * 100 / span])
        self.action_std = np.array([180 / np.pi] * 5 + [100 / span])
        self.events = PlacementMilestones()
        self._scene_step = scene.step
        scene.step = self._step_with_milestones

    def _step_with_milestones(self, target):
        result = self._scene_step(target)
        w = self.world
        invalid = self.contact is not None or w.data.xpos[w.cube_bodies[0], 2] < -0.03
        reward = self.events.score_state(
            w,
            self.reward_model,
            success=bool(result[-1]["is_success"]),
            invalid=bool(invalid),
        )
        for key, value in reward.items():
            self._reward_terms[key] += value
        return result

    def reset(self, *, seed=None, options=None):
        self.events.reset()
        return super().reset(seed=seed, options=options)

    def step(self, action):
        self._reward_terms = dict(
            task_reward=0.0, milestone_reward=0.0, time_penalty=0.0
        )
        obs, _, terminated, truncated, info = super().step(action)
        terms = self._reward_terms
        progress = terms["milestone_reward"] - terms["time_penalty"]
        info.update(
            terms,
            shaping_reward=progress,
            achieved_milestones=sorted(self.events.achieved),
        )
        reward = (
            terms["task_reward"]
            + progress
            - info["smoothness_penalty"]
            - info["jerk_penalty"]
        )
        return obs, float(reward), terminated, truncated, info

    def close(self):
        self.scene.step = self._scene_step
        self.scene.physics_step_callback = None
        super().close()
