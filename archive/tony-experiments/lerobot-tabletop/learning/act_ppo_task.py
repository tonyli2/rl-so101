"""Short joint-action chunks on the existing frozen tabletop scene.

Reward stages follow robosuite PickPlace (reach .1, grasp .35, lift .5,
hover .7). They are used as a potential, rather than paying indefinitely for
hovering. This is a deliberate adaptation, not a verbatim robosuite reward.
"""

import gymnasium as gym
import numpy as np
from recording.self_collision import RecordingCollisionChecker

from learning.residual_ppo import MinMax
from learning.residual_task import privileged_state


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


class ChunkEnv(gym.Env):
    """Raw normalized Gaussian draws are actions; clipping is inside physics.

    Only chunk-boundary images are rendered. Physics and settled-placement checks
    still run at 30 Hz; forbidden contacts are observed at every physics substep.
    """

    metadata = {}

    def __init__(
        self,
        scene,
        bundle,
        action_mean,
        action_std,
        horizon=4,
        gamma=0.999,
        visual=True,
        shaping=True,
        smoothness_weight=0.1,
        jerk_weight=0.0,
    ):
        self.scene, self.horizon, self.gamma = scene, horizon, gamma
        self.action_mean, self.action_std = (
            np.asarray(action_mean),
            np.asarray(action_std),
        )
        self.visual, self.shaping = visual, shaping
        self.smoothness_weight = float(smoothness_weight)
        if not np.isfinite(self.smoothness_weight) or self.smoothness_weight < 0:
            raise ValueError("Smoothness weight must be finite and nonnegative")
        self.jerk_weight = float(jerk_weight)
        if not np.isfinite(self.jerk_weight) or self.jerk_weight < 0:
            raise ValueError("Jerk weight must be finite and nonnegative")
        self.control_dt = 1 / scene.fps
        with np.load(bundle / "training.npz") as z:
            self.state_norm = MinMax(z["state_low"], z["state_high"])
        self.world = scene._ensure_world()
        self.checker = RecordingCollisionChecker(self.world.model)
        self.reward_model = PlacementReward(self.world)
        self.contact = None
        self.episode_steps = 0
        self.previous_control = self.world.data.ctrl[self.world.actuators].copy()
        self.previous_control_delta = np.zeros_like(self.previous_control)
        self.previous_control_second_difference = np.zeros_like(self.previous_control)
        self.render_obs = scene._obs
        # Suppress redundant within-chunk rendering, not physics/state updates.
        scene._obs = lambda world: {"agent_pos": world.joint_state()}
        maximum = np.finfo(np.float32).max
        self.action_space = gym.spaces.Box(
            -maximum, maximum, (horizon * 6,), np.float32
        )
        self.observation_space = gym.spaces.Dict(
            {
                "agent_pos": gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
                "privileged": gym.spaces.Box(-np.inf, np.inf, (40,), np.float32),
                "action_mask": gym.spaces.Box(0, 1, (horizon * 6,), np.float32),
                **{
                    k: gym.spaces.Box(0, 255, (3, 480, 640), np.uint8)
                    for k in ("overhead", "wrist")
                },
            }
        )
        self.appearance_fields = (
            "mat_rgba",
            "mat_specular",
            "mat_shininess",
            "geom_rgba",
            "light_dir",
            "light_diffuse",
            "light_specular",
        )
        self.appearance_base = {
            k: getattr(self.world.model, k).copy() for k in self.appearance_fields
        }
        self.headlight = {
            k: getattr(self.world.model.vis.headlight, k).copy()
            for k in ("diffuse", "ambient")
        }
        self.profile = None

    def _contact(self, model, data):
        if self.contact is None:
            self.contact = self.checker.check(data)

    def observation(self):
        from recording.visual_randomization import augment_image

        image_obs = self.render_obs(self.world)
        pixels = image_obs["pixels"]
        if self.profile is not None:
            pixels = {
                k: augment_image(v, self.profile, i, self.episode_steps)
                for i, (k, v) in enumerate(pixels.items())
            }
        extra = [
            self.episode_steps / self.scene._max_episode_steps,
            self.scene._settled_steps / 15,
        ]
        return {
            "agent_pos": np.asarray(image_obs["agent_pos"], np.float32),
            "privileged": np.concatenate(
                [
                    self.state_norm.normalize(privileged_state(self.world)),
                    extra,
                    self.previous_control,
                ]
            ).astype(np.float32),
            "action_mask": np.ones(self.horizon * 6, np.float32),
            **{k: np.moveaxis(v, -1, 0).copy() for k, v in pixels.items()},
        }

    def reset(self, seed=None, options=None):
        from recording.visual_randomization import apply_profile, sample_profile

        super().reset(seed=seed)
        for k, value in self.appearance_base.items():
            getattr(self.world.model, k)[:] = value
        for k, value in self.headlight.items():
            getattr(self.world.model.vis.headlight, k)[:] = value
        self.profile = None
        _, info = self.scene.reset(seed=seed, options=options)
        self.contact, self.episode_steps = None, 0
        self.previous_control = self.world.data.ctrl[self.world.actuators].copy()
        self.previous_control_delta.fill(0)
        self.previous_control_second_difference.fill(0)
        self.scene.physics_step_callback = self._contact
        if self.checker.check(self.world.data):
            raise ValueError("Forbidden initial contact")
        if self.visual:
            index = int(self.np_random.integers(2**30))
            self.profile = sample_profile(index, int(self.np_random.integers(4)))
            apply_profile(self.world.model, self.profile)
        self.phi = self.reward_model.potential()
        return self.observation(), info

    def step(self, action):
        action = np.asarray(action, np.float32).reshape(self.horizon, 6)
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite chunk")
        task_reward = 0.0
        smoothness_penalty = 0.0
        jerk_energy = 0.0
        replan_jump = None
        action_variation = 0.0
        maximum_action_delta = 0.0
        terminated = truncated = False
        targets = []
        for n, normalized in enumerate(action, 1):
            target = normalized * (self.action_std + 1e-8) + self.action_mean
            _, _, _, truncated, info = self.scene.step(target)
            applied_control = self.world.data.ctrl[self.world.actuators].copy()
            # PAC-ACT's public environment uses weight * 0.1 * ||a_t-a_(t-1)||.
            # Use actual clipped actuator targets, all in radians, including
            # gripper servo angle; never mix degrees and opening percentages.
            control_delta = applied_control - self.previous_control
            delta = float(np.linalg.norm(control_delta))
            if n == 1 and self.episode_steps:
                replan_jump = delta
            # Integrate mean squared command jerk in units of 1000 rad/s^3.
            # History persists across chunks but restarts from a stationary command.
            second_difference = control_delta - self.previous_control_delta
            third_difference = second_difference - self.previous_control_second_difference
            jerk = third_difference / (1000 * self.control_dt**3)
            jerk_energy += float(np.mean(jerk**2)) * self.control_dt
            self.previous_control_delta = control_delta
            self.previous_control_second_difference = second_difference
            smoothness_penalty += self.smoothness_weight * 0.1 * delta
            action_variation += delta
            maximum_action_delta = max(maximum_action_delta, delta)
            self.previous_control = applied_control
            self.episode_steps += 1
            targets.append(target)
            collision = self.contact is not None
            off_table = bool(self.world.data.xpos[self.world.cube_bodies[0], 2] < -0.03)
            success = bool(info["is_success"]) and not collision and not off_table
            terminated = collision or off_table or success
            task_reward += -1.0 if collision else float(success)
            if terminated or truncated:
                break
        discount = self.gamma**n
        next_phi = 0.0 if terminated else self.reward_model.potential()
        progress = discount * next_phi - self.phi if self.shaping else 0.0
        self.phi = next_phi
        jerk_penalty = self.jerk_weight * jerk_energy
        info.update(
            is_success=success,
            collision_free_success=success,
            failure="collision"
            if collision
            else "cube_off_table"
            if off_table
            else "timeout"
            if truncated
            else "",
            primitive_steps=n,
            episode_primitive_steps=self.episode_steps,
            discount=discount,
            task_reward=task_reward,
            shaping_reward=progress,
            smoothness_penalty=smoothness_penalty,
            command_jerk_energy=jerk_energy,
            jerk_penalty=jerk_penalty,
            replan_jump_rad=replan_jump,
            action_variation_rad=action_variation,
            maximum_action_delta_rad=maximum_action_delta,
            stages=self.reward_model.stages(),
            forbidden_contact=self.contact,
            targets=np.asarray(targets).tolist(),
        )
        return (
            self.observation(),
            float(task_reward + progress - smoothness_penalty - jerk_penalty),
            terminated,
            bool(truncated and not terminated),
            info,
        )

    def close(self):
        self.scene.close()
