"""One-tick visual student, privileged value function, and the BC action contract."""

import gymnasium as gym
import mujoco
import numpy as np
import torch
from collect_student_teacher import TeacherScene
from recording.schema import CAMERAS, JOINTS
from recording.self_collision import RecordingCollisionChecker
from recording.visual_randomization import apply_profile, sample_profile
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecEnvWrapper

from learning.placement import PlacementMilestones, PlacementReward
from learning.student_actions import ABSOLUTE, RELATIVE, relative_command
from learning.student_critic_targets import FEATURES, critic_observation
from learning.student_policy import StudentActor, StudentCritic
from learning.student_scene import STATE_FIELDS

JOINT_STATE = "observation.state"
PRIVILEGED = "privileged"
CRITIC_SIZE = sum(size for _, size in STATE_FIELDS) + len(FEATURES) - len(STATE_FIELDS)


class StudentTask(gym.Env):
    """Train on perturbed training layouts using the critic's original reward."""

    metadata = {"render_modes": []}

    def __init__(self, bundle, stats, reference, camera_size=(480, 640)):
        self.model_path = bundle / "model.mjb"
        model = mujoco.MjModel.from_binary_path(str(self.model_path))
        controls = model.actuator_ctrlrange[[model.actuator(j).id for j in JOINTS]]
        limits = np.rad2deg(controls)
        limits[-1] = [0, 100]
        self.low, self.high = limits.astype(np.float32).T
        self.action_type = stats.get("action_type", ABSOLUTE)
        self.mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
        self.std = np.maximum(
            np.asarray(stats["action"]["std"], dtype=np.float32), 1e-6
        )
        normalized = ((limits - self.mean[:, None]) / self.std[:, None]).astype(
            np.float32
        )
        if self.action_type == RELATIVE:
            joint_stats = stats["observation.state"]
            center, half = map(np.asarray, (joint_stats["mean"], joint_stats["std"]))
            np.testing.assert_allclose(
                limits, np.stack((center - half, center + half), axis=1), atol=2e-5
            )
            if np.any(self.mean != 0):
                raise ValueError("Relative action normalization must have zero mean")
            self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), dtype=np.float32)
        elif self.action_type == ABSOLUTE:
            self.action_space = gym.spaces.Box(*normalized.T, dtype=np.float32)
        else:
            raise ValueError(f"Unknown action mode: {self.action_type}")
        self.observation_space = gym.spaces.Dict(
            {
                **{
                    key: gym.spaces.Box(0, 255, (*camera_size, 3), np.uint8)
                    for key in StudentActor.camera_keys
                },
                JOINT_STATE: gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
                PRIVILEGED: gym.spaces.Box(-np.inf, np.inf, (CRITIC_SIZE,), np.float32),
            }
        )
        self.scene = TeacherScene(
            bundle,
            profile=sample_profile(0, 0),
            near_layout=True,
            camera_size=camera_size,
        )
        self.scene.manifest["reference"] = str(reference)
        self.appearance = None

    def _observe(self, observation):
        state = critic_observation(
            self.world,
            self.events,
            self.scene._settled_steps,
            self.scene._steps,
        )
        return {
            **{
                key: observation["pixels"][camera]
                for key, camera in zip(StudentActor.camera_keys, CAMERAS, strict=True)
            },
            JOINT_STATE: observation["agent_pos"],
            PRIVILEGED: state,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        world = self.scene._ensure_world()
        if self.appearance is None:
            model = world.model
            fields = (
                model.mat_specular,
                model.mat_shininess,
                model.mat_rgba,
                model.geom_rgba,
                model.light_dir,
                model.light_diffuse,
                model.light_specular,
                model.vis.headlight.diffuse,
                model.vis.headlight.ambient,
            )
            self.appearance = [(field, field.copy()) for field in fields]
        # Reset visual parameters so successive profiles never compound.
        for field, nominal in self.appearance:
            field[:] = nominal
        appearance_seed = int(self.np_random.integers(2**31))
        self.scene.profile = sample_profile(
            0, appearance_seed % 4, seed=appearance_seed
        )
        apply_profile(world.model, self.scene.profile)
        obs, info = self.scene.reset(
            seed=int(self.np_random.integers(2**31)), options=options
        )
        self.world = world
        self.checker = RecordingCollisionChecker(self.world.model)
        self.placement = PlacementReward(self.world)
        self.events = PlacementMilestones()
        self.contact = None
        self.scene.physics_step_callback = self._check_contact
        return self._observe(obs), info

    def _check_contact(self, _model, data):
        if self.contact is None:
            self.contact = self.checker.check(data)

    def applied_command(self, action):
        if self.action_type == RELATIVE:
            return relative_command(
                action, self.world.joint_state(), self.std, self.low, self.high
            )
        return action * self.std + self.mean

    def step(self, action):
        obs, _, success, deadline, _ = self.scene.step(self.applied_command(action))
        self._check_contact(self.world.model, self.world.data)
        off_table = self.world.data.xpos[self.world.cube_bodies[0], 2] < -0.03
        invalid = self.contact is not None or off_table
        scores = self.events.score_state(
            self.world, self.placement, success=success, invalid=invalid
        )
        terminal = bool(invalid or success or deadline)
        info = {
            **{
                stage: stage in self.events.achieved
                for stage in PlacementMilestones.bonuses
            },
            "is_success": bool(success and not invalid),
            "collision": self.contact is not None,
            "off_table": bool(off_table),
            "deadline": bool(deadline and not invalid and not success),
        }
        reward = (
            scores["task_reward"] + scores["milestone_reward"] - scores["time_penalty"]
        )
        # The critic has time remaining in its input. The fixed deadline is terminal.
        return self._observe(obs), reward, terminal, False, info

    def close(self):
        self.scene.close()


class FrozenStudentFeatures(VecEnvWrapper):
    """Encode each frame once and reuse the frozen representation across PPO epochs."""

    def __init__(self, vec, image_size=StudentActor.image_size):
        feature_shape = (
            len(StudentActor.camera_keys),
            256,
            *(size // 16 for size in image_size),
        )
        super().__init__(
            vec,
            observation_space=gym.spaces.Dict(
                {
                    "features": gym.spaces.Box(
                        -np.inf, np.inf, feature_shape, np.float32
                    ),
                    JOINT_STATE: vec.observation_space[JOINT_STATE],
                    PRIVILEGED: vec.observation_space[PRIVILEGED],
                }
            ),
        )
        self.actor = None
        self.first_rgb = None
        self.capture_rgb = True

    @torch.inference_mode()
    def encode(self, observation):
        device = self.actor.action_mean.device
        rgb = {
            key: torch.from_numpy(observation[key]).permute(0, 3, 1, 2).to(device)
            for key in self.actor.camera_keys
        }
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and self.actor.head_type == "flat",
        ):
            features = torch.stack(self.actor.encode_images(rgb), dim=1)
        return {
            "features": features.float().cpu().numpy(),
            JOINT_STATE: observation[JOINT_STATE],
            PRIVILEGED: observation[PRIVILEGED],
        }

    def reset(self):
        observation = self.venv.reset()
        self.reset_infos = self.venv.reset_infos
        if self.capture_rgb:
            self.first_rgb = {
                key: observation[key].copy() for key in self.actor.camera_keys
            }
            self.capture_rgb = False
        return self.encode(observation)

    def step_wait(self):
        observation, rewards, done, infos = self.venv.step_wait()
        for info in infos:
            # This finite-horizon task never bootstraps beyond the last tick.
            info.pop("terminal_observation", None)
        return self.encode(observation), rewards, done, infos


class StudentPPOPolicy(ActorCriticPolicy):
    """SB3 policy adapter for the pretrained actor and asymmetric critic."""

    def __init__(self, *args, stats, critic_size, head_type="flat", **kwargs):
        self.stats = stats
        self.critic_size = critic_size
        self.head_type = head_type
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        self.actor = StudentActor(self.stats, head_type=self.head_type)
        self.critic = StudentCritic(
            torch.zeros(self.critic_size), torch.ones(self.critic_size)
        )
        self.optimizer = self.optimizer_class(
            (p for p in self.parameters() if p.requires_grad),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def _get_constructor_parameters(self):
        return {
            **super()._get_constructor_parameters(),
            "stats": self.stats,
            "critic_size": self.critic_size,
            "head_type": self.head_type,
        }

    def get_distribution(self, obs):
        views = tuple(view.contiguous() for view in obs["features"].unbind(dim=1))
        means = self.actor.forward_features(views, obs[JOINT_STATE])
        return self.action_dist.proba_distribution(means, self.actor.log_std)

    def predict_values(self, obs):
        return self.critic(obs[PRIVILEGED]).unsqueeze(-1)

    def forward(self, obs, deterministic=False):
        distribution = self.get_distribution(obs)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions, self.predict_values(obs), distribution.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        distribution = self.get_distribution(obs)
        return (
            self.predict_values(obs),
            distribution.log_prob(actions),
            distribution.entropy(),
        )
