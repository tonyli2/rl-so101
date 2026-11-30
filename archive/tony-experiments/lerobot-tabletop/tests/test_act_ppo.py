"""Contract tests for duration-aware credit and terminal/action handling."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import mujoco
import numpy as np
import torch
from learning.act_ppo import ACTPPO, clip_policy_gradients, variable_gae
from learning.act_ppo_policy import servo_noise_logstd
from learning.act_ppo_task import ChunkEnv, PlacementReward
from learning.residual_task import wire_world
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import CombinedExtractor
from stable_baselines3.common.vec_env import DummyVecEnv
from train_act_ppo import (
    check_cached_validation,
    check_resume_arguments,
    reference_contract,
    sha256,
    validation_contract,
)

BUNDLE = Path(__file__).resolve().parents[2] / "outputs/residual-ppo/physical-v1-60k"


def test_physical_noise_conversion_including_gripper():
    scale = np.array([20, 30, 40, 25, 50, 15], np.float32)
    gripper_range = np.deg2rad(90)
    sigma = np.exp(servo_noise_logstd(.25, scale, gripper_range)) * scale
    np.testing.assert_allclose(sigma[:5], .25, rtol=1e-6)
    gripper_sigma_rad = sigma[5] / 100 * gripper_range
    np.testing.assert_allclose(gripper_sigma_rad, np.deg2rad(.25), rtol=1e-6)
    for invalid in (0, -1, float("nan")):
        try:
            servo_noise_logstd(invalid, scale, gripper_range)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid sigma accepted")


def test_variable_duration_bootstrap_and_episode_boundary():
    rewards = np.array([[1.0], [2.0], [3.0]], np.float32)
    values = np.zeros_like(rewards)
    starts = np.array([[1.0], [0.0], [1.0]], np.float32)
    discounts = np.array([[0.9**4], [0.9], [0.9**2]], np.float32)
    advantages, returns = variable_gae(
        rewards, values, starts, discounts, np.array([4.0]), np.array([False]), 1.0
    )
    np.testing.assert_allclose(advantages[:, 0], [1 + 0.9**4 * 2, 2, 3 + 0.9**2 * 4])
    np.testing.assert_array_equal(advantages, returns)


def test_terminal_never_bootstraps():
    advantages, _ = variable_gae(
        np.array([[1.0]]),
        np.array([[0.2]]),
        np.ones((1, 1)),
        np.array([[0.9]]),
        np.array([100.0]),
        np.array([True]),
        0.95,
    )
    np.testing.assert_allclose(advantages, [[0.8]])


class TinyTask(gym.Env):
    observation_space = gym.spaces.Dict(
        {
            "x": gym.spaces.Box(-1, 1, (1,), np.float32),
            "action_mask": gym.spaces.Box(0, 1, (24,), np.float32),
        }
    )
    action_space = gym.spaces.Box(-1e10, 1e10, (24,), np.float32)

    def __init__(self, timeout=True):
        self.timeout = timeout

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return {
            "x": np.zeros(1, np.float32),
            "action_mask": np.ones(24, np.float32),
        }, {}

    def step(self, action):
        obs, _ = self.reset()
        return (
            obs,
            1.0,
            not self.timeout,
            self.timeout,
            {"primitive_steps": 2, "discount": 0.9**2},
        )


class TinyPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, features_extractor_class=CombinedExtractor, **kwargs)
        self.actor_lr = self.critic_lr = 0.01
        with torch.no_grad():
            self.action_net.weight.zero_()
            self.action_net.bias.fill_(1)
            self.value_net.weight.zero_()
            self.value_net.bias.fill_(5)
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": [
                        *self.mlp_extractor.policy_net.parameters(),
                        *self.action_net.parameters(),
                        self.log_std,
                    ]
                },
                {
                    "params": [
                        *self.mlp_extractor.value_net.parameters(),
                        *self.value_net.parameters(),
                    ]
                },
            ],
            lr=0.01,
        )

    def mean(self, obs, reference=False):
        mean = self.get_distribution(obs).distribution.mean
        return torch.zeros_like(mean) if reference else mean

    def evaluate_actions_with_mean(self, obs, actions):
        dist = self.get_distribution(obs).distribution
        mask = obs["action_mask"]
        return (
            self.predict_values(obs),
            (dist.log_prob(actions) * mask).sum(-1),
            (dist.entropy() * mask).sum(-1),
            dist.mean,
        )


def tiny_model(timeout=True, prior_coef=0):
    vec = DummyVecEnv([lambda: TinyTask(timeout)])
    model = ACTPPO(
        TinyPolicy,
        vec,
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        prior_coef=prior_coef,
        kl_coef=0,
        critic_warmup_updates=0,
        gamma=0.9**4,
        ent_coef=0,
        vf_coef=0,
        target_kl=0.02,
        device="cpu",
    )
    _, callback = model._setup_learn(total_timesteps=4)
    callback.on_training_start({}, {})
    model.collect_rollouts(vec, callback, model.rollout_buffer, 2)
    return model, vec


def test_collector_bootstraps_actual_duration_only_at_timeout_and_masks_suffix():
    for timeout in (False, True):
        model, vec = tiny_model(timeout)
        try:
            expected = 1 + 0.9**2 * 5 if timeout else 1
            np.testing.assert_allclose(model.rollout_buffer.rewards, expected)
            masks = model.rollout_buffer.observations["action_mask"]
            assert np.all(masks[..., :12] == 1) and np.all(masks[..., 12:] == 0)
            assert model.num_timesteps == 4
        finally:
            vec.close()


def test_reward_only_bc_does_not_add_direct_mean_gradient():
    model, vec = tiny_model(prior_coef=2)
    try:
        model.rollout_buffer.advantages[:] = 0
        before = model.policy.action_net.bias.detach().square().sum().item()
        unused_before = model.policy.action_net.bias[12:].detach().clone()
        model.train()
        after = model.policy.action_net.bias.detach().square().sum().item()
        assert after == before, "No additional direct BC loss is part of this baseline"
        torch.testing.assert_close(
            model.policy.action_net.bias[12:], unused_before, rtol=0, atol=0
        )
    finally:
        vec.close()


def test_accumulated_microbatches_match_effective_batch_update():
    import copy

    full, vec = tiny_model(prior_coef=0)
    accumulated = copy.deepcopy(full)
    accumulated.microbatch_size = 1
    full.microbatch_size = 2
    # Avoid random ordering changing the comparison; this buffer has one batch.
    full.train()
    accumulated.train()
    for a, b in zip(full.policy.parameters(), accumulated.policy.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
    vec.close()


def test_separate_clipping_preserves_small_independent_critic_gradient():
    actor = torch.nn.Parameter(torch.zeros(1))
    critic = torch.nn.Parameter(torch.zeros(1))
    policy = torch.nn.ParameterList([actor, critic])
    policy.optimizer = torch.optim.Adam([{"params": [actor]}, {"params": [critic]}])
    actor.grad = torch.tensor([20000.0])
    critic.grad = torch.tensor([0.3])
    clip_policy_gradients(policy, 0.5, "global")
    assert float(critic.grad) < 1e-5
    actor.grad = torch.tensor([20000.0])
    critic.grad = torch.tensor([0.3])
    clip_policy_gradients(policy, 0.5, "separate")
    torch.testing.assert_close(critic.grad, torch.tensor([0.3]))
    assert float(actor.grad) <= 0.5


def test_validation_scope_changes_are_rejected():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for name in ("model.mjb", "states.npz"):
            (root / name).write_bytes(b"fixture")
        manifest = dict(
            role="development_validation",
            cases=[{"id": "one"}, {"id": "two"}],
            model_sha256=sha256(root / "model.mjb"),
            states_sha256=sha256(root / "states.npz"),
        )
        (root / "manifest.json").write_text(json.dumps(manifest))
        args = SimpleNamespace(suite=root, case_limit=1, seed=123, horizon=4)
        diagnostic = validation_contract(args)
        args.case_limit = None
        full = validation_contract(args)
        assert diagnostic != full
        with np.testing.assert_raises(ValueError):
            check_cached_validation({"validation_contract": diagnostic}, full)
        args.seed += 1
        assert validation_contract(args) != full


def test_resume_cannot_silently_change_ppo_settings():
    saved = dict(rollout_chunks=128, batch_size=2, epochs=4, critic_warmup_updates=1)
    current = SimpleNamespace(**saved)
    check_resume_arguments(saved, current)
    current.epochs = 50
    with np.testing.assert_raises(ValueError):
        check_resume_arguments(saved, current)


def test_external_reference_contents_are_pinned():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        scene = root / "sim_archive/scenes/scene-id"
        scene.mkdir(parents=True)
        (scene / "model.mjb").write_bytes(b"model")
        manifest = dict(scene_id="scene-id", arrays_sha256="first")
        with patch(
            "train_act_ppo.load_episode_archive", return_value=(manifest, None, None)
        ):
            first = reference_contract(root)
            manifest["arrays_sha256"] = "second"
            assert first != reference_contract(root)
            manifest["arrays_sha256"] = "first"
            (scene / "model.mjb").write_bytes(b"different model")
            assert first != reference_contract(root)


def test_potential_cannot_pay_for_repeated_hovering():
    discount = 0.999**4
    phi = [0.1, 0.7, 0.7, 0.0]
    shaping = [discount * b - a for a, b in zip(phi[:-1], phi[1:])]
    assert shaping[1] < 0
    np.testing.assert_allclose(
        sum(discount**i * r for i, r in enumerate(shaping)), -phi[0]
    )


class FakeScene:
    fps = 30
    """Real frozen MuJoCo geometry; controlled steps without a GL renderer."""

    _max_episode_steps = 900

    def __init__(self, terminal_at=2, truncate=False):
        self.world = wire_world(
            mujoco.MjModel.from_binary_path(str(BUNDLE / "model.mjb"))
        )
        mujoco.mj_forward(self.world.model, self.world.data)
        self.terminal_at, self.truncate = terminal_at, truncate
        self._settled_steps = 0
        self.calls = 0

    def _ensure_world(self):
        return self.world

    def _obs(self, world):
        return {
            "agent_pos": world.joint_state(),
            "pixels": {
                k: np.zeros((480, 640, 3), np.uint8) for k in ("overhead", "wrist")
            },
        }

    def reset(self, seed=None, options=None):
        self.calls = 0
        return self._obs(self.world), {}

    def step(self, target):
        self.calls += 1
        self.target = target
        self.world.data.ctrl[self.world.actuators] = self.world.to_ctrl(target)
        done = self.calls == self.terminal_at
        return (
            self._obs(self.world),
            0,
            done and not self.truncate,
            done and self.truncate,
            {"is_success": done and not self.truncate},
        )

    def close(self):
        pass


@unittest.skipUnless(BUNDLE.exists(), "Local frozen scene bundle unavailable")
def test_chunk_stops_at_terminal_or_timeout_and_retains_actual_duration():
    for truncate in (False, True):
        _check_early_stop(truncate)


def _check_early_stop(truncate):
    scene = FakeScene(truncate=truncate)
    env = ChunkEnv(scene, BUNDLE, np.arange(6), np.ones(6), horizon=4, visual=False)
    env.checker = SimpleNamespace(check=lambda data: None)
    obs, _ = env.reset(seed=0)
    _, _, terminated, truncated, info = env.step(np.zeros(24, np.float32))
    assert scene.calls == info["primitive_steps"] == 2
    np.testing.assert_allclose(info["discount"], 0.999**2)
    assert terminated != truncated
    assert truncated == truncate
    if not truncate:
        np.testing.assert_allclose(info["task_reward"], 1.0)
    np.testing.assert_array_equal(scene.target, np.arange(6))
    assert obs["overhead"].dtype == np.uint8
    assert obs["privileged"].shape == (40,)


@unittest.skipUnless(BUNDLE.exists(), "Local frozen scene bundle unavailable")
def test_forbidden_contact_overrides_task_success():
    scene = FakeScene(terminal_at=1)
    env = ChunkEnv(scene, BUNDLE, np.zeros(6), np.ones(6), horizon=4, visual=False)
    env.checker = SimpleNamespace(check=lambda data: None)
    env.reset(seed=0)
    env.contact = {"kind": "self"}
    _, _, terminated, truncated, info = env.step(np.zeros(24, np.float32))
    assert terminated and not truncated and not info["is_success"]
    assert info["task_reward"] == -1
    assert scene.calls == 1


@unittest.skipUnless(BUNDLE.exists(), "Local frozen scene bundle unavailable")
def test_reward_uses_both_fingers_not_closed_gripper_command():
    scene = FakeScene()
    reward = PlacementReward(scene.world)
    assert reward.fixed_geoms and reward.moving_geoms
    with patch.object(
        reward.world,
        "data",
        SimpleNamespace(
            geom_xpos=scene.world.data.geom_xpos,
            site_xpos=scene.world.data.site_xpos,
            geom_xmat=scene.world.data.geom_xmat,
            xpos=scene.world.data.xpos,
            xmat=scene.world.data.xmat,
            contact=[],
        ),
    ):
        stages = reward.stages()
        assert not stages["grasped"]
        assert stages["grasp"] == stages["lift"] == stages["hover"] == 0


@unittest.skipUnless(BUNDLE.exists(), "Local frozen scene bundle unavailable")
def test_smoothness_counts_within_chunk_and_across_boundaries_in_radians():
    scene = FakeScene(terminal_at=999)
    scene.world.data.ctrl[scene.world.actuators] = scene.world.to_ctrl(np.zeros(6))
    env = ChunkEnv(
        scene,
        BUNDLE,
        np.zeros(6),
        np.ones(6),
        horizon=2,
        visual=False,
        smoothness_weight=0.1,
    )
    env.checker = SimpleNamespace(check=lambda data: None)
    env.reset(seed=0)
    first = np.zeros((2, 6), np.float32)
    first[1, 0] = 1  # one degree, not one radian
    _, _, _, _, info = env.step(first.ravel())
    expected = 0.01 * np.deg2rad(1)
    np.testing.assert_allclose(info["smoothness_penalty"], expected, rtol=1e-6)
    second = np.zeros((2, 6), np.float32)
    second[:, 0] = 2
    obs, _, _, _, info = env.step(second.ravel())
    np.testing.assert_allclose(info["smoothness_penalty"], expected, rtol=1e-6)
    np.testing.assert_allclose(
        obs["privileged"][-6:], scene.world.data.ctrl[scene.world.actuators]
    )


@unittest.skipUnless(BUNDLE.exists(), "Local frozen scene bundle unavailable")
def test_smoothness_uses_clipped_commands_resets_history_and_ignores_suffix():
    scene = FakeScene(terminal_at=1)
    env = ChunkEnv(
        scene,
        BUNDLE,
        np.zeros(6),
        np.ones(6),
        horizon=4,
        visual=False,
        smoothness_weight=0.1,
    )
    env.checker = SimpleNamespace(check=lambda data: None)
    env.reset(seed=0)
    previous = env.previous_control.copy()
    action = np.full((4, 6), 1e6, np.float32)
    _, _, done, _, info = env.step(action.ravel())
    expected = 0.01 * np.linalg.norm(scene.world.hi - previous)
    assert done and info["primitive_steps"] == 1
    np.testing.assert_allclose(info["smoothness_penalty"], expected)
    scene.world.data.ctrl[scene.world.actuators] = scene.world.to_ctrl(np.zeros(6))
    env.reset(seed=1)
    _, _, _, _, info = env.step(np.zeros(24, np.float32))
    assert info["smoothness_penalty"] == 0


@unittest.skipUnless(BUNDLE.exists(), "Local frozen scene bundle unavailable")
def test_smoothness_can_be_disabled():
    scene = FakeScene(terminal_at=1)
    env = ChunkEnv(
        scene,
        BUNDLE,
        np.zeros(6),
        np.ones(6),
        horizon=4,
        visual=False,
        smoothness_weight=0,
    )
    env.checker = SimpleNamespace(check=lambda data: None)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.ones(24, np.float32))
    assert info["smoothness_penalty"] == 0 and info["action_variation_rad"] > 0


@unittest.skipUnless(BUNDLE.exists(), "Local frozen scene bundle unavailable")
def test_paper_command_jerk_spans_chunks_and_only_charges_executed_controls():
    from learning.pac_act_task import PaperChunkEnv

    scene = FakeScene(terminal_at=3)
    env = PaperChunkEnv(scene, BUNDLE, horizon=2, visual=False, jerk_weight=0.02)
    env.checker = SimpleNamespace(check=lambda data: None)
    initial = scene.world.to_ctrl(np.zeros(6))
    scene.world.data.ctrl[scene.world.actuators] = initial
    env.reset(seed=0)
    commands = np.tile(initial, (4, 1)).astype(np.float32)
    commands[:, 0] = [0.05, -0.01, 20, -20]
    _, reward1, _, _, first = env.step(commands[:2].ravel())
    _, reward2, done, _, second = env.step(commands[2:].ravel())
    assert done and second["primitive_steps"] == 1
    assert first["replan_jump_rad"] is None
    applied = np.clip(commands[:3], scene.world.lo, scene.world.hi)
    np.testing.assert_allclose(second["replan_jump_rad"], np.linalg.norm(applied[2] - applied[1]), atol=1e-7)
    history = np.concatenate((np.tile(initial, (3, 1)), applied))
    expected = np.square(np.diff(history, n=3, axis=0) * 27).mean(axis=1) / 30
    np.testing.assert_allclose(first["command_jerk_energy"], expected[:2].sum(), atol=1e-8)
    np.testing.assert_allclose(second["command_jerk_energy"], expected[2], rtol=2e-6)
    for reward, info in ((reward1, first), (reward2, second)):
        np.testing.assert_allclose(info["jerk_penalty"], 0.02 * info["command_jerk_energy"])
        np.testing.assert_allclose(reward, info["task_reward"] + info["shaping_reward"] - info["smoothness_penalty"] - info["jerk_penalty"])
    scene.world.data.ctrl[scene.world.actuators] = initial
    env.reset(seed=1)
    _, _, _, _, info = env.step(np.tile(initial, 2))
    np.testing.assert_allclose(info["command_jerk_energy"], 0, atol=1e-12)
    env.close()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_")
    )


if __name__ == "__main__":
    unittest.main()
