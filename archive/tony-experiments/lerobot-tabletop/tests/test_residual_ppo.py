"""Behavioral checks for Gaussian bookkeeping, fixed exploration and PPO updates."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import torch
from learning.residual_ppo import MinMax, ResiPPPO, make_ppo, parameter_digest
from stable_baselines3.common.vec_env import DummyVecEnv


class CorrectionTask(gym.Env):
    """Tiny learnable residual task; no rendering/ACT dependency."""

    observation_space = gym.spaces.Box(-1, 1, (38,), np.float32)
    action_space = gym.spaces.Box(-1e10, 1e10, (6,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.ones(38, np.float32) * 0.5, {}

    def step(self, action):
        self.t += 1
        return (
            np.ones(38, np.float32) * 0.5,
            -float(np.square(action - 0.2).sum()),
            self.t == 8,
            False,
            {},
        )


class ResidualTests(unittest.TestCase):
    def test_periodic_validation_runs_after_updates_and_keeps_best(self):
        import json
        import tempfile
        from pathlib import Path

        from stable_baselines3.common.vec_env import VecNormalize
        from train_residual_ppo import SaveTeacher

        class FakeTeacher(CorrectionTask):
            def __init__(self):
                self.base = SimpleNamespace(policy=torch.nn.Linear(1, 1).eval())
                self.base.policy.requires_grad_(False)

        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text("{}")
            suite = root / "validation"
            suite.mkdir()
            (suite / "manifest.json").write_text("{}")
            output = root / "run"
            output.mkdir()
            env = VecNormalize(
                DummyVecEnv([FakeTeacher]), norm_obs=False, norm_reward=False
            )
            model = make_ppo(env, steps=32, epochs=2, seed=3)
            callback = SaveTeacher(output, 32, eval_every=32, suite=suite, device="cpu")
            update_counts = []

            def evaluator(command, **kwargs):
                update_counts.append(model._n_updates)
                path = Path(command[command.index("--output") + 1])
                count = 3 - len(update_counts)
                path.write_text(
                    json.dumps(
                        {
                            "controller": "learned_residual_mean",
                            "successes": count,
                            "rows": [{}, {}],
                            "by_appearance": {
                                "nominal": {"episodes": 2, "successes": count}
                            },
                        }
                    )
                )

            try:
                with patch("train_residual_ppo.subprocess.run", side_effect=evaluator):
                    model.learn(total_timesteps=96, callback=callback)
                self.assertEqual(update_counts, [2, 4, 6])
                self.assertEqual(
                    json.loads((output / "status.json").read_text())["phase"],
                    "complete",
                )
                self.assertEqual(
                    json.loads((output / "training_summary.json").read_text())[
                        "timesteps"
                    ],
                    96,
                )
                self.assertEqual(
                    json.loads((output / "best.json").read_text())["timesteps"], 32
                )
                self.assertTrue((output / "checkpoints/final/residual.zip").is_file())
                self.assertEqual(
                    len((output / "validation_curve.jsonl").read_text().splitlines()), 3
                )
            finally:
                env.close()

    def test_configured_exploration_survives_save_load(self):
        import tempfile
        from pathlib import Path

        env = DummyVecEnv([CorrectionTask])
        try:
            model = make_ppo(env, steps=32, epochs=2, init_logstd=-3)
            self.assertEqual(model.policy.initial_logstd, -3)
            torch.testing.assert_close(model.policy.log_std, torch.full((6,), -3.0))
            self.assertFalse(model.policy.log_std.requires_grad)
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "configured.zip"
                model.save(path)
                loaded = ResiPPPO.load(path, env=env)
                self.assertEqual(loaded.policy.initial_logstd, -3)
                torch.testing.assert_close(loaded.policy.log_std, model.policy.log_std)
                self.assertFalse(loaded.policy.log_std.requires_grad)
        finally:
            env.close()

    def test_contact_overrides_success_and_terminal_overrides_timeout(self):
        from learning.residual_task import ResidualTeacherEnv

        env = ResidualTeacherEnv.__new__(ResidualTeacherEnv)
        world = SimpleNamespace(
            model=object(),
            data=SimpleNamespace(xpos=np.array([[0, 0, 0.015]])),
            cube_bodies=[0],
        )
        env.scene = SimpleNamespace(_ensure_world=lambda: world)
        env.base = Mock()
        env.baseline = np.zeros(6, np.float32)
        env.action_norm = MinMax(-np.ones(6), np.ones(6))
        env.contact = None
        env.checker = Mock()
        hit = {"bodies": ["shoulder", "lower_arm"]}
        # Contact happens at a physics substep and is absent at the final pose.
        env.checker.check.side_effect = [hit]

        def scene_step(action):
            env._contact(world.model, world.data)
            return {}, 1, True, True, {"is_success": True}

        env.scene.step = scene_step
        env._observation = lambda images: np.zeros(38, np.float32)
        with patch(
            "learning.residual_task.applied_action", return_value=(np.zeros(6), None)
        ):
            _, reward, terminal, truncated, info = env.step(np.zeros(6))
        self.assertEqual(reward, -1)
        self.assertTrue(terminal)
        self.assertFalse(truncated)
        self.assertFalse(info["is_success"])
        self.assertEqual(info["failure"], "collision")
        env.checker.check.assert_called_once()

    def test_reset_clears_contact_and_reinstalls_substep_callback(self):
        from learning.residual_task import ResidualTeacherEnv

        env = ResidualTeacherEnv.__new__(ResidualTeacherEnv)
        env.base = Mock()
        env.contact = {"old": "contact"}
        world = SimpleNamespace(data=object())
        env.scene = SimpleNamespace(_ensure_world=lambda: world)

        def scene_reset(**kwargs):
            env.scene.physics_step_callback = lambda *args: None
            return {}, {}

        env.scene.reset = scene_reset
        env.checker = Mock()
        env.checker.check.return_value = None
        env._observation = lambda observation: np.zeros(38, np.float32)
        env.reset(seed=1)
        self.assertIsNone(env.contact)
        self.assertEqual(env.scene.physics_step_callback, env._contact)
        env.base.reset.assert_called_once()

    def test_zero_residual_and_scale_in_physical_units(self):
        norm = MinMax([-40, 0], [60, 100])
        baseline = np.array([15, 65])
        np.testing.assert_array_equal(norm.combine(baseline, [0, 0]), baseline)
        np.testing.assert_allclose(norm.combine(baseline, [0, 0]), baseline, atol=1e-5)
        np.testing.assert_allclose(norm.combine(baseline, [1, -1]), [20, 60], atol=1e-5)
        # Ordinary Gaussian corrections aren't silently squashed/clipped at 1.
        np.testing.assert_allclose(norm.combine(baseline, [2, -2]), [25, 55], atol=1e-5)

    def test_constant_state_dimensions_remain_finite(self):
        norm = MinMax([1, 0], [1, 2])
        np.testing.assert_allclose(norm.normalize([1, 1]), [0, 0])
        self.assertTrue(np.isfinite(norm.normalize([2, 3])).all())

    def test_gaussian_logprob_update_freeze_and_checkpoint(self):
        import tempfile
        from pathlib import Path

        torch.set_num_threads(2)
        env = DummyVecEnv([CorrectionTask])
        try:
            model = make_ppo(env, steps=32, epochs=2, seed=7)
            policy = model.policy
            observations = torch.ones(4, 38) * 0.5
            distribution = policy.get_distribution(observations).distribution
            self.assertTrue(torch.all(distribution.mean == 0))
            np.testing.assert_allclose(
                distribution.stddev.detach().numpy(), np.exp(-1), rtol=1e-6
            )
            actions, _, old_logprob = policy(observations)
            _, reevaluated, _ = policy.evaluate_actions(observations, actions)
            torch.testing.assert_close(old_logprob, reevaluated)
            before_actor = parameter_digest(policy.action_net)
            before_critic = parameter_digest(policy.value_net)
            old_std = policy.log_std.detach().clone()
            model.learn(total_timesteps=64)
            self.assertNotEqual(before_actor, parameter_digest(policy.action_net))
            self.assertNotEqual(before_critic, parameter_digest(policy.value_net))
            torch.testing.assert_close(policy.log_std, old_std)
            self.assertFalse(policy.log_std.requires_grad)
            self.assertFalse(policy.action_net.bias.requires_grad)
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "residual.zip"
                model.save(path)
                loaded = ResiPPPO.load(path, env=env)
                self.assertEqual(
                    parameter_digest(loaded.policy), parameter_digest(policy)
                )
                self.assertFalse(loaded.policy.log_std.requires_grad)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
