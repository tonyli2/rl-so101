"""Physical-model tests for pose conversion, IK errors and zero-baseline preservation."""
import unittest
from pathlib import Path
import mujoco, numpy as np
from learning.cartesian_residual import PoseAdapter, rotation6, rotation_matrix, rotation_error
from learning.residual_task import wire_world
from recording.archive import capture_state
MODEL = Path(__file__).resolve().parents[2] / 'outputs/residual-ppo/physical-v1-60k/model.mjb'

class CartesianTests(unittest.TestCase):

    def setUp(self):
        self.model = mujoco.MjModel.from_binary_path(str(MODEL))
        self.world = wire_world(self.model)
        self.adapter = PoseAdapter(self.world)
        self.q = np.array([20, 15, -30, 20, 30, 50.0])

    def test_zero_preserves_baseline_and_live_state(self):
        before = capture_state(self.model, self.world.data)
        p = self.adapter.pose(self.q)
        q, info = self.adapter.solve(self.q, p, zero=True)
        np.testing.assert_array_equal(q, self.q)
        np.testing.assert_array_equal(capture_state(self.model, self.world.data), before)
        self.assertFalse(info['unachieved'])

    def test_reachable_pose_recovered(self):
        target = self.adapter.pose(self.q + np.array([1, -1, 1, 1, -1, 0]))
        q, info = self.adapter.solve(self.q, target)
        self.assertLess(info['position_error_m'], 1e-05)
        self.assertLess(info['orientation_error_deg'], 0.05)
        self.assertTrue(np.all(np.deg2rad(q[:5]) >= self.adapter.low))
        self.assertTrue(np.all(np.deg2rad(q[:5]) <= self.adapter.high))

    def test_far_request_reported_and_joint_limited(self):
        target = self.adapter.pose(self.q)
        target[0] += 1.0
        q, info = self.adapter.solve(self.q, target)
        self.assertTrue(info['unachieved'])
        self.assertGreater(info['position_error_m'], 0.5)
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue(np.all(np.deg2rad(q[:5]) <= self.adapter.high + 1e-10))
        self.assertTrue(np.all(np.deg2rad(q[:5]) >= self.adapter.low - 1e-10))

    def test_rotation_error_frame_matches_jacobian(self):
        self.adapter.pose(self.q)
        r = self.adapter.data.site_xmat[self.adapter.site].reshape(3, 3).copy()
        mujoco.mj_jacSite(self.model, self.adapter.data, self.adapter.jp, self.adapter.jr, self.adapter.site)
        jac = self.adapter.jr[:, self.adapter.dofs].copy()
        for j in range(5):
            q = self.q.copy()
            q[j] += 0.0001
            self.adapter.pose(q)
            next_r = self.adapter.data.site_xmat[self.adapter.site].reshape(3, 3).copy()
            np.testing.assert_allclose(rotation_error(next_r, r) / np.deg2rad(0.0001), jac[:, j], atol=1e-07)

    def test_rotation_roundtrip_and_degeneracy(self):
        self.adapter.pose(self.q)
        r = self.adapter.data.site_xmat[self.adapter.site].reshape(3, 3).copy()
        out, bad = rotation_matrix(rotation6(r))
        self.assertFalse(bad)
        np.testing.assert_allclose(out, r, atol=1e-12)
        self.assertTrue(rotation_matrix(np.zeros(6))[1])

class CartesianPPOTests(unittest.TestCase):

    def test_ten_action_policy_updates_and_reloads(self):
        import tempfile
        import gymnasium as gym
        import torch
        from learning.residual_ppo import make_ppo, ResiPPPO, parameter_digest

        class Task(gym.Env):
            observation_space = gym.spaces.Box(-1, 1, (42,), np.float32)
            action_space = gym.spaces.Box(-10000000000.0, 10000000000.0, (10,), np.float32)

            def reset(self, seed=None, options=None):
                super().reset(seed=seed)
                self.t = 0
                return (np.ones(42, np.float32) * 0.2, {})

            def step(self, a):
                self.t += 1
                return (np.ones(42, np.float32) * 0.2, -float(np.square(a - 0.2).sum()), self.t == 8, False, {})
        from stable_baselines3.common.vec_env import DummyVecEnv
        torch.set_num_threads(2)
        model = make_ppo(DummyVecEnv([Task]), steps=32, epochs=2)
        obs = np.ones(42, np.float32) * 0.2
        np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0], np.zeros(10))
        before = parameter_digest(model.policy)
        model.learn(64)
        self.assertNotEqual(before, parameter_digest(model.policy))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'policy'
            model.save(path)
            loaded = ResiPPPO.load(path, device='cpu')
            np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0], loaded.predict(obs, deterministic=True)[0])
if __name__ == '__main__':
    unittest.main()
