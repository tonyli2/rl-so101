"""Full-pose residual adapter on the exact MuJoCo model; no dynamics integration in IK."""
from pathlib import Path
import json, time
import gymnasium as gym
import mujoco
import numpy as np
from learning.residual_task import ResidualTeacherEnv
from learning.residual_ppo import MinMax
CONFIG = dict(schema_version=1, representation='world XYZ metres + first two rotation columns + gripper percent', residual_scale=0.1, orientation_length_m=0.03, anchor_length_m=0.001, iterations=24, max_iteration_step_rad=0.1, position_tolerance_m=0.002, orientation_tolerance_deg=5.0, solver='MuJoCo Jacobian damped weighted local IK; joint/actuator limits; seeded at ACT target')

def rotation6(matrix):
    return np.concatenate((matrix[:, 0], matrix[:, 1]))

def rotation_matrix(six):
    """Gram-Schmidt; invalid near-degenerate requests get an explicit fallback flag."""
    a, b = np.asarray(six, float).reshape(2, 3)
    na = np.linalg.norm(a)
    if na < 1e-08:
        return (np.eye(3), True)
    x = a / na
    y = b - x * np.dot(x, b)
    ny = np.linalg.norm(y)
    if ny < 1e-08:
        return (np.eye(3), True)
    y /= ny
    return (np.column_stack((x, y, np.cross(x, y))), False)

def rotation_error(target, current):
    qt, qc, diff = (np.zeros(4), np.zeros(4), np.zeros(3))
    mujoco.mju_mat2Quat(qt, target.ravel())
    mujoco.mju_mat2Quat(qc, current.ravel())
    mujoco.mju_subQuat(diff, qt, qc)
    return current @ diff

class PoseAdapter:

    def __init__(self, world, config=None):
        self.world = world
        self.model = world.model
        self.data = mujoco.MjData(self.model)
        self.config = dict(CONFIG if config is None else config)
        self.site = self.model.site('gripperframe').id
        self.qadr = world.qadr[:5]
        self.dofs = world.dofs[:5]
        joints = [self.model.joint(n).id for n in ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')]
        self.low = np.maximum(self.model.jnt_range[joints, 0], world.lo[:5])
        self.high = np.minimum(self.model.jnt_range[joints, 1], world.hi[:5])
        self.jp = np.zeros((3, self.model.nv))
        self.jr = np.zeros_like(self.jp)

    def set_joints(self, target):
        self.data.qpos[:] = self.world.data.qpos
        self.data.qpos[self.world.qadr] = np.clip(np.deg2rad(np.asarray(target, float)), self.world.lo, self.world.hi)
        self.data.qpos[self.world.qadr[5]] = self.world.lo[5] + np.clip(target[5], 0, 100) / 100 * (self.world.hi[5] - self.world.lo[5])
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def pose(self, target):
        self.set_joints(target)
        return np.r_[self.data.site_xpos[self.site], rotation6(self.data.site_xmat[self.site].reshape(3, 3)), np.clip(target[5], 0, 100)]

    def solve(self, baseline, requested, zero=False):
        started = time.perf_counter()
        self.set_joints(baseline)
        anchor = self.data.qpos[self.qadr].copy()
        rotation, bad = rotation_matrix(requested[3:9])
        target = np.asarray(requested[:3], float)
        if bad:
            rotation = self.data.site_xmat[self.site].reshape(3, 3).copy()
        length = self.config['orientation_length_m']
        reg = self.config['anchor_length_m']
        iterations = 0
        step_clipped = False

        def errors():
            return (target - self.data.site_xpos[self.site], rotation_error(rotation, self.data.site_xmat[self.site].reshape(3, 3)))

        def cost():
            ep, er = errors()
            return ep @ ep + length ** 2 * (er @ er) + reg ** 2 * np.sum((self.data.qpos[self.qadr] - anchor) ** 2)
        if not zero and (not bad):
            for iterations in range(1, self.config['iterations'] + 1):
                ep, er = errors()
                mujoco.mj_jacSite(self.model, self.data, self.jp, self.jr, self.site)
                j = np.vstack((self.jp[:, self.dofs], length * self.jr[:, self.dofs]))
                e = np.r_[ep, length * er]
                q = self.data.qpos[self.qadr].copy()
                dq = np.linalg.solve(j.T @ j + (reg ** 2 + 1e-08) * np.eye(5), j.T @ e - reg ** 2 * (q - anchor))
                peak = np.max(abs(dq))
                limit = self.config['max_iteration_step_rad']
                if peak > limit:
                    dq *= limit / peak
                    step_clipped = True
                old = cost()
                accepted = False
                for fraction in (1.0, 0.5, 0.25, 0.125):
                    self.data.qpos[self.qadr] = np.clip(q + fraction * dq, self.low, self.high)
                    mujoco.mj_kinematics(self.model, self.data)
                    mujoco.mj_comPos(self.model, self.data)
                    if cost() < old:
                        accepted = True
                        break
                if not accepted:
                    self.data.qpos[self.qadr] = q
                    mujoco.mj_kinematics(self.model, self.data)
                    break
                if np.max(abs(fraction * dq)) < 1e-06:
                    break
        ep, er = errors()
        pos = float(np.linalg.norm(ep))
        angle = float(np.rad2deg(np.linalg.norm(er)))
        result = np.asarray(baseline, float).copy()
        if not zero:
            result[:5] = np.rad2deg(self.data.qpos[self.qadr])
            result[5] = np.clip(requested[9], 0, 100)
        joint_limit = bool(np.any(np.minimum(self.data.qpos[self.qadr] - self.low, self.high - self.data.qpos[self.qadr]) < 1e-05))
        info = dict(position_error_m=pos, orientation_error_deg=angle, unachieved=bool(pos > self.config['position_tolerance_m'] or angle > self.config['orientation_tolerance_deg'] or bad), rotation_degenerate=bool(bad), joint_limit_active=joint_limit, iteration_step_limited=step_clipped, iterations=iterations, solve_ms=(time.perf_counter() - started) * 1000, gripper_clipped=bool(requested[9] < 0 or requested[9] > 100), joint_correction_deg=(result[:5] - baseline[:5]).tolist())
        info.update(strict_unachieved=bool(pos > 0.0005 or angle > 1.0 or bad), strict_position_tolerance_m=0.0005, strict_orientation_tolerance_deg=1.0, requested_pose=np.asarray(requested, float).tolist(), achieved_ik_pose=np.r_[self.data.site_xpos[self.site], rotation6(self.data.site_xmat[self.site].reshape(3, 3)), result[5]].tolist(), iteration_budget_reached=iterations >= self.config['iterations'])
        return (result, info)

class CartesianResidualEnv(ResidualTeacherEnv):
    """Reuse reward/contact/reset/ACT code; only action adapter and ACT feature change."""

    def __init__(self, scene, base, bundle, pose_bundle):
        super().__init__(scene, base, bundle)
        self.joint_action_norm = self.action_norm
        with np.load(Path(pose_bundle) / 'pose_normalization.npz') as z:
            self.pose_norm = MinMax(z['low'], z['high'])
        self.adapter = PoseAdapter(scene._ensure_world(), json.loads((Path(pose_bundle) / 'adapter.json').read_text()))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (42,), np.float32)
        maximum = np.finfo(np.float32).max
        self.action_space = gym.spaces.Box(-maximum, maximum, (10,), np.float32)

    def _observation(self, image_observation):
        obs = super()._observation(image_observation)
        self.baseline_pose = self.adapter.pose(self.baseline)
        return np.r_[obs[:32], self.pose_norm.normalize(self.baseline_pose)].astype(np.float32)

    def step(self, residual):
        residual = np.asarray(residual, np.float32)
        if residual.shape != (10,) or not np.isfinite(residual).all():
            raise ValueError('Expected ten finite pose residual values')
        baseline = self.baseline.copy()
        baseline_pose = self.baseline_pose.copy()
        request = self.pose_norm.combine(baseline_pose, residual)
        native, ik = self.adapter.solve(baseline, request, zero=bool(np.all(residual == 0)))
        joint_residual = ((native - baseline) / (0.1 * self.joint_action_norm.half_range)).astype(np.float32)
        obs, reward, done, truncated, info = super().step(joint_residual)
        current = self.adapter.pose(self.scene._ensure_world().joint_state())
        ik.update(requested_translation_mm=float(np.linalg.norm(request[:3] - baseline_pose[:3]) * 1000), requested_rotation6_change=float(np.linalg.norm(request[3:9] - baseline_pose[3:9])), requested_gripper_change_percent=float(request[9] - baseline_pose[9]), actual_position_error_m=float(np.linalg.norm(request[:3] - current[:3])))
        info.update(cartesian_ik=ik, requested_pose=request, base_pose=baseline_pose, pose_residual=residual.copy())
        return (obs, reward, done, truncated, info)
