"""Prepare/audit/train/evaluate the frozen-ACT full-pose residual experiment."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import argparse, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, torch, mujoco
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.logger import configure
from learning.cartesian_residual import CONFIG, PoseAdapter, CartesianResidualEnv
from learning.residual_task import wire_world, sha256
from learning.residual_ppo import ResiPPPO, make_ppo
from learning.visual_test_suite import VisualScenarioEnv
from recording.archive import STATE_MASK, capture_state, restore_state
from train_residual_ppo import teacher as joint_teacher, SaveTeacher, write_json
REPO = Path(__file__).resolve().parents[1]
ORIGINAL = REPO / 'outputs/residual-ppo/physical-v1-60k'
DEFAULT = REPO / 'outputs/residual-ppo/cartesian-physical-v1-60k'
SUITE = REPO / 'lerobot-tabletop/recordings/sim-varying-1-visual-v1/evaluation/validation'

def teacher(bundle, device, scene=None):
    manifest = json.loads((bundle / 'manifest.json').read_text())
    for name, key in [('adapter.json', 'adapter_sha256'), ('pose_normalization.npz', 'pose_normalization_sha256')]:
        if sha256(bundle / name) != manifest[key]:
            raise ValueError('Cartesian bundle changed: ' + name)
    env = joint_teacher(bundle, device, scene)
    return CartesianResidualEnv(env.scene, env.base, bundle, bundle)

def prepare(args):
    if args.run.exists():
        raise FileExistsError(args.run)
    original = json.loads((ORIGINAL / 'manifest.json').read_text())
    m = mujoco.MjModel.from_binary_path(str(ORIGINAL / 'model.mjb'))
    w = wire_world(m)
    adapter = PoseAdapter(w)
    poses = []
    audit = []
    rng = np.random.default_rng(args.seed)
    for source in original['sources']:
        archive = Path(original['source']) / 'sim_archive/episodes' / (source['uuid'] + '.npz')
        if sha256(archive) != source['arrays_sha256']:
            raise ValueError('Source archive changed')
        with np.load(archive) as z:
            actions = z['applied_actions'].copy()
            states = z['states'].copy()
        chosen = set(np.linspace(0, len(actions) - 1, 4, dtype=int))
        for i, action in enumerate(actions):
            restore_state(m, w.data, states[i])
            pose = adapter.pose(action)
            poses.append(pose)
            if i in chosen:
                audit.append((states[i].copy(), action.copy()))
    poses = np.asarray(poses)
    args.run.mkdir(parents=True)
    for name in ('model.mjb', 'training.npz'):
        shutil.copyfile(ORIGINAL / name, args.run / name)
    write_json(args.run / 'adapter.json', CONFIG)
    np.savez_compressed(args.run / 'pose_normalization.npz', low=poses.min(0), high=poses.max(0))
    np.savez_compressed(args.run / 'audit_poses.npz', states=[x[0] for x in audit], actions=[x[1] for x in audit])
    original.update(experiment='cartesian-full-pose-v1', parent_bundle=str(ORIGINAL), adapter_sha256=sha256(args.run / 'adapter.json'), pose_normalization_sha256=sha256(args.run / 'pose_normalization.npz'), pose_dimensions=10, residual_observation_dimensions=42, normalization_source='forward kinematics of training-family applied targets only', normalization_rows=len(poses))
    write_json(args.run / 'manifest.json', original)
    from learning.residual_ppo import MinMax
    norm = MinMax(poses.min(0), poses.max(0))
    records = []
    parity = 0
    for state, baseline in audit:
        restore_state(m, w.data, state)
        pose = adapter.pose(baseline)
        zero, info = adapter.solve(baseline, pose, zero=True)
        parity = max(parity, float(abs(zero - baseline).max()))
        requests = []
        for axis in range(6):
            for sign in (-1, 1):
                req = pose.copy()
                if axis < 3:
                    req[axis] += 0.005 * sign
                else:
                    r = adapter.pose(baseline)[3:9]
                    from learning.cartesian_residual import rotation_matrix, rotation6
                    mat, _ = rotation_matrix(r)
                    v = np.zeros(3)
                    v[axis - 3] = sign * np.deg2rad(5)
                    quat = np.zeros(4)
                    rot = np.zeros(9)
                    mujoco.mju_axisAngle2Quat(quat, v / np.linalg.norm(v), np.linalg.norm(v))
                    mujoco.mju_quat2Mat(rot, quat)
                    req[3:9] = rotation6(rot.reshape(3, 3) @ mat)
                requests.append(('axis_' + str(axis), req))
        for _ in range(8):
            requests.append(('initial_gaussian', norm.combine(pose, rng.normal(0, np.exp(-1), 10))))
        for kind, req in requests:
            _, info = adapter.solve(baseline, req)
            records.append(dict(kind=kind, **info))
    write_json(args.run / 'feasibility_audit.json', dict(training_poses=len(audit), requests=len(records), zero_target_error=parity, records=records, summary={kind: dict(requests=sum((r['kind'] == kind for r in records)), unachieved_fraction=float(np.mean([r['unachieved'] for r in records if r['kind'] == kind])), strict_unachieved_fraction=float(np.mean([r['strict_unachieved'] for r in records if r['kind'] == kind])), position_error_p95_mm=float(np.percentile([r['position_error_m'] * 1000 for r in records if r['kind'] == kind], 95)), orientation_error_p95_deg=float(np.percentile([r['orientation_error_deg'] for r in records if r['kind'] == kind], 95))) for kind in sorted({r['kind'] for r in records})}, limitation='Local solver/request-realization audit, not proof of global infeasibility, collision-free reachability, or task success.'))
    print('PREPARED', args.run, 'requests', len(records), flush=True)

def check(args):
    env = teacher(args.run, args.device)
    errors = []
    try:
        obs, _ = env.reset(seed=args.seed)
        assert obs.shape == (42,)
        for _ in range(args.steps):
            obs, _, done, truncated, info = env.step(np.zeros(10, np.float32))
            errors.append(float(abs(info['proposed_target'] - info['base_action']).max()))
            assert np.isfinite(obs).all()
            if done or truncated:
                break
        assert max(errors) == 0
        write_json(args.run / 'check.json', dict(status='PASS', steps=len(errors), zero_residual_target_error=max(errors), bundle_sha256=sha256(args.run / 'manifest.json'), scope='Zero residual preserves native ACT proposed joint commands exactly; finite 42D observations and 10D actions.'))
    finally:
        env.close()

class Callback(SaveTeacher):

    def _on_step(self):
        super()._on_step()
        for info in self.locals['infos']:
            with (self.output / 'ik_steps.jsonl').open('a') as f:
                f.write(json.dumps(dict(timesteps=self.num_timesteps, **info['cartesian_ik'])) + '\n')
        return True

    def validate(self, checkpoint):
        folder = self.output / 'validation'
        folder.mkdir(exist_ok=True)
        target = folder / f'{self.num_timesteps:09d}.json'
        command = [sys.executable, str(Path(__file__).resolve()), 'evaluate', '--run', str(self.output.parent), '--residual', str(checkpoint / 'residual.zip'), '--output', str(target), '--device', self.device]
        self.status('validating', checkpoint=str(checkpoint))
        with target.with_suffix('.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        self.record_validation(json.loads(target.read_text()), checkpoint, target)
        self.status('training', best=self.best)

def evaluate(args):
    report = json.loads((SUITE / 'manifest.json').read_text())
    assert report['role'] == 'development_validation'
    for name, key in [('model.mjb', 'model_sha256'), ('states.npz', 'states_sha256')]:
        assert sha256(SUITE / name) == report[key]
    contract = json.loads(args.residual.with_name('contract.json').read_text())
    assert contract['bundle_sha256'] == sha256(args.run / 'manifest.json')
    assert contract['residual_sha256'] == sha256(args.residual)
    policy = ResiPPPO.load(args.residual, device='cpu')
    rows = []
    base = None
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    traces = args.output.parent / (args.output.stem + '_traces')
    traces.mkdir()
    for i, case in enumerate(report['cases'][:args.case_limit] if args.case_limit else report['cases']):
        scene = VisualScenarioEnv(SUITE, i)
        env = teacher(args.run, args.device, scene) if base is None else CartesianResidualEnv(scene, base, args.run, args.run)
        base = env.base
        try:
            obs, _ = env.reset(seed=args.seed)
            w = scene._ensure_world()
            states = [capture_state(w.model, w.data)]
            ik = []
            actions = []
            baselines = []
            requested = []
            for step in range(report['deadline']):
                action = policy.predict(obs, deterministic=True)[0]
                obs, _, done, truncated, info = env.step(action)
                states.append(capture_state(w.model, w.data))
                ik.append(info['cartesian_ik'])
                actions.append(action)
                baselines.append(info['base_action'])
                requested.append(info['requested_pose'])
                if done or truncated:
                    break
            row = dict(case=case['id'], appearance=case['family'], success=info['is_success'], failure=info['failure'], steps=step + 1, ik=ik)
            rows.append(row)
            np.savez_compressed(traces / (case['id'] + '.npz'), states=states, bin_position=w.model.body_pos[w.box_body], pose_residuals=actions, base_actions=baselines, requested_poses=requested)
            print(case['id'], row['success'], row['failure'], flush=True)
        finally:
            env.close()
    write_json(args.output, dict(controller='cartesian_residual_mean', rows=rows, successes=sum((r['success'] for r in rows)), by_appearance={g: dict(episodes=sum((r['appearance'] == g for r in rows)), successes=sum((r['success'] for r in rows if r['appearance'] == g))) for g in ('nominal', 'randomized')}, bundle_sha256=sha256(args.run / 'manifest.json'), suite_sha256=sha256(SUITE / 'manifest.json')))

def train(args):
    report = json.loads((args.run / 'check.json').read_text())
    assert report['status'] == 'PASS' and report['bundle_sha256'] == sha256(args.run / 'manifest.json')
    output = args.run / args.name
    output.mkdir(exist_ok=False)
    write_json(output / 'execution.json', dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, source_sha256={str(p.relative_to(REPO)): sha256(p) for p in [Path(__file__), REPO / 'lerobot-tabletop/learning/cartesian_residual.py', REPO / 'lerobot-tabletop/learning/residual_ppo.py', REPO / 'lerobot-tabletop/learning/residual_task.py']}, differences_from_joint_baseline=['10D normalized pose residual versus 6D joint residual', '42D observation: same privileged state plus 10D ACT pose target', 'weighted local IK, orientation length 0.03 m/rad; no smoothing', 'physical exploration differs across action representations'], unchanged=['frozen visual ACT 60k + TE .01', '30 Hz', 'reward, termination and training reset distribution', 'SB3 PPO settings, reward normalization and timeout bootstrap']))
    vector = DummyVecEnv([lambda: Monitor(teacher(args.run, args.device))])
    vector.seed(args.seed)
    normalized = VecNormalize(vector, norm_obs=False, norm_reward=True, clip_reward=5, gamma=0.999)
    try:
        policy = make_ppo(normalized, steps=2048, epochs=50, seed=args.seed, init_logstd=-1)
        policy.set_logger(configure(str(output), ['stdout', 'csv', 'json']))
        callback = Callback(output, args.save_every, eval_every=args.eval_every, suite=SUITE, device=args.device, seed=args.seed)
        policy.learn(total_timesteps=args.total_timesteps, callback=callback)
    finally:
        normalized.close()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'check', 'train', 'evaluate'])
    p.add_argument('--run', type=Path, default=DEFAULT)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=20261126)
    p.add_argument('--steps', type=int, default=90)
    p.add_argument('--name', default='pilot-original-noise-20k')
    p.add_argument('--total-timesteps', type=int, default=20480)
    p.add_argument('--save-every', type=int, default=10000)
    p.add_argument('--eval-every', type=int, default=10000)
    p.add_argument('--case-limit', type=int)
    p.add_argument('--residual', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    a.run = a.run.resolve()
    torch.set_num_threads(4)
    if a.total_timesteps < 4096:
        p.error('At least 4096 transitions required')
    if a.save_every <= 0 or a.eval_every <= 0:
        p.error('Save and evaluation intervals must be positive')
    globals()[a.command](a)
if __name__ == '__main__':
    main()
