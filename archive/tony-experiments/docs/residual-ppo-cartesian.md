# Cartesian residual PPO: first SO-101 experiment

The experiment keeps visual ACT checkpoint 60k frozen with temporal ensembling 0.01, but moves the residual from individual joint targets into full gripper-pose targets. The original joint-space experiment and its outputs are preserved.

## Controller

1. ACT provides its current six native joint targets after temporal ensembling.
2. Forward kinematics on the archived MuJoCo model converts the actuator-limited target to world XYZ, the first two rotation-matrix columns (six coordinates), and gripper percent.
3. The 10-dimensional Gaussian residual is added in normalized pose space with scale 0.1. Pose normalization comes only from FK of applied targets in the 45 training demonstration families.
4. Gram-Schmidt converts the corrected rotation coordinates into a valid rotation matrix. Degenerate inputs are flagged and fall back to the baseline arm command.
5. Local weighted damped IK, seeded at ACT's target, returns joint targets within joint/actuator position limits. It uses MuJoCo Jacobians and a scratch MjData, not a separately calibrated URDF. Its objective weights position in metres, orientation with a 0.03 m/rad length scale, and displacement from ACT's joint target with 0.001 m/rad regularization. Up to 24 iterations, line search, and a maximum 0.1 rad numerical update per iteration are used. That numerical update limit is not a physical joint-velocity bound.
6. Existing position actuators, reward computation, contact detection, resets and camera pipeline execute those targets. A zero residual bypasses IK and preserves ACT's proposed native targets exactly.

The paper's full-pose action semantics are approximated, not its entire system. Privileged input remains the original 32 state values; the ACT-target feature expands from six joint values to ten pose values (42 total). This isolates the action adapter more than changing observations to the paper's end-effector velocities at the same time. There is no input/output smoothing or new reward shaping. Normalized exploration settings match the old run, but physical exploration magnitudes cannot be equated across action representations.

## Reuse and differences

Reuse: frozen LeRobot ACT/preprocessing/TE, existing training and validation scenes, contact and task-success detection, SB3 PPO model/settings, checkpoint infrastructure and reward normalization. IK uses the exact existing MuJoCo model and native Jacobian routines with a small weighted least-squares solver. LeRobot's Placo adapter was inspected, but Placo and a matching URDF were unavailable in this installation. No new kinematics dependency or alternate robot model was installed.

The original sparse reward, collision penalty, 30 Hz timing, 900-step deadline and SB3 timeout bootstrapping are unchanged intentionally. This experiment is not also a reward ablation.

## Request-realization measurements

`cartesian_ik` records requested and IK-achieved poses, position/orientation discrepancy, strict and loose tolerance flags, joint-limit activity, numerical step limiting, iterations, solve time, gripper clipping, joint correction, requested translation/rotation-coordinate magnitude, and actual positional tracking error after execution. Training logs every step to `ik_steps.jsonl`; validation includes per-step IK records and full trajectory snapshots.

- Working tolerance: 2 mm position or 5 degrees orientation.
- Strict measurement tolerance: 0.5 mm position or 1 degree orientation.

These are reporting thresholds, not proven grasp tolerances. `unachieved` is not proof of global physical infeasibility. A local solver compromise, joint limit or numerical iteration budget can all contribute. Actual actuator tracking error is separate from the IK target-realization error. Collision-free endpoints/paths are not guaranteed by IK; the unchanged environment contact rules still terminate forbidden contacts.

Initial audit: 180 poses sampled across training demonstrations, 3,600 requests comprising +/-5 mm world-axis translations, +/-5 degree world-axis rotations, and normalized Gaussian samples at log std -1. The Gaussian subset has 3.96% working-tolerance misses and 49.58% strict-tolerance misses. Many pure orientation requests are only partially realized; consult continuous errors rather than reporting only the generous 5-degree threshold. No held-out validation/test demonstrations were used to fit pose normalization.

## Verification and run

Six new tests verify zero-command/state preservation, reachable target recovery, large-request reporting and joint limits, rotational Jacobian coordinates, rotation encoding/degeneracy, and 10-action PPO updates plus save/load. Seven existing PPO tests pass. A 90-step rendered zero-residual check preserves ACT proposed targets with exactly zero error. A saved zero-initialized Cartesian policy completes validation case source01_variant0; this is an integration check, not a success-rate estimate.

Bundle: `outputs/residual-ppo/cartesian-physical-v1-60k/`.
First pilot: `pilot-original-noise-20k/`, 20,480 transitions, same 2,048-step rollouts and 50 PPO epochs as the previous baseline. Save and validate at update boundaries around 10k and 20k, and validate the final policy, using the frozen 20-case validation suite. The final test suite is untouched. `best.json` selects among evaluated learned checkpoints; it does not certify improvement over ACT-only. The zero-initialized policy is also retained.

The pilot runs as user service `enph576-cartesian-residual-pilot-20k.service` with a sleep inhibitor. Main log: `outputs/residual-ppo/cartesian-physical-v1-60k/pilot-original-noise-20k.log`. `status.json`, training episode logs and checkpoint/validation outputs live inside the pilot directory. No previous run is resumed or overwritten.

Commands (from repository root with the lerobot environment):

```bash
# Bundle already prepared; these are reference commands.
python lerobot-tabletop/train_cartesian_residual.py check
python lerobot-tabletop/train_cartesian_residual.py train \
  --total-timesteps 20480 --name NEW_UNIQUE_RUN_NAME
```

Do not launch a duplicate while the pilot service is active. For future preparation use a new `--run` directory; `prepare` refuses to overwrite a bundle.
