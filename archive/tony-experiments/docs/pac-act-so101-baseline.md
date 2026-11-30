# PAC-ACT baseline on SO-101

Purpose: establish whether the paper's method learns on our existing SO-101
pick-and-place task before introducing independent modifications. This is a
task adaptation, not a reproduction of the authors' published success rates.

## Sources and precedence

- Paper: https://arxiv.org/html/2607.09590v2 (23 November 2026).
- Public implementation: https://github.com/fslee2/PAC-ACT
- Audited repository head: `1a8c9db3c551ce776091bff6203746b439219c78`.
- Local reference snapshots: `outputs/act-ppo/pac-act-faithful/reference/`.

Use the paper's mathematical method when the released launcher disagrees.
The released `train_action_actfinalstep.py` constructs `SingleStepACTWrapper`,
which selects only the eighth action and advances one environment step. The
paper executes all eight sequentially and sums their rewards. The latter is
the baseline here. The paper specifies inter-chunk discount `gamma**c`.
Do not silently copy the launcher's one-step discount semantics.

The public repository excludes its original data/checkpoints. Our existing
ACT checkpoint supplies initialization; no original-task assets are needed.

## Algorithm settings to restore

| Component | Baseline |
|---|---|
| Initialization | Existing visual ACT60k and its exact processors |
| Action prediction / execution | Predict100; execute first8 sequentially; no TE |
| Gaussian coordinates | Physical servo radians, including gripper servo angle |
| Exploration | Independent diagonal Gaussian; initial log sigma -5.5 |
| Actor | Train complete inference-path ACT, not decoder only |
| VAE | Disable unused posterior; retain checkpoint-equivalent zero-latent inference |
| Critic | Independent copied ACT image/state encoder, pooled features, 256-unit value head |
| Critic inputs | Same images and joint states as actor; no privileged simulator input |
| Actor / covariance LR | 1e-6 / 1e-6 |
| Critic encoder / head LR | 1e-5 / 1e-5 |
| Epochs / effective minibatch | 8 / 32 |
| Gamma / GAE | .99 per primitive tick; gamma**actual_duration between chunks; lambda .95 per chunk |
| PPO clip / value / entropy | .2 / .5 / .001 |
| Adjacent-policy KL loss | Coefficient3 |
| Frozen behavior prior | Coefficient2 times squared physical chunk-mean distance in reward |
| Additional BC loss | None |
| Hard KL early stopping | Disabled; retain KL loss and PPO clipping |
| Gradient clipping | Original global norm cap.5 |
| Critic-only warmup | None |
| Correlated noise / jerk loss | Neither |

The current full actor is larger than the paper's256-wide model. Preserve our
pretrained architecture rather than claiming a newly initialized256-wide model
has the same BC prior. Preserve640x480 images and30Hz, matching our dataset.
Consequently8 actions span.267s here, rather than.8s at the authors'10Hz.
This timing difference is explicit; do not silently replace8 with24 or rescale
gamma/lambda in the baseline. Those become separate subsequent experiments.

## Hardware and collection

Target the paper's16 independent environments, with single-observation network
microbatches so rollout and update likelihoods use matching numerical paths.
Probe memory before launching:64 chunks per environment gives1024 observations,
about1.76GiB of uint8 image storage before other buffers.64 is an explicit
engineering choice because the paper does not identify a reproducible rollout
length. Do not substitute the released launcher's different wrapper semantics.

Keep our current training layouts, appearance variation and50 source motions;
these define our task. They differ from the authors'800-trajectory dataset and
training distribution. Never train on validation resets or final test cases.

## Necessary task reward adaptation

The paper's main reward is task-specific contact milestones, not our previous
potential-only stage shaping. Use an explicit pick-and-place mapping: one-time
grasp/lift/above-bin milestones and successful released, settled placement.
No repeated hover bonus. Retain the published action-change penalty. Record
the exact milestone amounts, time cost and collision cost in the run contract;
these are task adaptations, not published SO-101 hyperparameters.

Before implementation, audit that this mapping cannot farm rewards by cycling
grasp/drop or prefer early collision to timeout. Keep the existing collision
checker and final placement success gate. Do not tune around one failing pose.

## Verification and experiments

1. Unit-check physical action conversion, masked chunk likelihoods, copied
   critic features, and zero privileged-state dependence.
2. Verify every intended actor/critic/std parameter is optimized and frozen
   baseline weights remain unchanged. Verify exact save/reload predictions.
3. Verify one update against the paper's clipped PPO + KL objective on the same
   saved minibatch, and audit task reward transitions on synthetic trajectories.
4. Profile the full16-environment memory path; document any hardware reduction.
5. Run a short20k-transition pilot with a same-horizon frozen ACT baseline.
   Count primitive transitions, chunk decisions and actual optimizer updates.
6. Evaluate the unchanged20-case validation suite, tracking grasp, lift,
   collision-free placement and motion. Final tests remain untouched.
7. Repeat promising results before claiming a gain. Change one documented
   component at a time from this baseline, not several unexplained defaults.

## Implementation status and practical assessment budget

`train_pac_act.py` now provides isolated preflight/training entry points using
`learning/pac_act_policy.py` and `learning/pac_act_task.py`. Seven new unit tests
pass. The16-environment integration preflight passed960primitive ticks and32
optimizer updates: zero privileged-input dependence, zero copied-encoder
feature error, zero rollout/microbatch likelihood error, servo error<7e-8rad,
and exact save/reload predictions. All actor/critic/std branches updated.

The task adaptation pays grasp2, lift4, above-bin8 once each; placement12;
forbidden contact/off-table-12; time cost.005/tick; published action-change
cost.01*L2 radians. Repeated grasp/drop and hover cannot repeat bonuses.
These remain explicitly SO101 reward choices, not published task parameters.

The 16-environment profile stopped after one full rollout and update at 8,070
primitive transitions. It measured 10.7 primitive transitions/sec including the
PPO update, without validation. PPO reported that 94% of sampled probability
ratios were outside the clip interval. The frozen ACT baseline grasped in 12/20
cases and placed in 6/20. A physics replay reproduced every recorded outcome.

The first-update diagnostic reused one fresh on-policy minibatch across actor
learning rates. Exact mean chunk KL after one Adam step was 20.80 at `1e-6`,
1.88 at `3e-7`, and 0.21 at `1e-7`. This measures update size before a longer
run can confound the result with changed rollouts. It does not measure pickup.

The next local screen uses `--actor-lr 5e-8`, seed 22, four training environments,
32 chunks per environment, minibatches of 32, eight PPO epochs, and a budget of
8,000 primitive transitions. It retains the 8-action horizon, exploration variance,
reward, and global gradient clipping. Validation records grasp, lift, above-bin,
placement, and collision outcomes. The matched `1e-6` arm should use this same
short-run geometry. Repeat a promising result with both rates on the same backend
and another training seed before concluding that it generalizes.

The isolated microbatch benchmark compared sizes 1, 2, 4 and 8 with effective
minibatch 32. Backward throughput improved, but gradients changed with batch
shape. Both the profile and the short screen retain microbatch 1.
