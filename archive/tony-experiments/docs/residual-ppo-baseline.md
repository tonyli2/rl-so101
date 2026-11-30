# Residual PPO baseline: conversation handoff

## Decisions (2026-11-26)

The first experiment reuses the **60k checkpoint** from
`outputs/train/act-physical-v1-visual-100k/checkpoints/060000/pretrained_model`.
ACT is frozen, in evaluation mode, with temporal ensembling coefficient 0.01
and one action executed per prediction at 30 Hz. No BC retraining is required
to change temporal ensembling, but this experiment keeps it enabled.

The teacher consists of visual ACT plus a simulator-state residual policy.
PPO trains the residual actor and critic, never ACT. The residual receives
joint positions/velocities, cube pose/velocity, bin pose, and the actual current
ACT target after ensembling. It does not receive images, time, previous actions,
handcrafted relative features, or extra recurrent state. ACT's ensemble history
makes this feedforward observation an approximation to full controller state.

Follow ResiP's released model: separate two-hidden-layer 256-unit ReLU actor
and critic; zero-initialized linear mean head without bias; fixed diagonal
Gaussian standard deviation exp(-1); residual scale 0.1 in a fixed normalized
action space. No tanh, additional residual bounds, smoothing, or residual penalty.
Existing physical actuator limits still apply. Corrections offset the current
ACT target and do not accumulate.

The original paper predicts end-effector poses; our six targets are five joint
angles in degrees and gripper opening in percent. ACT preprocessing remains
untouched; the residual has a separate fixed min/max adapter fitted to training
sources only. Preserve provenance and inspect physical correction scales.

Sparse task reward: +1 once for a released cube wholly inside the bin and
settled for 0.5 seconds; -1 and termination for forbidden self/upright/curtain
contact; otherwise zero. Cube off the table terminates with zero; the existing
30-second deadline is a truncation. Collision takes precedence over placement.
Reuse existing collision and placement code. Collision handling is our task
adaptation, not a claim about the paper's reward.

Randomize cube/bin positions using collection's existing visibility/reachability
sampler. Draw valid arm starts from training episodes only. Exclude held-out
source families (not just their appearance variants). Keep nominal appearance
and physics; no new curriculum, disturbances, or domain randomization initially.
Validation and final test scenarios are not training reset pools.

Use the released ResiP PPO settings as the starting reference: actor LR 3e-4,
critic LR 5e-3, 50 update epochs, gamma .999, GAE lambda .95, clip .2,
gradient norm 1, KL target .1, entropy coefficient zero, normalized advantages
and discounted returns/rewards, cosine schedule and no residual L1/L2 penalty.
Hardware forces a smaller collection batch than their 1024-environment run.
At 30 Hz gamma .999 discounts a reward 30 seconds away to about .41.

## Interpretation and later distillation

ACT BC predicts action chunks. TE averages overlapping predictions at inference.
PPO needs sampled correction log probabilities; its clipping concerns probability
ratios, not physical corrections. The critic regresses to estimated returns;
GAE uses TD errors to estimate advantages. Collect with fixed weights, update
actor/critic on that batch, then collect fresh experience.

After the teacher improves, generate trajectories pairing camera/joint inputs
with its **applied combined actions**, including clipping. Train a separate vision
student by supervised BC. The student architecture, dataset size, appearance
augmentation, and real/synthetic mixture are deliberately deferred. The student
can absorb the combined behavior without retaining a separate residual module.

ResiP uses a state-based base and residual teacher, then vision distillation.
Its main base is diffusion; an ACT ablation on low-randomness one-leg assembly
starts slightly worse and catches up during residual training. This is evidence
for the method, not a guarantee for our visual ACT/TE hybrid or sim-to-real.
Teacher performance can exceed student performance substantially.

## Corrections to earlier discussion

- LeRobot's one decoder layer is intentional: original ACT selects the first
  decoder layer output despite constructing seven. This was not a user mistake.
- Hard residual bounds, learned exploration, extra observation history, smaller
  learning rates, five update epochs, curricula, and physics perturbations were
  earlier suggestions; they are not part of this first baseline.
- Simulator reward/state access does not mean deployable access to object poses.
- Visual replication and measured wrist extrinsics remain open sim-to-real work.

## Implementation / verification

Entry point: `lerobot-tabletop/train_residual_ppo.py`. It uses Stable-Baselines3
for PPO rather than reimplementing optimization. The ResiP model/init and separate
actor/critic rates are adapted in `learning/residual_ppo.py`. This is a documented
port, not a bit-identical reproduction of their PPO trainer (including reward
normalization, scheduler/warmup, rollout sizing, and truncation handling).

Before long training: prepare training-only artifacts; verify zero residual,
frozen ACT, resets, substep collision detection, reward/terminal semantics,
normalization and sampled-action likelihoods; run a short optimizer check and
benchmark real rendering/inference. This setup does not launch a long run automatically.
Choose full budget from measured throughput. Compare ACT, teacher and student
on paired validation starts; reserve final tests for final reporting.

## Sources

- [ResiP paper](https://arxiv.org/html/2407.16677v2)
- [Model](https://github.com/ankile/robust-rearrangement/blob/main/src/models/residual.py)
- [Actor config](https://github.com/ankile/robust-rearrangement/blob/main/src/config/actor/residual_diffusion.yaml)
- [PPO config](https://github.com/ankile/robust-rearrangement/blob/main/src/config/base_residual_rl.yaml)

## Commands

Run from the repo root with the `lerobot` environment active:

```bash
python -m pip install -r lerobot-tabletop/requirements-residual.txt
python lerobot-tabletop/train_residual_ppo.py prepare --output outputs/residual-ppo/physical-v1-60k
python lerobot-tabletop/train_residual_ppo.py check --run outputs/residual-ppo/physical-v1-60k --steps 90
# Explicit short optimization check, not the full experiment:
python lerobot-tabletop/train_residual_ppo.py train --run outputs/residual-ppo/physical-v1-60k --total-timesteps 256 --rollout-steps 128 --epochs 2 --name integration-check
```

The check writes its own report and does not update the actor. Existing runs are
never overwritten or silently resumed. No final-test suite is loaded by training.

Validation command (runs a saved teacher on the existing paired suite; does not
use reward normalization at inference):

```bash
python lerobot-tabletop/train_residual_ppo.py evaluate \
  --run outputs/residual-ppo/physical-v1-60k \
  --residual outputs/residual-ppo/physical-v1-60k/integration-check/checkpoints/final/residual.zip \
  --output outputs/residual-ppo/physical-v1-60k/integration-check/validation.json
```

Do not interpret an integration-check checkpoint as a trained task policy.
The CLI currently evaluates explicitly after training rather than automatically
running validation inside the training loop. Student dataset generation and
distillation are deferred until the teacher improves.

## Initial verification results

- Installed SB3 2.7.1 without replacing existing Torch/LeRobot dependencies.
- Prepared 45 training-source starts; five held-out source families excluded.
- Five focused tests pass: affine corrections, constant features, Gaussian
  likelihood/update/save-load behavior, collision precedence, and reset callbacks.
- GPU parity check: 90 steps, identical recorded image inputs, unchanged ACT;
  maximum target difference 0.000000954 and joint difference 0.00000191 native
  units. Initial integration states match exactly. Separate GPU renders can
  differ by one pixel intensity level; independent image-feedback trajectories
  need not be identical. Algebraically equivalent correction addition avoids
  rounding the baseline through a normalization/denormalization round trip.
- A real 256-transition collection/update/checkpoint integration run completed
  with two update epochs per batch (a test override, not the 50-epoch baseline).
  ACT's digest remained unchanged at save time. This is not a task-success result.
- Logs: `outputs/residual-ppo/physical-v1-60k/integration-check/`.
  Zero-residual report: `outputs/residual-ppo/physical-v1-60k/check.json`.
- Lint checks pass for the four new Python files.

Remaining: longer exploration-success check across starts; final environment
count/rollout size and full transition budget; optional automatic validation
scheduling. No full baseline, validation rollout sweep, teacher dataset export,
or vision-student distillation has been run by this implementation step.

## Exploration preflight

```bash
python lerobot-tabletop/train_residual_ppo.py preflight \
  --run outputs/residual-ppo/physical-v1-60k --episodes 20
```

This samples 20 training layouts/arm starts, with an ACT-only control and an
initial-Gaussian exploratory rollout from each identical physical state. Neither
policy is updated. Independent GPU images may differ slightly. Each completed
rollout writes a JSON outcome and numeric state/action trace immediately under
`exploration-preflight/`; `summary.json` is written on successful completion.
No validation or final-test scenarios are loaded.

Completed first preflight (seed 20261126, about 10.8 minutes):

| Condition | Successes | Timeouts | Forbidden collisions |
|---|---:|---:|---:|
| Frozen 60k ACT + TE, zero residual | 9/20 | 8 | 3 |
| Same starts, initial Gaussian exploration | 0/20 | 15 | 5 |

Both policy digests stayed unchanged. All 20 pairs had identical physical reset
states and bin positions; no held-out scenarios were used. Initial physical
exploration standard deviations were [1.636, 2.494, 2.676, 1.550, 3.491] degrees
for the five joints and 1.369 percentage points for the gripper. This is a small
initialization check, not a trained-policy or generalization result. Zero sampled
successes does not prove learning impossible, but provides no positive placement
rewards in this sample. Recommendation: test a smaller fixed exploration std on
the same paired seeds before spending a long sparse-reward training budget;
this changes an exploration hyperparameter, not the residual architecture.
No exploration/training defaults have been changed on the basis of this check.
Report and per-episode replay traces:
`outputs/residual-ppo/physical-v1-60k/exploration-preflight/summary.json`.

## Smaller-noise follow-up

Repeated the same 20 training starts at two smaller fixed standard deviations.
Saved ACT-only controls were reused, with exact integration-state/bin-position
and source-family assertions on every new reset. No optimizer steps occurred.

| Condition | Placement successes | Timeouts | Collisions |
|---|---:|---:|---:|
| ACT-only control | 9/20 | 8 | 3 |
| Original log std -1 | 0/20 | 15 | 5 |
| Log std -2 | 2/20 | 14 | 4 |
| Log std -3 | 9/20 | 8 | 3 |

Recommend **`--init-logstd -3` for the first PPO learning run**. This changes only
fixed exploration magnitude; residual scale .1 and architecture stay unchanged.
The CLI default remains -1 to preserve the published-reference configuration;
pass the recommendation explicitly. The flag now works for both `train` and
`preflight`, is recorded in execution metadata, and survives checkpoint reload.
Six focused tests pass, including nondefault-std serialization.

At -3, physical standard deviations are approximately
[.221, .338, .362, .210, .472] degrees for the five arm joints, and .185 gripper
percentage points. Both ACT and residual weights remained unchanged. Matching
aggregate success does not mean identical successful episodes or establish
statistical equivalence. This clears the exploratory-success preflight only;
it is not a trained-policy or held-out performance result. Validation/test suites
remain untouched, and full training has not started.

Reports:
`outputs/residual-ppo/physical-v1-60k/exploration-preflight-logstd-minus2/summary.json`
and
`outputs/residual-ppo/physical-v1-60k/exploration-preflight-logstd-minus3/summary.json`.

## User-directed original-noise PPO pilot

The user correctly noted that initial random corrections failing does not imply
a learned residual must fail. At their direction, ran actual PPO with the original
fixed log std -1, without adopting the smaller-noise recommendation as a gate.

Run: `outputs/residual-ppo/physical-v1-60k/pilot-original-noise-20k/`.
Collected 20,480 transitions in ten batches of 2,048, one environment, 50 update
epochs, published-reference actor/critic rates and cosine schedule. Saved every
4,096 transitions and a final checkpoint. Training produced 1 success in 47
exploratory episodes, with 24 forbidden-contact terminations. ACT stayed frozen.

Evaluated the final learned mean (no sampled noise) on all 20 validation cases,
and reran ACT-only through the identical evaluator. Every pair's initial
integration state and bin position matched exactly. Both terminate on forbidden
contact and use the existing released/settled placement criterion.

| Appearance | Fresh ACT-only control | Learned residual teacher |
|---|---:|---:|
| Nominal | 4/5 | 2/5 |
| Randomized | 9/15 | 7/15 |
| All | 13/20 | 9/20 |

No new successes; regressions on source01 variants 0/1/3 and source19 variant 0.
Both controllers collided in the four source16 cases. The fresh baseline's
appearance breakdown differs from the older cached batch-3 evaluation, so the
paired control above is the comparison to use.

This short single-seed pilot did not improve validation success. It does not
establish convergence, isolate noise as the cause, or prove smaller-noise PPO
would learn better. Validation contains five physical starts with correlated
appearance variants. Final-test scenarios remain unused.

Details: `pilot-original-noise-20k/report.md` and `comparison.json`. Episode logs,
optimizer metrics, checkpoints, and exact validation state/action traces are
preserved in that run directory. The training CLI now records every terminal
episode, and evaluation supports `--zero-residual` for a matched ACT-only control.

## Longer original-noise experiment (launched)

The user requested a longer original-noise run to measure learning over fresh
rollouts. This is a fresh zero-mean residual over frozen 60k ACT + TE, **not**
continuation with the short pilot's exhausted learning-rate schedule.

- Target: 200,704 transitions (98 complete batches of 2,048), fixed log std -1.
- One environment, 50 PPO epochs, unchanged rewards/layout/appearance/physics.
- Cosine schedule spans the full target budget.
- Checkpoint and validation thresholds every 20,000 transitions, performed at
  the next completed PPO update boundary; final validation also runs at the end.
- Validation is a subprocess while training pauses, preserving the parent
  simulator, TE history and RNG streams. It saves nominal/randomized results,
  per-case state/action traces and a validation learning curve.
- Reuses the verified 13/20 ACT-only validation control as the zero-step baseline.
- `best.json` selects highest validation success, retaining the earlier checkpoint
  on ties. The unmodified initial policy remains eligible if training regresses.
- Final-test scenarios are never used by the training callback.
- Seven focused tests pass, including post-update callback timing, checkpoint
  serialization, final validation and best-checkpoint selection.

Run directory: `outputs/residual-ppo/physical-v1-60k/original-noise-200k/`.
Main log: `outputs/residual-ppo/physical-v1-60k/original-noise-200k.log`.
User service: `enph576-residual-original-200k.service`, running under
`systemd-inhibit --what=sleep --mode=block`.

```bash
systemctl --user status enph576-residual-original-200k
tail -f ~/code/enph576/outputs/residual-ppo/physical-v1-60k/original-noise-200k.log
```

`status.json` reports training/validation/completion; `validation_curve.jsonl`
records the success curve; `validation/` holds per-checkpoint results and logs.
If validation fails, training stops with a saved checkpoint and a failure status.
This is ordinary training-process automation, not a scheduled chat monitor.
