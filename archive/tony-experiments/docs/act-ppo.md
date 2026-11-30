# Direct ACT chunk-PPO

This experiment updates the visual ACT policy itself. The existing Cartesian
residual experiment, datasets, simulator scene, and other contributors' files
are unchanged. Entry point: `lerobot-tabletop/train_act_ppo.py`.

## Architecture and defaults

- Start from the existing physical-v1 visual ACT **60k** checkpoint, identified
  by the frozen `outputs/residual-ppo/physical-v1-60k/manifest.json`.
- Actor: LeRobot ACT, two 640×480 RGB views and six joint/gripper observations.
  Preserve its 100 predicted actions and execute the first **24** at **30 Hz**:
  **0.8 simulated seconds between replans**.
  **No temporal ensembling**, in training, deployment exports, or comparisons.
- ACT supplies Gaussian means in the checkpoint's normalized absolute-action
  coordinates. Learn diagonal log standard deviations, initially **−5.5**,
  bounded to [−8, −1]. This is a starting setting, not a calibrated optimum.
- Default `--train-scope all`: train the inference-path ACT weights, keeping
  the unused VAE posterior frozen. The original zero-latent projection is
  retained. `--train-scope decoder` is an optional restricted-update experiment.
- Actor remains in evaluation mode **with gradients enabled**. This disables
  dropout and posterior sampling; it does not freeze ACT.
- Independent asymmetric critic: copy the pretrained ACT visual backbone and
  Transformer encoder, remove the decoder and VAE posterior, and mean-pool its
  encoder output. Fuse this with a 128D ReLU embedding of the normalized 40D
  privileged simulator observation (physical state, elapsed time, dwell, and
  previous applied controls). A new 256→256→1 ReLU head predicts value. Actor
  and critic have independent weights; privileged state never enters the actor.
- Fixed BC reference: frozen copy of the original ACT, without TE.
- Actor mean LR 1e-9 (selected by consistent-microbatch verification), transferred critic encoder LR 1e-5, new critic fusion/head
  LR 1e-4; log-standard-deviation LR 3e-6; 4 PPO epochs. Effective batch size **32**, accumulated with
  **single-observation microbatches**, and **128 chunk decisions** per rollout.
  One critic-only warmup update. Gamma .999 per elapsed control tick (full
  chunk discount ≈.9763), GAE lambda .95 per chunk. No reward normalization.
  PPO clip .2, value coefficient .5, entropy coefficient .001, gradient norm
  limit .5, and KL stopping target .02. No extra direct BC loss.
- SB3 2.7.1 supplies distributions, minibatching, vector environments, logging,
  callbacks and checkpoint serialization. Collector/update adaptations handle
  primitive-step counting, variable durations, suffix masks and regularizers.

The uint8 buffer and microbatches target the RTX 3070 / 16 GB host.
128 two-camera chunk-boundary observations occupy about 225 MiB before overhead.
This is at most 3,072 primitive transitions per collection/update cycle, usually
several episodes. Shuffling and effective-batch advantage normalization reduce
small-batch noise but do not make a single-environment rollout independent.
Actor/critic and exploration settings are starting values, not tuned optima.

## Reward and episode semantics

Task success is the existing `EvaluationEnv.placement_valid` condition: whole
cube inside bin, released, nearly stationary for 0.5 s. Forbidden self/upright/
curtain contact terminates with −1; successful placement terminates with +1;
cube off table terminates with 0. Deadline remains 900 primitive ticks (30 s).
Contacts are latched at physics substeps, and chunk execution stops at the
next control-tick boundary. Rendering occurs only at chunk boundaries.

Shaping borrows [robosuite PickPlace's stages](https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/environments/manipulation/pick_place.py):
reach .1, bilateral finger-contact grasp .35, lift .5, hover .7. Clearance is
adapted to the small bin; robosuite's much higher lift target is not copied.

**Deliberate adaptation:** use the maximum stage as a potential Φ, and add
`gamma**actual_duration * Φ(next) - Φ(current)` per chunk. True terminal
potential is zero; time-limit truncation retains its potential and bootstraps.
This avoids repeatedly paying the policy to hover. It is not a verbatim copy
of robosuite's per-step reward. Success is always reported independently.

The current configuration also subtracts the PAC-ACT public-code smoothness
penalty on **every executed 30 Hz tick**, including chunk boundaries:

`penalty = smoothness_weight * 0.1 * ||applied_control_t - applied_control_(t-1)||₂`

`--smoothness-weight` defaults to **0.1**, giving an effective coefficient .01.
All six controls are clipped actuator targets in **radians**, including the
gripper's servo angle. Degrees and gripper percentages are not mixed in this
norm. The previous target is initialized from the reset state's controls, is
carried across chunks, and is included in the critic input. Unexecuted suffixes
incur no penalty. Tick rewards and penalties are summed without within-chunk discounting.

This is a **reward penalty entering PPO returns and its policy loss**, as in
PAC-ACT's public environment, rather than a separate supervised smoothing loss.
Its default coefficient comes from that code, not a claim that it is optimal
for the SO-101. `--smoothness-weight 0` disables it; `--sparse-only` disables
both progress shaping and smoothness while retaining the BC constraint.

Source: [PAC-ACT action-change penalty](https://github.com/fslee2/PAC-ACT/blob/main/rl_act/env_chunk_ppo.py#L446-L448).

Following PAC-ACT, add a frozen-reference squared-mean-distance reward penalty
(coefficient 2, sum over the executed normalized action coordinates) and a
differentiable empirical adjacent-policy KL loss (coefficient 3). PPO clipping
is .2 and KL early-stop target .02. These values require subsequent tuning.

The earlier implementation additionally differentiated a frozen-reference
mean-distance BC term directly in the actor loss. That was an additional
constraint, not a required correction to PAC-ACT. It has now been removed.
The frozen-reference reward penalty and adjacent-policy KL loss remain.

Task rewards and smoothness costs are summed **without discounting inside the
chunk**, following the paper's aggregation. Between chunk decisions we retain
`gamma**actual_duration` for GAE, timeout bootstrap and potential shaping;
this is an explicit time-based adaptation, not identical discounting to the
public launcher's gamma .99 per wrapper step. Early termination masks unused
suffixes in saved and recomputed likelihoods. Raw Gaussian draws are retained;
actuator clipping is an environment transform.

## Isolation and reproducibility

Training reuses only the bundle's 45 original training families for arm starts
and its existing collection layout sampler. At resets, sample nominal or one
of the existing visual-randomization profile types with equal probability,
restoring base materials/lights before each reset. No physics randomization.

Validation uses the frozen **20-case development suite**, never as training
resets. The default training command first evaluates **original ACT without TE**
at the same prefix length. Later validation executes the learned Gaussian mean,
without exploration noise. Final test cases are not used by this entry point.
`--case-limit` is solely for integration diagnostics, not a complete score.

Checkpoints include SB3 optimizer state and a native LeRobot `pretrained_model/`
export with normalization processors and TE disabled. Contracts hash scene,
training bundle, BC checkpoint, processors and implementation sources.
They also pin the exact validation cases/seed/horizon and the external bootstrap
reference archive actually used by the reset sampler. Diagnostic subset and
full-suite results cannot be mixed across resume.

Resuming restores weights/optimizer/update counts but resets the simulator;
it does not promise an identical uninterrupted trajectory or RNG stream.
The original BC checkpoint remains a dependency for SB3 reload construction;
native exported ACT deployment uses the exported directory.

## Commands

From `~/code/enph576/lerobot-tabletop`, with `conda activate lerobot`:

```bash
# Full-buffer integration preflight: critic update, actor update, and save/reload.
python train_act_ppo.py preflight \
  --output ../outputs/act-ppo/preflight-micro1-verified

# Pilot; first runs the full no-TE ACT baseline, then periodic validation.
python train_act_ppo.py train \
  --output ../outputs/act-ppo/micro1-pilot-20k \
  --preflight ../outputs/act-ppo/preflight-micro1-verified/checks.json \
  --total-steps 20480 --save-every 10000 --eval-every 10000
```

Step budgets and checkpoint names count **primitive control transitions**,
not chunk decisions. Budgets and intervals round up to completed PPO rollouts;
an early terminal can change the precise checkpoint step number.

Changing code or contract settings requires a new preflight directory. A
preflight checks functionality, not task improvement or exploration adequacy.
Its tiny trained policy is discarded after reload verification.

To evaluate a saved checkpoint, use the same contract settings as training:

```bash
python train_act_ppo.py evaluate \
  --ppo ../outputs/act-ppo/micro1-pilot-20k/checkpoints/final/ppo.zip \
  --output ../outputs/act-ppo/final-validation
```

Add `--baseline` for the frozen original ACT without TE. Resume interrupted
training using the original output directory and `--resume PATH/ppo.zip`;
`--total-steps` remains the overall target, not additional steps. Resume logs
and checkpoints go to `continuations/<unique-id>/`, preserving earlier final
and partially written outputs. Cached baseline/best results must match the
pinned validation scope. Resume must also retain the original rollout size,
minibatch size, epoch count and critic-warmup setting. Final evaluation participates in best selection; if
the same weights were just evaluated, that result is reused rather than taking
another noisy sample.

Outputs: `execution.json`, `status.json`, `progress.csv`, `progress.json`,
`baseline_no_te.json`, `best.json`, and checkpoint-specific validation JSON
plus NPZ traces (chunk-boundary simulator states and every commanded target).

## Verification performed

The original four-action-prefix pilot is historical. Frozen ACT achieved
1/20 with that schedule and 15/20 with full 100-action execution on separate
passes of the same validation suite. The current 24-action schedule is a new
controller setting, not an assertion of identical performance to either.

The previous execution-only results live under
`outputs/act-ppo/no-te-prefix24-smooth-validation/`. New transferred-critic
verification lives under `outputs/act-ppo/preflight-transferred-critic-v1/`
and `outputs/act-ppo/preflight-transferred-critic-ready/`. Older preflights are
invalidated by the changed critic/reward/source contract and cannot authorize
a new run. No new long training run is launched by this update.

The implementation passed eleven contract tests and thirteen existing
residual/Cartesian regression tests. A CUDA integration preflight verified
exact native LeRobot prediction and physical-action parity, unchanged-policy
likelihoods, no privileged actor-input leakage, suffix masking, ACT/covariance
updates, frozen-reference preservation and exact checkpoint reload predictions.
Peak PyTorch allocation in the tiny batch-two check was about 2.36 GiB; this
excludes other applications and graphics-driver memory.

Separate 32-transition integration runs exercised no-TE baseline evaluation,
periodic validation, native ACT exports, final checkpoints, and standalone
checkpoint evaluation. They used only one validation scenario and are not
policy-performance measurements. Repeated executions of that scenario varied
between success and timeout, consistent with the existing native repeatability
issue; resolving or measuring that variation remains necessary for credible
policy-improvement claims.

Audited reports: `outputs/act-ppo/preflight-audited-ready/checks.json` and
`outputs/act-ppo/verification-audited.json`. Earlier reports under
`preflight-ready/`, `preflight-audited-full/`, and `verification.json` are
historical; their contracts do not pass the current source checks. Temporary
integration checkpoints were removed. No long training run or full validation
sweep was started. If using a diagnostic `--case-limit`, specify the same
limit during its separate preflight; a full-suite preflight cannot authorize
mixing diagnostic and full-suite comparisons.

The historical fresh-context audit added a direct BC gradient (now removed), and corrected
validation/resume scope mixing, missing reset-reference/runtime-source hashes,
within-chunk discount inconsistency, resume output collisions, and final
checkpoint selection. Regression tests now include absence of an extra direct BC gradient, microbatch equivalence, collector timeout bootstrap,
scope changes, and reference-content changes.

Three additional tests check smoothness units/discounting, within/across-chunk
changes, clipping, reset history, terminal suffixes, critic history and disabling
the penalty. The transferred critic changes the model structure; historical state-only
critic checkpoints cannot resume this configuration. Old results remain historical.

SB3's license and notice are retained in `third_party/stable-baselines3/`.

### Prefix24 and smoothness verification

The GPU preflight at `outputs/act-ppo/preflight-prefix24-smooth/checks.json`
passed: actor and covariance updated, frozen reference remained unchanged,
and action/log-probability/reload checks matched exactly. This verifies the
training integration, not policy improvement.

Frozen ACT with 24 executed actions (0.8 seconds at 30 Hz), without temporal
ensembling, succeeded in 11/20 validation cases: 3/5 nominal and 8/15 randomized.
Results and trajectories are under
`outputs/act-ppo/no-te-prefix24-smooth-validation/`. The earlier prefix4 run
scored 1/20; native rollout variability limits direct causal comparisons.
The smoothness reward does not alter frozen ACT actions. No new long PPO run
has been started with these settings.

## Sources

- [PAC-ACT](https://arxiv.org/html/2607.09590v2): stochastic ACT mean, diagonal
  covariance, chunk PPO, BC reference and adjacent-policy regularization.
- [Asymmetric actor–critic](https://openai.com/index/asymmetric-actor-critic-for-image-based-robot-learning/):
  privileged critic with observation-based actor; adaptation from PAC-ACT.
- [NVIDIA reward-shaping guidance](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-microduck/08-shape-rewards.html):
  potential-based progress and the incentive problem with repeated proximity.

### Transferred critic and closer-to-paper objective

The current implementation removes the extra direct BC gradient and the
within-chunk reward discount. Frozen-reference reward regularization remains.
Transferred encoder features matched the original actor encoder exactly; the
privileged branch changed value predictions without changing actor outputs.
Actor, covariance, and copied critic updated, and actor/value reloads matched.
28 regression tests pass, including accumulated-vs-full-batch equivalence and
absence of an extra direct BC restoring gradient.

The initial full-buffer 3e-6 actor-LR integration check passed functional checks
but produced large KL shifts and early stopping. This is evidence against
blindly adopting that learning rate here, not evidence of task improvement.
Checks at 1e-7 still triggered the guard. At 1e-8, the checked one-epoch
updates completed without KL stopping (latest logged mean KL about .018).
Float32 log-standard-deviation parameters did not reliably change at the tiny
mean learning rate; their separate LR is 3e-6. The current preflight explicitly
requires covariance updates, not merely finite covariance parameters.
Historical preflight reports with different source hashes are not current.
No new long training run has been started by these changes.

Final full-buffer/four-epoch integration report:
`outputs/act-ppo/preflight-micro1-verified/checks.json` and
`verification.json`. Passed 8,958 primitive transitions in about 119 seconds;
actor, critic encoder, and covariance all updated. Encoder feature parity,
actor prediction reload, and value reload errors were zero. Peak PyTorch CUDA
allocation was about 2.46 GiB (excludes driver/other applications). KL guarding
still curtailed some epochs; logged mean KL was about .019. This establishes
functional integration, not a tuned learning rate or improved validation success.

### Optimization acceptance checks and batching caveat

See `outputs/act-ppo/optimization-acceptance-v2/report.md` for 200 validation
rollouts comparing repeated native controls, batch-two inference, CUDA graphs,
and two independent workers on frozen ACT and the final PPO pilot checkpoint.
Graphs matched native actions exactly on 686 identical-input comparisons;
independent workers produced no success/collision regression outside native
repeat variation. These are practical validation findings, not a formal
non-inferiority or training-equivalence result. Tiny initial pixel differences
prevented the strict exact-initial-observation screen from passing.

A fixed-weight check found batching alone changed the narrow Gaussian policy:
batch two reached true KL .036 and batch four .292, versus the current .03
stopping threshold. This may contribute to PPO stopping without meaningful
weight movement. Before another long run, prefer `--microbatch-size 1` while
retaining effective batch 32, then reassess learning rate. The separate
`optimization-acceptance-v2/preflight-micro1/checks.json` passed real
actor/critic/covariance updates and exact reloads. Current CLI defaults and
training source files were left unchanged by these isolated diagnostics.

### Completed single-observation verification

Current report: `outputs/act-ppo/verification-micro1-v2/report.md`.
The CLI and learner defaults now use microbatch 1 with effective batch 32;
contracts pin the likelihood microbatch size. On identical actual on-policy
rollout data, recomputed old likelihoods matched exactly. Actor LR 1e-9
completed 16/16 optimizer steps (four epochs), with mean true KL about .016;
3e-9 completed 3/16, and 1e-8 completed 1/16 before guarding. All candidates
used the same warmed weights, optimizer state, buffer and shuffle order.
The current actor-rate default is therefore 1e-9. This verifies a conservative
starting point on one buffer, not a tuned optimum or task improvement.

`outputs/act-ppo/preflight-micro1-verified/checks.json` is the fresh passing
integration preflight for this source/configuration; older source hashes are
historical. Actor, transferred critic and covariance updates, reference
preservation and exact actor/value reloads passed; 28 regression tests pass.
No new long training run has started.

### Active million-transition run

`outputs/act-ppo/micro1-1m/` targets 1,000,000 primitive transitions, saving and
validating every 50,000. Actor LR 1e-9, microbatch 1, effective batch 32,
rollout buffer 128. Service: `act-ppo-micro1-1m.service`; adjacent log:
`outputs/act-ppo/micro1-1m.log`. Sleep inhibition is enabled.

Completed validation environments now release the scene callback cycle and
are garbage-collected, matching the memory-bounded diagnostic harness.
The fresh passing preflight for this source is
`outputs/act-ppo/preflight-micro1-1m-ready/checks.json`; 28 regressions pass.
CUDA graphs and parallel validation remain disabled in the trainer; the long
run uses its verified native inference path. Initial ETA 5-7 hours, based on
the now-completing four-epoch updates; the earlier 3-4 hour estimate used a
configuration that stopped optimization sooner.

### Live Trackio dashboard for the million-transition run

Local URL: http://127.0.0.1:7861/?project=act-ppo
Project `act-ppo`, run `micro1-1m`. A separate service
`act-ppo-micro1-trackio.service` imports existing JSONL metrics and completed
baseline/validation reports every five seconds. GPU telemetry is enabled;
process CPU telemetry is disabled because the monitor is not the trainer.
The dashboard is local-only, with no Hub upload or public share link.

Script: `outputs/act-ppo/monitor_micro1_trackio.py`. Monitor state:
`outputs/act-ppo/micro1-1m/trackio-monitor.json`. Its lifecycle is independent
of training, so the UI remains available after training completes.
