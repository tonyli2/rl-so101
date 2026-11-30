# Visual augmentation, validation, and the final visual test

The current source is `lerobot-tabletop/recordings/sim-varying-1`: 50 successful
position-varied trajectories, 23,070 frames. The historical archived fixed-layout
baseline and its GitHub release are not current-scene training data.

## Export and datasets

From `lerobot-tabletop/`:

```bash
python -m learning.export_visual_dataset \
  --source recordings/sim-varying-1 \
  --output recordings/sim-varying-1-visual-v1
```

The output contains:

- `all/`: 200 native LeRobot episodes / 92,280 frames. Every source trajectory
  contributes nominal appearance plus three visually randomized versions.
- `splits/train/`: 180 episodes from 45 source trajectories.
- `splits/eval/`: 20 episodes from five source trajectories.
- `export.json`: source file SHA256s, source/derived UUID mapping, profiles'
  code fingerprint, frozen group assignments, and completion status.

The held-out source indices are **1, 6, 16, 19, 43** (zero-based). Split seed is
20261125; appearance seed is 20261124. All four copies of a source trajectory
stay together. The combined dataset preserves the original 50 episodes first. The training
wrapper supplies the frozen train-then-eval episode ordering to the native
loader, so `--dataset.eval_split=0.1` reproduces this exact group split.
`train_act.py` rejects incomplete exports, incorrect split fractions, episode
subsets that bypass the split, and attempts to train on `splits/eval`.

Use `all/` with `eval_split=0.1` for the ordinary native training workflow.
The physical split folders are convenient for other loaders or collaborators.
Training on `splits/train/` alone requires `eval_split=0` and a separate validation
loader; splitting that folder again would risk splitting appearance families.
The combined normalization statistics are copied from training episodes only;
full-dataset statistics are preserved separately as a reference.

Each version restores the original numerical states/actions; physics is not
re-integrated. Variant 0 preserves the original MP4 files byte-for-byte, without rendering
or re-encoding. Split views preserve whole video containers and use native
episode metadata to select their permitted intervals.
Variants 1–3 use the previewed material/lighting ranges plus exposure, channel
gains, Gaussian blur, and seeded frame noise. Camera pose/intrinsics, geometry,
friction, mass, actuator parameters, and actions are unchanged. Curtains stay
opaque in sensor images. Original recordings are never edited.

Material and lighting settings remain fixed throughout each episode. Noise is
independent per camera/frame and repeatable. CPU augmentation is bounded and
emitted in frame order; encoding waits for queue space instead of dropping frames.
Every exported episode is checked with the native LeRobot reader. Final assembly checks every numeric row and split assignment, samples the
first/middle/last video frames of every episode, and verifies original MP4
checksums. It does not redundantly decode every video again.

`--resume` continues only from a clean committed episode boundary with matching
source hashes and appearance code. A partially written current episode fails
closed and requires inspection. Check `export.json` for `status: complete`
before training; `progress.json` alone does not certify final validation.

## Checkpoint-selection rollout validation

Bundle: `outputs/eval/sim-varying-1-visual-validation-v1`.
It contains 20 autonomous rollout scenarios: the five validation families, each
with nominal appearance and its three training-distribution visual variants.
These use the current recorded scene, not the obsolete historical robustness
suite. Native validation loss and these rollout scores may be used repeatedly
for checkpoint selection.

```bash
python evaluate_suite.py \
  --run ../outputs/train/YOUR_RUN \
  --suite ../outputs/eval/sim-varying-1-visual-validation-v1 \
  --output ../outputs/eval/YOUR_RUN-validation \
  --checkpoints 010000 020000 030000 --batch-size 2
```

This standalone runner currently loads ACT checkpoints. It reuses the native
LeRobot rollout and saved processors. Other policy pathways need a compatible
policy loader but can reuse the frozen scenario definitions.

## Reserved final test: five modest/strong visual pairs

Bundle: `outputs/eval/sim-varying-1-final-visual-test-v1`.
All ten cases share exactly the same initial physical state, cube position, bin
position, and robot posture. The cube centre is approximately **(-5.0, 24.13) cm**
in the pole-front measurement frame: world `(0.2213151, 0.1660321)` metres.
It is **22.83 mm from the nearest recorded cube starting position** across all
50 source trajectories. The bin remains at its measured physical-layout spot.
The approach endpoint has an IK witness; this is not a collision-free-path proof.

The five pairs use fresh held-out appearance seeds. Each strong case changes
one factor relative to its modest partner:

| Pair | Strong condition |
| --- | --- |
| 1 | Direct light 0.35x nominal; ambient 0.55x |
| 2 | Direct light 1.9x nominal; ambient 1.2x |
| 3 | Stronger relocated secondary/fill light (an existing light is modified, not a third light added) |
| 4 | Gaussian image blur radius 1.8 px, versus 0.2 px in its modest partner |
| 5 | Warm illumination with RGB gains (1.2, 0.88, 0.65) |

The red cube, grey bin, black arm, and opaque enclosure remain recognizable.
No dynamics, latency, cube yaw, or camera extrinsic perturbations are tested.
`paired-appearance-preview.png` shows overhead/wrist views for all five pairs.
`preflight.json` verifies identical physical starts/held-step outcomes and clear
initial/held-step prohibited-contact checks. This preflight executes no policy.

Reserve this bundle for the selected final policy or a small predeclared final
comparison. Using it to select steps, randomization ranges, or architectures
turns it into development data; a new untouched test set would then be needed
for final claims. Do not regenerate/retune it in response to policy results.

```bash
python evaluate_suite.py \
  --run ../outputs/train/YOUR_RUN \
  --suite ../outputs/eval/sim-varying-1-final-visual-test-v1 \
  --output ../outputs/eval/YOUR_RUN-final-test \
  --checkpoints YOUR_SELECTED_STEP --batch-size 2
```

Report task success and prohibited-contact-free task success separately for
**five modest cases** and **five stress cases**. The collision checker includes
self-contact, upright, and curtains. The common legacy summary field
`cases_with_self_contact` therefore means any detected prohibited contact for
these new suites; per-case contact details identify the kind. Ten correlated
visual scenarios at one layout do not estimate workspace-wide or real-world
success probability. A clean nominal/mild result and a stress failure have a
different interpretation from failure in both. Inspect pairs instead of reducing
everything to one percentage.

The underlying export contains no final-test observations, action labels, or
normalization statistics. This work does not establish physical-camera agreement
or sim-to-real readiness; see [sim2real.md](sim2real.md).

## Share the completed bundle

The bundle README documents native loading for both ACT and a two-camera
ResNet-18/Gaussian-MLP BC model. `all/` contains all 200 episodes; `splits/`
provides the frozen training and validation views. `evaluation/` contains
separate development and reserved-final rollout suites.

```bash
python -m learning.check_visual_dataset \
  --bundle recordings/sim-varying-1-visual-v1 \
  --source recordings/sim-varying-1
python -m learning.package_visual_dataset \
  --source recordings/sim-varying-1-visual-v1 \
  --output ../outputs/dataset-sharing/sim-varying-1-visual-v1.tar.gz
```

A matching `.sha256` file accompanies the archive. After transfer, verify it
with `sha256sum -c sim-varying-1-visual-v1.tar.gz.sha256` and extract into a fresh
directory. No uploading or publishing is performed by this command.

The handoff check compares all archived motion arrays and all native action/state
rows to their source, checks recorded collection gates and family separation,
and exercises native ACT chunk loading. It does not rerun full video decoding.
Packaging includes asset notices and excludes export intermediates.
