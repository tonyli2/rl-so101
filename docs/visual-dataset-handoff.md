# SO-101 varying-layout visual dataset v1

200 native LeRobot episodes, 92,280 frames at 30 Hz: 50 successful human
trajectories, each with the original video and three visual-only variants.
These are 50 distinct motions, not 200 independent demonstrations.

## Load for either ACT or single-action Gaussian behavior cloning

```python
from pathlib import Path
from lerobot.datasets import LeRobotDataset

bundle = Path("sim-varying-1-visual-v1")
train = LeRobotDataset("local/so101-train", root=bundle / "splits/train",
                       video_backend="pyav")
validation = LeRobotDataset("local/so101-eval", root=bundle / "splits/eval",
                            video_backend="pyav")
row = train[0]
images = (row["observation.images.overhead"], row["observation.images.wrist"])
state, target = row["observation.state"], row["action"]
```

The split is 180 train / 20 validation episodes, grouped by the 45/5 source
trajectories. Never randomly split frames or augmented siblings. Use training
statistics for both loaders. Native metadata selects episode intervals from
shared video containers; do not enumerate MP4 files as independent samples.

For native ACT training in this repository use train_act.py with
--dataset.root=<bundle>/all --dataset.eval_split=0.1. The wrapper applies the
frozen episode ordering from export.json; invoking lerobot-train directly with
its default split on all/ does NOT reproduce this split. ACT delta timestamps
and padding must respect episode boundaries, using native LeRobot handling.

## Data contract

* Two RGB cameras: 640x480; native loader returns float32 CHW images in [0,1].
* observation.state: six actual simulated joint positions BEFORE the action.
* action: six absolute position TARGETS applied after simulation limits; these
  are not velocities, deltas, or the next observed joint state.
* Joint order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll,
  gripper. First five use degrees; gripper uses 0-100 opening.
* timestamp = frame_index / 30. episode_index and frame_index define boundaries.
* sim_archive/ contains T+1 integration states for T actions, applied controls,
  metadata and exact scene snapshots. Preserve it for replay and rerendering.

A two-camera ResNet-18 encoder plus joint state and a Gaussian MLP action head
can train directly on the same rows. Choose image preprocessing and action
normalization explicitly, save them with the policy, and undo action
normalization before stepping the simulator. No dataset conversion is needed.

PPO fine-tuning subsequently needs NEW on-policy simulator rollouts, a reward,
termination rules, log probabilities and matching action semantics/timing.
This offline dataset does not provide on-policy PPO rollouts. Reuse the
collision/success definitions and scenario models in the repository; it does
not by itself implement a Gaussian-policy PPO trainer.

## Integrity and scope

All randomized episodes passed full native decoding/label checks before commit.
Final assembly checks all numeric rows plus first/middle/last video frames per
episode; original videos are SHA256-identical and original labels unchanged.
Source collection passed self-contact, upright and curtain checks at physics
substeps. Variants reuse the same motion without physics integration. This is
not a new collision audit or a guarantee of collision-free learned policies.

export.json records provenance, exact splits, checks and training-only stats.
all_episode_stats_reference.json is provenance only, not training normalization.
Camera poses/intrinsics, object geometry and dynamics are not randomized.

## Rollout evaluation

evaluation/validation contains 20 development cases for checkpoint selection.
evaluation/final-test contains ten RESERVED task-success cases: five modest /
strong appearance pairs at one new cube position and one shared arm pose.
Neither is an imitation dataset. Keep the final test untouched during tuning.
Report task success and prohibited-contact-free success separately. These ten
correlated tests do not establish general workspace or real-world success.

The repository's docs/visual-augmentation.md describes generation and evaluation.
LeRobot version used: 0.6.2. This dataset is local; no upload is implied.
