# SO-101 simulation and demonstration collection

Control a simulated SO-101 follower with a calibrated real leader, then collect
pick-and-place demonstrations for imitation learning. The mounted task uses one
red cube, a grey PLA bin, and overhead/wrist cameras. Train ACT locally and evaluate
saved policies in the same mounted scene.

**Before sim-to-real:** [verify real/sim camera agreement first](docs/sim2real.md).
Wrist mounting position/tilt remain CAD estimates; applying measured intrinsics
is not physical validation. This is a known open transfer-error source.

## Run

```bash
conda activate lerobot
cd ~/code/enph576/lerobot-tabletop

# Explore the scene; add --leader-port /dev/ttyACM0 for leader control.
python launch_tabletop.py

# First collect one fixed-layout demonstration in the updated scene.
python record_demonstrations.py --fixed-layout --root recordings/sim-bootstrap-1 \
  --leader-port /dev/ttyACM0 --episodes 1
```

The recorder opens one four-view window with buttons and keyboard controls:
`s` start, `f` finish, `k` keep, `d` discard, `r` reset, `q` quit. Only overhead and
wrist images are recorded. Do not run two programs against the same leader port.

## Guides

- [Visual augmentation, grouped splits and held-out visual tests](docs/visual-augmentation.md)
- [200-episode dataset handoff for ACT and Gaussian BC](docs/visual-dataset-handoff.md)
- [Local ACT training, evaluation and Trackio](docs/training.md)
- [Collision-aware collection and robustness evaluation](docs/robustness-evaluation.md)
- [Share and archive datasets](docs/dataset-sharing.md)

From `lerobot-tabletop/`, the student pipeline uses
`python -m learning.student_scene` to freeze training resets,
`python prepare_student_bc.py pack` to pack RGB and recovery samples, and
`python prepare_student_bc.py select-relative` to select training rows and
scale relative actions. Each command accepts `--help`. Training and rollout
evaluation have their own commands.
- [Dataset quarantine and original episode mappings](docs/dataset-quarantine.md)
- [Collection, dataset format, validation and replay](docs/collection.md)
- [Mounted scene, configuration, camera assumptions and asset sources](docs/simulation.md)
- [Project goals, hardware and remaining sim-to-real work](docs/project.md)
- [Original upstream tabletop reference](docs/upstream-tabletop.md)
- [Installation history and environment snapshots](archive/setup/installation.md)

## Repository layout

| Path | Purpose |
|---|---|
| `lerobot-tabletop/` | Simulation and three command-line entry points |
| `lerobot-tabletop/recording/` | LeRobot writer, MuJoCo archive, replay and preview |
| `lerobot-tabletop/mounts/` | Mounted scene builder, editable poses and stock STL assets |
| `lerobot-tabletop/tests/` | Hardware-free collection/replay checks |
| `lerobot-tabletop/robotstudio_so101/` | Vendored upstream robot and its license |
| `docs/` | Current project guides |
| `archive/setup/` | Historical installation records |

The active local baseline contains 50 clean demonstrations: 32 retained after
collision quarantine plus 18 newly collected replacements. The 18 original
self-colliding episodes remain quarantined separately, and the original 50 are
preserved in a historical backup. See the quarantine guide for mappings. Recordings, generated
MJCF, caches and verification images stay outside Git. **Committing this code
does not back up demonstrations**; preserve the full dataset directory separately.

## Environment and checks

LeRobot is installed editable from `../lebrobot` with `core_scripts` and Feetech
support. Activate Conda so FFmpeg is on PATH. `robotics.code-workspace` opens both
checkouts in VS Code. No shell graphics variables need to be configured.

From the repository root:

```bash
python archive/setup/verify_installation.py
cd lerobot-tabletop
python launch_tabletop.py --check
python -m unittest discover -s tests -v
```

Run rendering/encoding checks one at a time on this desktop. The full tests use
temporary synthetic datasets; they do not connect hardware or modify recordings.
