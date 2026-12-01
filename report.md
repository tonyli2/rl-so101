# Vision-based pick-and-place on the SO-101: BC → PPO with domain randomization

EECE 576 project log. It covers November 5–29, 2026: from the first simulator, through the first real-arm tests, to a policy whose image encoder was fine-tuned on paired real/sim frames.

**Team:**
- **Tony Li:** tabletop scene, demonstration pipeline, evaluation suites, ACT.
- **Youssef Elhagrasy:** camera calibration, real-arm demonstrations, ACT on real data.
- **Kamyar Momeni:** the BC → PPO pipeline, domain randomization, evaluation and the sim-to-real fixes.

The code is in [so101_rl/](so101_rl/). The scene is in [lerobot-tabletop/](lerobot-tabletop/).

![The current policy picking the cube and placing it in the bin in simulation](docs/report_media/policy_rollout_v3_800k.png)

*The v3 fine-tune (800k checkpoint) in simulation, run with the measured real-arm delay. Top row: the overhead camera. Bottom row: the wrist camera. The cube is placed in about 5 s.*

---

## 1. Summary

The task is to pick a 3 cm red cube from a table and place it in a bin. The policy controls the arm from two RGB cameras (overhead and wrist) plus the joint readings. The plan from the proposal was:
1. Behavior cloning (BC) on teleoperated demonstrations.
2. PPO fine-tuning in simulation, once in a nominal scene and once with domain randomization.
3. Evaluation of how well each policy holds up when individual factors change.

The plan stayed the same throughout. Almost everything around it had to be rebuilt at least once:
- The scene was re-measured, so the old demonstrations no longer applied.
- Two camera poses turned out to be wrong.
- The real arm turned out to have about 100 ms of control delay.
- The servos turned out to stop short of their targets.

| Iteration | What changed | Best sim result |
|---|---|---|
| Old scene, fixed cube | BC recipe, then PPO with calibrated randomization | 96.5% (115 episodes), from 12% after BC |
| Latency fix | New action base ("resync") for relative actions | 93–98% at the real arm's 3-step delay; the old base fell to 0–1% at just 2 steps |
| Measured scene, v1 | Human demos with varying cube/bin positions, 3 seeds × 2 conditions | Validation 30/60; reserved final test 38/90 (nominal), 11/90 (randomized) |
| v2 recipe | Keypoint image head, more training on hard cube positions, realistic delay, Tony's appearance randomization | Validation 51–52/60 |
| Overhead camera refit | Sim camera moved to its measured physical pose; fine-tuned | Validation back up from 40/60 to 52/60 in the corrected scene |
| v3 real-robustness | Calibration error, fitted servo response, deadband, real-like camera brightness and contrast | 49% under the real-like settings, up from 23% (3×3 cube grid) |
| v4/v5 near-grasp starts | Some episodes start with the open gripper just above the cube, often off centre | No measurable gain in sim (56–61/72 plain grid vs 58/72) |
| v7 image consistency | Image heads trained so real frames give the same action as the matching sim frames | Real-image pan correction restored (−0.22, sim −0.19; v5 gave +0.08); plain grid 58/72 |

**Real-arm status (Nov 29):** v3 800k and then v5 400k were tested on the arm. Both reached the cube but often landed a jaw on top of it instead of around it, and the miss grew as the cube moved toward the robot's left. A paired real/sim test traced this to how the policy reads the real images, not to geometry (section 4.14). v7 targets that and is released for the next real-arm test.

**Open items:**
- **No unbiased held-out result yet** for the latest recipe.
- **v7 is untested on the arm.** Its real frames all come from one session under one lighting.
- **Camera agreement is only partly checked:** the overhead and wrist poses were refit from paired real/sim frames, but only the overhead fit has held-out views, and the wrist fit holds near grasp height only.

---

## 2. Setup

### 2.1 Robot, scene and policy interface

**Robot and simulator:**
- **Arm:** SO-101 follower arm, 6 joints (5 arm joints and a gripper), STS3215 servos.
- **Simulator:** MuJoCo, using Tony's [lerobot-tabletop](lerobot-tabletop/) scene with the measured physical layout. That layout includes the overhead camera stand, a wrist camera mount, a white table, a paper enclosure, the measured red cube and a grey bin.

**What the policy sees:**
- an overhead RGB image and a wrist RGB image, each 128×96
- the 6 joint readings, normalized to [−1, 1]

**What the policy outputs:** 6 *relative* actions, each in [−1, 1]. Each one is a motion added to a base position; section 4.4 covers which base.

**Control:**
- 30 Hz (one step every 33 ms).
- An episode is a success when the cube rests wholly inside the bin, released and settled for 0.5 s, within 900 steps. This is Tony's `placement_valid` check.

**Network:**
- Each camera image goes through a frozen ImageNet ResNet18, then a small trainable head. In v2 and later, the head is a spatial-softmax keypoint head.
- An MLP turns the image features and joint readings into a Gaussian policy (the actor) and a value estimate (the critic). It is a standard SB3 `ActorCriticPolicy`.
- BC trains this same network, so PPO starts directly from the BC weights.

**Reward:** progress terms for reaching the cube, lifting it, carrying it toward the bin, and having it in the bin, plus a success bonus. Stalling earns nothing.

### 2.2 Data

- **Old-scene demos:** `sim-baseline-clean-50-v1`. 50 teleoperated demonstrations (real leader arm driving the sim follower), with a fixed cube and bin position.
- **Measured-scene demos:** `dataset-so101-physical-v1-200ep` (Tony). 50 human demonstrations in the measured scene with the cube and bin moved per episode, plus 150 visual-only copies. It also contains:
  - a 20-case validation suite
  - a reserved 10-case final test, which must not be used for checkpoint selection
- **Noise-augmented BC copies ("DART"):** for each training frame, the arm is nudged by about 2.5° and the image re-rendered. The label stays the demonstrated action, so BC learns to recover from small errors.
- **Real-arm demonstrations:** Youssef recorded 50 real episodes (`real-pickplace-1` on branch `real-recording`). They are used in this report only for the real-vs-sim image comparisons.

---

## 3. Timeline

| Date (Nov 2026) | Milestone |
|---|---|
| 5 | Tony: MuJoCo sim of the SO-101 follower, driven by the real leader arm |
| 22 | Demo collection pipeline (Tony). `so101_rl`: physics checks, PPO reaching, first BC. ChArUco camera calibration (Youssef) |
| 23 | BC recipe fixed (relative actions, noise copies). PPO from BC: 96.5%. Randomization collapses, then calibrated. Factor sweeps |
| 24 | Latency found to break the policies; command-based actions, then the resync fix. **First real-arm run: stops ~3 cm high** |
| 25 | Measured scene merged; old policies score 0%. Scripted demos and delay experiments. Curtain render bug found. v1 runs launched |
| 26 | v1 results and final test. v2 recipe pilot (keypoints): 51–52/60. **Overhead camera refit** (sim lens was ~7 cm off). Refit fine-tune and release |
| 27 | Joint offsets shared on `main`. v3 settings fitted to real-arm measurements. 1M-step v3 fine-tune |
| 28 | v3 grid evaluation: 800k checkpoint selected for the next real-arm test |
| 29 | **Real-arm tests of v3 800k and v5 400k: a jaw lands on the cube, worse on the left.** Grasp diagnosis, near-grasp starts (v4, v5), wrist camera refit. Pan offset ruled out. Paired real/sim test and ablation find the image cue. v6 (colour randomization) and v7 (image consistency fine-tune); v7 released |

---

## 4. Iterations

### 4.1 Milestone 1: checking the simulation

Before any learning, we checked the simulation itself, with [check_milestone1.py](so101_rl/check_milestone1.py):
- **Servo step responses:** how each joint moves after a step command.
- **A scripted grasp:** lift, hold, carry and release using inverse kinematics, to show the gripper can hold the cube.
- **A friction sweep:** the range of finger–cube friction over which the grasp still works.

We also trained a PPO policy that only reaches a target point, to test the training pipeline end to end.

![Scripted grasp sequence used to validate the simulation](docs/report_media/milestone1_strip.png)

*Scripted IK grasp in the early mounted scene. Scene, hover, grasp, hold, carry over the box, release.*

### 4.2 Behavior cloning on the first demonstrations

| Problem | Cause | Fix |
|---|---|---|
| The pretrained ResNet behaved like a random network | SB3's `ActorCriticPolicy` re-initializes the whole feature extractor, which silently wiped the ImageNet weights | Guard in [encoders.py](so101_rl/encoders.py), plus a check that the backbone weights still equal ImageNet's |
| Absolute joint targets: 1.7% success | 87% of demonstrated commands are within 1° of the current arm position, which is less than the policy's own prediction error | Predict **relative** motion from the current joints. Success 4% → 12%, lifts 18% → 58% |
| Brittle near the demonstrations | Only 45 training trajectories | DART noise copies (arm nudged by σ = 2.5°, image re-rendered) |
| Model selection picked the worst checkpoint | Loss on clean validation data rises as noise-augmented training improves | Keep the final epoch. Judge runs only by closed-loop evaluation |
| Policy ignored the cameras | Cube and bin fixed in every demo, so joint state alone solves the task | Needed demos with varying layouts; came with the measured scene (4.7) |

![BC recipe progression and the PPO fine-tune](docs/report_media/bc_progression.png)

The remaining BC failure was a grasp about 1 cm too shallow: the cube slipped out during the carry. PPO fixed it. Measured along the fingers, BC's grasps held the cube at +1.2 to +1.4 cm and the demonstrations at +0.15 cm, while PPO's held it at −0.35 cm, slightly deeper than the demonstrations.

### 4.3 PPO from BC, nominal vs randomized

PPO starts from the BC checkpoint and fine-tunes the same network. The settings are tuned to avoid undoing what BC learned:
- **Critic warm-up:** only the value network trains for the first 50k steps; the policy stays frozen.
- **Small updates:** clip 0.1 and `target_kl` 0.02.
- **Starts:** episodes begin from the demonstrations' start poses.

**Nominal:** success rose from 12% to 96.5% by 300k steps, and the 3 seeds reached 95–100%.

**Randomized, at the full default ranges: collapsed.** The BC policy could not succeed at all under strong lighting changes (0% lifts), so PPO had no successes to learn from. We fixed it in two ways:

1. **Curriculum:** randomization strength starts at 0 and ramps to full by 60% of training.
2. **Per-factor caps** ([calibrate_ranges.py](so101_rl/calibrate_ranges.py)): each factor was tested alone on the BC policy at 25, 50, 75 and 100% of its range. Its cap is the largest strength that keeps at least ⅔ of the nominal lift rate.

| Cube lifted (16 episodes; nominal 44%) | 25% | 50% | 75% | 100% | Cap |
|---|---|---|---|---|---|
| texture | 38% | 31% | 25% | 25% | 0.5 |
| lighting | 25% | 31% | 25% | 0% | 0.25 |
| camera pose | 50% | 38% | 44% | 50% | 0.75 |
| friction | 50% | 44% | 50% | 38% | 0.75 |

With both fixes, the randomized runs matched nominal: 95% at 300k and 100% at 400k. Panel 1 below shows both conditions.

![Training curves across all iterations](docs/report_media/training_curves.png)

*Success on the 40-episode check during training, in each iteration's own scene. Panel 4's dashed line is the 3:0:2 delay. Panel 5 shows the two fine-tunes in the corrected scene; there the checks use the default sim, not the v3 settings.*

### 4.4 The latency problem and the resync action base

The factor sweep ([factor_sweep.py](so101_rl/factor_sweep.py)) tested each factor alone at fixed settings: servo torque, stiffness, friction, camera pose and command delay.

- **Servo factors** barely mattered: 94–98% success.
- **Command delay** broke every policy: 90–94% at 1 step of delay, then 0–1% at 2 steps.

We measured the real arm's delay at **76–110 ms**:
- camera capture: 26 ms
- frame age: 0–33 ms
- servo dead time: about 50 ms

That is **2.3–3.3 control steps**, exactly where the policies failed.

**Why delay broke them:** each relative action is added to the *measured* joints. With delay, those readings are stale, so the arm keeps chasing positions it has already passed. Training with randomized delay did not help (0% after 200k steps).

**The fix, with no retraining:** add each action to the *previous command* instead of the measured joints. That restored 94–97% at 2–3 steps of delay.

**A new problem:** when a joint is blocked (the gripper closed on the cube), the command keeps growing. In sim the gripper command ran about 18° past the fingers for the whole carry. On the real arm that would mean a stalled servo at its torque limit.

**The resync base** fixes both. For each joint, it compares the command sent 3 steps ago with the current reading:
- **Close together:** keep building on the previous command.
- **Far apart** (more than 10° for an arm joint, 5° for the gripper): the joint is blocked. Snap the base to the reading and hold it there until the reading moves again.

| Gripper command past the fingers during the carry (20 episodes) | Median | Max | Success |
|---|---|---|---|
| measured base, no delay | 3.2° | 7.3° | 100% |
| command base, 3-step delay | 17.7° | 18.0° | 100% |
| resync base, 3-step delay | 3.5° | 15.0° | 100% |

![Success under command latency for the three action bases](docs/report_media/latency_fix.png)

**How deployment enforces it:** the mapping lives in one place, [action_mapping.py](so101_rl/action_mapping.py), used by both the sim and the hardware runner. The base is stored in each model's `bc_config.json`, and `deploy.load_policy` refuses to load any relative-action policy that doesn't use resync.

### 4.5 First real-arm run (Nov 24)

The policy reached the cube's position on the table but stopped with the jaw tip resting on top of the cube, about 3 cm too high. It then opened the gripper and retreated.

**Ruled out:**
- **Joint calibration and mount height:** commanding the sim grasp pose on the real arm put the fingers correctly around the cube.
- **Colors and lighting:** a sim repainted to look like the real scene still succeeded 10/10.

**Found:** Youssef's ChArUco calibration showed the real cameras differ from the sim's:

| | Real | Sim |
|---|---|---|
| Vertical field of view | about 47° | 60° |
| Barrel distortion (k1) | −0.44 | none |
| Overhead camera position | 4.6 cm sideways of the sim's | (reference) |

Training had randomized the field of view by only ±2°. This started the scene re-measurement (4.6) and later the camera refit (4.9).

### 4.6 The measured scene (Nov 25)

Tony rebuilt the scene to match the physical setup: measured cameras, a paper enclosure, and new cube and bin positions with the bin on the arm's right. **Every existing policy scored 0%** in it, and no human demonstrations existed for it yet.

**Scripted demonstrations.** We generated expert demos with inverse kinematics ([make_scripted_dataset.py](so101_rl/make_scripted_dataset.py)). An early version paused with the jaws open during the descent, and BC learned to stall there. Closing the gripper during the last steps of the descent fixed it: BC success went from 10% to 38%. PPO then reached 95–98% (panel 2 above).

**Delay, again.** These policies failed under the real delay split (2:0:1 gave 8%), even with resync. The fast scripted expert moved about 5° per step, and policies trained on it could not tolerate delay. Training with randomized delay made exploration noise build up under the command base, and training success fell to about 1%. A slower expert (about 2.7° per step) made the delay nearly free at the BC level.

**Curtain render bug.** The paper curtains are in a separate MuJoCo render group, stored translucent for inspection views. Our renderer didn't draw them, while Tony's recorder draws them opaque. Every model up to that point had trained on overhead images without the dark curtain band, with about a third of pixels different. We fixed the renderer to match Tony's pixel for pixel, re-rendered the datasets and retrained.

![Overhead render before and after the curtain fix](docs/report_media/curtain_fix.png)

### 4.7 v1: human demonstrations with varying layouts

Tony's measured-scene release provided human demonstrations with the cube moved within ±4 cm and the bin moved per episode. We trained one BC model (noise copies, relative actions) and then PPO for 1M steps, 3 seeds per condition:
- **Nominal:** delay only.
- **Randomized:** texture, lighting, camera, friction and actuator factors.

**Evaluation protocol**, declared in advance ([PROTOCOL.md](so101_rl/outputs/suite_eval/PROTOCOL.md)):
- **Checkpoint selection:** on Tony's 20-case validation suite, under 3 delays (`0:0:0`, `2:0:1`, `3:0:2`, written as commands : joint readings : camera frames, in steps late).
- **Final test:** the reserved 10-case set, run **once**.
- **Success check:** [eval_suite.py](so101_rl/eval_suite.py) uses Tony's placement check, plus contact checks (self-contact, arm upright, curtains) at every physics substep.

**Results:**
- **Validation:** nominal 30/24/24 of 60 across the 3 seeds; randomized 23/21/8.
- **Final test:** nominal **38/90** (42%), randomized **11/90** (12%), no prohibited contacts.
- **Main failure:** the policy never grasped the cube. The final-test cube sits about 3.4 cm off in both axes, near a corner of the training square.
- **Appearance:** on validation, nominal managed 73–80% under normal appearance but only 31–42% under Tony's appearance variants (gloss, color tone, exposure, noise). Our randomization didn't cover those.

![Results on Tony's suites across iterations](docs/report_media/suite_results.png)

### 4.8 v2 recipe: keypoints, hard layouts, realistic delay

The v1 failures pointed to four changes:

1. **Spatial-softmax keypoint head** on ResNet18 layer3, after Levine et al. (2016), replacing the flattened feature map. It learns 32 keypoints per camera. Each one outputs an image position (x, y) and a confidence. This gives the policy an explicit sense of where things are in the image.
2. **More training on hard cube positions:** the ±4 cm square is split into a 5×5 grid. Half the episodes draw a cell weighted by its recent failure rate; the other half draw uniformly.
3. **Realistic delay during training:** commands 1–3 steps late, joints on time, camera 0–2 steps late, with 10% of episodes having no delay.
4. **Tony's appearance protocol, ported:** material gloss, surface tone, light direction, intensity and color, exposure, noise and blur, plus a ±4 px image shift. Blur and noise are scaled to the policy's resolution, and the scaled version was checked against Tony's full-resolution version.

![Keypoints extracted by the policy's image encoder](docs/report_media/keypoints.png)

*The 32 keypoints per camera at a mid-reach state (larger circles mean higher confidence). They cluster on the cube and the gripper: the encoder has learned to track the objects that matter.*

One idea was dropped. Feeding the policy its own previous actions made exploration noise compound, and training success fell to 1%.

**Results (seed 1, chosen on validation):**
- **Validation:** nominal **51/60** at 1.4M steps, randomized **52/60** at 1.3M. v1's best was 30/60.
- **Appearance variants:** 80–82%, up from 42%.
- **Final test, as a labeled second look:** 28/30 and 29/30. The v1 final-test results shaped the v2 design, so for v2 that test counts as development data, not an unbiased number.

The nominal pilot scored about the same as the randomized one, so the gain comes from the shared recipe, most likely the keypoint head, not from randomization. A fresh held-out suite was built for an unbiased result ([PROTOCOL_v2.md](so101_rl/outputs/suite_eval/PROTOCOL_v2.md); 10 new layouts × 2 appearances, frozen). It hasn't been run yet, because the camera refit (next section) changed the scene first.

### 4.9 Camera refit and joint offsets (Nov 26–27)

We compared real overhead frames with sim renders at the same joint readings, overlaying real arm silhouettes on sim arm masks. The sim lens was about **7 cm sideways and 5 cm forward** of the real one. The likely cause is the board-to-arm offset the ChArUco calibration assumed.

We refit the pose:
- **Position:** measured from a side photo of the stand.
- **Rotation:** fitted to the real arm silhouettes.

Arm-silhouette overlap (IoU) improved from **0.08 to 0.73**, and it held at 0.71–0.72 on held-out sessions. Each camera's real frames are undistorted with its own measured K and D, keeping the same K (`cv2.undistort(raw, K, D, None, K)`), then shrunk to 128×96 with area averaging.

![Real overhead frame: raw, undistorted, and as the policy sees it](docs/report_media/real_raw_vs_undistorted.png)

![Real overhead frame blended with the sim render under the old and refit camera poses](docs/report_media/overhead_refit_overlay.png)

*A real frame from Youssef's recordings, blended 50/50 with the sim render at the same joint readings. With the old pose, the sim arm, cube and bin sit visibly offset. With the refit pose, the arm and bin line up. The cube differs only because the real cube was placed elsewhere in that episode.*

![Real vs sim views at the start of an episode and at grasp, for both cameras](docs/report_media/real_vs_sim.png)

*Real vs sim at the same joint readings, at the start of an episode and at grasp. The sim cube stays at its default spot, so it doesn't match the real cube's position. The orange sphere is a debug marker that doesn't appear in policy episodes. The wrist rows show what remains unverified: the wrist camera pose comes from CAD, and the sim and real views of the jaws visibly differ. The sim background also renders darker and with more contrast than the real white table.*

**Joint offsets.** The real follower's LeRobot readings are offset from the sim's joint convention (sim = real + offset):

| Joint | Offset |
|---|---|
| shoulder pan | +3.0° |
| shoulder lift | −1.5° |
| elbow | −9.5° |
| wrist flex | 0° |
| wrist roll | −80.5° |

Lift and elbow trade off against each other: their sum is well determined, but the split between them is not. The offsets are shared with the team on `main` in [follower_sim_offsets.json](lerobot-tabletop/calibration/follower_sim_offsets.json), tied to a hash of the follower calibration file. [run_real.py](so101_rl/run_real.py) reads them and warns if the arm's calibration changes. Both changes were committed to `main` on their own, so teammates could update their sims.

**Refit fine-tune:**
- The released v2 model dropped from 52/60 to **40/60** in the corrected scene.
- 500k more PPO steps in that scene brought it back to **52/60**, with normal appearance 13/15, lighting/color variants 39/45 and no prohibited contacts.
- Released as `ppo-v2-randomized-refit-500k`.

### 4.10 v3: real-robustness fine-tune (Nov 27–28)

In plain sim, the refit model succeeded 11 of 18 times across a 3×3 grid of cube positions. It worked on the robot's right and failed on its left and near the base. Real-arm trials showed the same pattern.

We added randomization fitted to measurements of the real arm ([randomization_ranges_v3_real.json](so101_rl/randomization_ranges_v3_real.json)). All of it is opt-in, so older configs draw exactly the same random settings as before (checked on 200 samples).

- **Calibration error:** each episode, the joint readings the policy sees are off by up to ±2–3° per joint, as with a mis-zeroed servo, plus up to ±3° along the uncertain lift/elbow split (about 1 cm at full reach). The commands carry the same error.
- **Servo response:**
  - **Stiffness and damping:** per-joint values fitted to real step responses, within 0.15–0.2° of the real arm (1.2° at the sim's defaults).
  - **Deadband:** the real servos stop 0.3–2.8° short of their target against friction (2.8° on the elbow); the sim servos never did.
- **Cameras:**
  - **Pose:** randomization widened to ±1 cm and ±2–3°.
  - **Brightness and contrast:** drawn separately per camera, because the real wrist image is darker and flatter than the sim's.

All of these settings together cut the starting model to 22% in sim, about its real-arm hit rate. The calibration error alone accounted for most of the drop. None of the settings makes the task impossible.

![Policy inputs under the nominal scene and v2 and v3 randomization](docs/report_media/randomization_samples.png)

*The policy's 128×96 inputs, overhead on top and wrist below: the nominal scene, four v2 draws (Tony's appearance protocol) and four v3 draws (per-camera exposure and contrast, wider camera pose). The speckles in v2 #2 are MuJoCo shadow artifacts at some randomized light angles (section 7).*

**Fine-tune:** 1M PPO steps from the refit model, with the new settings ramping up over the first 30%. It took 2.6 h.

**Evaluation:** a 3×3 grid of cube positions, 8 episodes per cell, in two conditions:
- plain sim with the 2:0:1 delay
- all v3 settings, as two independent runs pooled (these draws aren't seeded, so the runs are separate samples)

![Success by cube position, with and without the v3 settings](docs/report_media/grid_v3.png)

- **Fine-tuning helped where intended.** Under the v3 settings, success went from 23% to **49% at 800k**. The robot's left column improved the most, from 3/48 to 19/48. The row nearest the base improved from 4/48 to 13/48.
- **Training longer didn't help.** The 1M checkpoint scored worse than 800k in both conditions.
- **Trade-off:**
  - **800k:** 67% in plain sim, the starting model's level.
  - **600k:** 79% in plain sim, but 39% under the v3 settings.
  - **Significance:** both gaps are about 10–12 points, at p ≈ 0.09 each.
- **Choice:** the v3 settings are the closer stand-in for the real arm, so **800k is the candidate** for the next real-arm test, with 600k as the fallback.
- **Still unsolved:** the near-left corner. Every checkpoint scored 0/16 there except 800k (2/16).

### 4.11 Real-arm test of v3 and the grasp diagnosis (Nov 29)

**On the arm,** v3 800k reached the cube but often stopped 1–2 cm high. Watching the runs showed why: on the way down, one jaw landed on top of the cube instead of beside it, and the arm could not go lower. The policy did not shift sideways to fit the jaws around the cube.

**In sim,** [diagnose_grasps.py](so101_rl/diagnose_grasps.py) labels each episode by how it ended:
- success
- dropped beside the bin
- pushed the cube
- closed off centre, or closed too high
- slipped during the carry

It ran 12 episodes in each of the five weakest grid cells, under the v3 settings. For comparison, it also ran the scripted IK expert, which has no cameras and drives straight to the true cube pose.

![Outcome of each episode in the weak grid cells, for the IK expert and the v3 policies](docs/report_media/grasp_diagnosis.png)

- **Lateral grasp error is the policy's main grasp failure.** v3 800k first closed a median 1.3 cm off centre (90th percentile 2.9 cm), against 0.0 cm for the expert. This is the sim counterpart of the jaw landing on the cube.
- **Drops beside the bin.** The expert's drops are caused by the fitted servo response: delay alone left it at 36/36, while the fitted stiffness and damping alone caused every drop. With them, the arm lags its commands, so the expert releases before the cube is over the bin.
- **The lag is realistic, not double counted.** The sim arm reaches 90% of a step in 4–5 steps, plus 1–3 steps of delay: 5–8 in total. The real arm takes 6–10. Grip force was saturated either way, and gravity sag was under 0.1°.

### 4.12 Near-grasp starts (v4, v5) and the wrist camera refit

**Near-grasp starts.** If the policy rarely gets close to the cube off centre, it gets little practice fixing it. A new reset option ([envs.py](so101_rl/envs.py), `pregrasp_prob`) starts some episodes with the open gripper 2–8 cm above the cube:
- The pose comes from inverse kinematics. When the gripper can't point straight down at the far positions, the solver falls back to a tilted gripper, which places about 90% of the starts.
- The gripper can start off centre (`--pregrasp-xy`), so that descending straight would land a jaw on the cube, as on the real arm.
- Their share decays to zero over training, and these episodes are left out of the hard-layout statistics.

![A near-grasp start: overhead and wrist views](docs/report_media/near_grasp_start.png)

*A near-grasp start, overhead (left) and wrist (right): the open gripper is just above the cube.*

| Run | Start | Settings | Result |
|---|---|---|---|
| v4 | v3 800k | 30% near-grasp starts, ±1 cm off centre, 600k steps | Plain grid 2:0:1: 56–61/72 for the 300k–600k checkpoints, against 58/72 for v3 800k |
| v5 | v4 400k | 40% near-grasp starts, ±2 cm off centre, 3–8 cm high, 600k steps | From ±2 cm off-centre starts: 12–15/36, against 14/36 for v3 800k. Plain grid: 57/72 at 400k |

Neither run improved recovery in sim. A straight descent from a ±2 cm offset lands a jaw on the cube about a third of the time (6/20), and every checkpoint, v3 800k included, succeeded from only 33–42% of the off-centre starts. v5 400k had the best training check (95%) and was released for the arm test as `ppo-v5-recentre-400k`.

**Wrist camera refit (bd9c617).** Paired real/sim wrist frames at 10 grasp-height poses were fitted to the real outlines of the two jaws:
- **Outline error:** from 16.6 px to 2.1 px mean, at 320×240.
- **The change:** the optical centre moved 15.8 mm further along the viewing direction than the CAD estimate. Sideways it moved less than 2.5 mm, and the rotation changed by less than 0.6°.
- **Limits:** it is not board-based hand-eye calibration. It used one session and one gripper opening. Away from grasp height, the real and sim wrist views still differ by 10–25 px.

The v4 and v5 checks above were rerun in the refit scene.

### 4.13 The left-side miss: geometry ruled out

**On the arm,** v5 400k did well on cubes on the robot's right. Toward the left, its centring got steadily worse. The miss was always the same: the gripper stopped to the right of the cube and needed to go further left. That points to the shoulder pan.

**Geometry check.** [real_grasp_alignment.py](so101_rl/real_grasp_alignment.py) compared the real cube with the sim gripper over 43 teleoperated grasps from Youssef's recordings:
- **Real cube position:** the red blob in the overhead frame, back-projected onto the table and corrected for the visible side face.
- **Sim gripper position:** forward kinematics of the logged joints, with the joint offsets applied.

The fit suggested a pan offset error of −2.1 ± 0.45°. Testing the corrected offset on the arm (pan +3.0° → +0.9°) **changed nothing**, so the miss is not a pan calibration error. [lateral_check.py](so101_rl/lateral_check.py) is a hand-guided version of the same check for the arm. Its recording mode has not been tried on the arm yet. Overhead occlusion by the arm was also checked and is not specific to the left side.

### 4.14 Real images read differently: the paired test

The decisive test used the policy itself as the measuring instrument ([paired_real_sim.py](so101_rl/paired_real_sim.py)), on logs from the Nov 29 v5 runs:
1. **Pick a frame:** in each run, the frame 0.2 s before the gripper first closes.
2. **Place the sim cube:** fit its position and yaw so the sim wrist view's red cube matches the real one. This gave 24 cases, with the cube 4–18 mm to the robot's left of the jaw midpoint in all but one.
3. **Compare:** feed the policy the same joint readings with the real images, and again with the sim images rendered at that pose.

| Pan action (− = toward the robot's left, the needed correction) | Mean over 24 cases |
|---|---|
| Sim overhead + sim wrist | **−0.20** |
| Real overhead + real wrist | **+0.08** |
| Real wrist + sim overhead | −0.11 |
| Sim wrist + real overhead | −0.18 |

With sim images, v5 turns left to centre over the cube. With real images of the same scene, it doesn't. Both cameras contribute; the wrist camera more.

![Paired real and sim inputs at the same joints and cube pose, with the policy's pan action](docs/report_media/paired_real_sim.png)

*Three of the 24 cases: the real inputs and the sim inputs rendered at the same joint readings, with the cube at its fitted pose. The yellow dot on the sim bin is a debug marker. v5 turns left only on the sim inputs. v7 (section 4.15) turns left on the real ones too. Case 4 was held out from v7's training.*

**Which image difference matters?** [paired_ablation.py](so101_rl/paired_ablation.py) changed one image property at a time, in both directions:

![Pan action under single image changes, and real vs sim by model](docs/report_media/paired_pan.png)

*Left: v5 400k with one property changed at a time. Orange bars are changes that make sim look like real. The dashed lines mark the unchanged sim and real images. Right: the mean pan action on real and sim images for each model.*

- **Shadows are not the cue.** Softening the light or turning shadows off kept the correction (−0.18 and −0.37). So did blur plus noise.
- **Brightness and cube colour, together, are the cue.** The real table is grey; the sim table renders clipped white. The real cube is darker and slightly magenta (wrist RGB 126/35/46, against the sim's 158/26/20).
  - **Sim made real-like:** darkening the sim images or recolouring the cube each weakened the correction a little. All the real-like changes together removed it (−0.01).
  - **Real made sim-like:** brightening the real table to white and recolouring the cube to the sim red restored most of it (−0.15).

### 4.15 Closing the image gap: v6 and v7

**v6: randomize the cue.** A new opt-in randomization factor, `soft_light` ([randomization_ranges_v4_softlight.json](so101_rl/randomization_ranges_v4_softlight.json)):
- **Soft light:** moves part of the light into an even, shadow-free fill.
- **Shadows off** in 30% of episodes.
- **Cube colour:** hue, saturation and brightness varied to cover the real cube.

A MuJoCo detail mattered here: a shadow also blocks the light's own ambient term, so the shadow-free fill has to come from the headlight. With only the v3 factors on, the v3 draws are unchanged (checked on 200 samples).

v6 fine-tuned v5 400k for 500k steps with this factor (1.8 h). It only narrowed the gap. On real images, the pan action was still positive (+0.10 to +0.17 at 100k–300k), and the sim-image correction weakened (−0.06 to −0.11).

**v7: train the image heads to agree** ([finetune_consistency.py](so101_rl/finetune_consistency.py)). This is a supervised fine-tune on paired frames, not PPO:
- **Pairs** ([build_real_pairs.py](so101_rl/build_real_pairs.py)): every policy frame of the 24 runs, from the start up to the case frame, paired with the sim render at the logged joints and the fitted cube pose. Frames where the real and sim cube masks disagree (IoU < 0.5) were dropped, since the cube may have been pushed or the wrist view is off away from grasp height. That leaves 537 pairs.
- **Real-frame target:** on each real frame (plus 4 copies with mild colour and brightness jitter), the student must output what the frozen v5 outputs on the paired sim frame. A small extra term matches the keypoint features.
- **Sim anchor:** on the sim pair frames, plus 2,278 frames from fresh randomized rollouts, the student must keep v5's own actions.
- **Trained:** only the image heads (the keypoint layer, its projection and the softmax temperature). The ImageNet backbones, the actor, the critic and the joint-state branch are unchanged from v5 400k.
- **Hold-out:** every fourth case (6 of 24) was kept out of training.

| | v5 400k | v6 (100k–300k) | **v7** |
|---|---|---|---|
| Pan on real images, all 24 cases | +0.08 | +0.10 to +0.17 | **−0.22** |
| Pan on sim images, same cases | −0.20 | −0.06 to −0.11 | −0.19 |
| Held-out 6 cases, pan on real images (v5 on sim: −0.26) | +0.03 | | **−0.28** |
| Plain sim, 3×3 grid, 2:0:1 delay | 57/72 | | 58/72 |

v7 reads the real images the way v5 reads sim ones, including on the held-out cases, and its sim performance is unchanged. It is released as the pre-release `ppo-v7-consistency` for the real-arm test.

**Limits:**
- **One session:** all real frames are from one session (Nov 29, about 20:10–21:00) under one lighting, and 18 of the 24 cases were used in training.
- **Near-grasp frames only:** further from the table, the wrist view still disagrees.
- **Pan is a proxy:** the pan action is a stand-in for centring. The real test is whether the jaws now go around the cube.
- **One seed.**

---

## 5. Evaluation methodology

- **Selection and testing are kept apart.** Checkpoints are chosen on Tony's validation suite. The reserved final test was run once for v1 and is only a "second look" for v2. The fresh `heldout_v2` suite was built before any v2 result and is still frozen.
- **Protocols written in advance:** [PROTOCOL.md](so101_rl/outputs/suite_eval/PROTOCOL.md) (v1) and [PROTOCOL_v2.md](so101_rl/outputs/suite_eval/PROTOCOL_v2.md) fix the candidate checkpoints, the delays and the selection rule: highest total success over 3 delays, ties going to collision-free success, then to the later step.
- **Success definition:** Tony's placement check, plus contact checks at every physics substep. Self-contact, tipping and curtain contact all count as prohibited.
- **Uncertainty:** results are reported as counts with Wilson 95% intervals ([report_final_test.py](so101_rl/report_final_test.py)). With 20–72 episodes per number, differences under about 15 points are treated as noise.
- **Closed-loop only:** offline action error did not predict success, so every success rate in this report comes from running the policy.
- **Paired real/sim inputs** (from Nov 29): the policy's action on real frames is compared with its action on sim frames rendered at the same joints and fitted cube pose. This separates "the policy sees the scene differently" from "the scene or the arm is different". The pan numbers in 4.14–4.15 are this kind of open-loop check, not success rates.

---

## 6. Engineering challenges

| Challenge | What happened | Mitigation |
|---|---|---|
| Laptop sleep during overnight runs | Windows Modern Standby paused training when the display turned off, even with a system-awake request held | A keep-awake wrapper that also requests the display; power settings set to never sleep (restore with `restore_power_settings.ps1`) |
| Out of memory (`WinError 1455`) | Each evaluation spawns 8 sim processes at about 2.3 GB of committed memory. Running evaluation beside two training runs exhausted the page file and killed a run | At most 2 evaluation workers beside training; evaluation on CPU; `--resume` for PPO; one task per worker process |
| GPU memory | Six GPU evaluation workers beside training filled the 8 GB GPU | Evaluation on CPU (`--device cpu`) |
| Memory leak in the suite evaluator | About 8 GB per long-lived worker | Grouped tasks, `maxtasksperchild=1` |
| Slow full-resolution augmentation | Tony's effects at 640×480 dominated the step time | Effects applied at policy resolution, blur and noise scaled by width/640; checked to within 0.2–1.9 grey levels; 13× faster |
| Import shadowing | The repo's `recording` package hid Tony's overlay modules | Load the overlay by file path |
| Scene changes break old models and data | Measured scene, curtain fix and camera refit each changed the observations | Re-render datasets from archived states (`make_perturbed_parallel.py --clean`); keep the scene/camera version with each run; release notes say which scene a model needs |
| Git LFS false "modified" files | 18 assets are stored as plain files although `.gitattributes` routes them through LFS | A local `.git/info/attributes` override. The team-level fix is still open |
| Display-idle rendering | One overnight grid run took 17 h with OpenGL context warnings | Rerun in daytime. Totals matched the overnight run, so the warnings were harmless |
| Randomized grid not seeded | Repeated randomized grid runs gave different cells | Treat repeats as independent samples and pool them |
| Soft light had no effect at first | MuJoCo shadows also block a light's own ambient term, so raising it did not fill the shadows | Move the fill to the headlight ambient |
| Pairs away from grasp height | The wrist refit only holds near the table, so earlier frames' cube masks disagree | Drop pairs whose real and sim cube masks overlap less than IoU 0.5 |
| Moving data between machines | Real runs are recorded on another machine | Share run logs and model bundles as GitHub release assets |

---

## 7. Lessons learned

1. **Check the cameras before blaming the policy.** The two largest sim-to-real gaps were camera geometry: the field of view and distortion, then a 7 cm pose error. Neither showed up in sim-only results. Paired real/sim frames at matching joint readings found the pose error in an afternoon.
2. **Delay is a property of the action interface, not just something to train against.** Randomizing the delay during training didn't help. Changing what each action is added to fixed it without retraining.
3. **Attribute gains carefully.** In v2, the nominal pilot matched the randomized one, so the improvement came from the keypoint head and hard-layout sampling, not from randomization.
4. **Randomization needs a policy that can still succeed.** Full-strength ranges gave PPO no successes to learn from. A curriculum plus per-factor caps made randomized training work.
5. **Choose the benchmark that matches the deployment target.** Plain-sim checks favored 600k; the real-like v3 settings favored 800k. Which checkpoint is "best" depends on the benchmark.
6. **Make each fix a single, testable change.** The resync rule, the curtain fix, the camera refit and the joint offsets each landed as an isolated commit, with a test or a before/after measurement.
7. **A geometrically correct scene can still look different to the policy.** The left-side miss looked like a pan calibration error and was fitted as one, but correcting the offset changed nothing. Swapping real and sim images at the same pose showed the policy simply did not see the offset on real images.
8. **Use the real failure to build the check.** The paired test turned 24 real grasps into a measurement that takes minutes in sim. It also became the acceptance test and, through the pairs, the training data for v7.
9. **Broad randomization is a blunt tool for a specific gap.** v6 randomized the cue the ablation found and only narrowed the gap. Training directly on paired real/sim frames closed it.

---

## 8. Open items and next steps

1. **Real-arm test of v7 vs v5 400k:**
   - the same cube positions, from the robot's right to its left
   - each failure labeled: stuck on top of the cube, pushed, closed off centre, dropped, or stalled
   - start with `run_real.py --dry-run --show`
   - a session under different lighting, to see whether v7's fix holds outside the one session it was trained on
   - send the run logs back: the paired test is then rerun on them, and if the gap returns, v7 is fine-tuned again on the combined pairs
2. **Camera validation, remaining parts** ([docs/sim2real.md](docs/sim2real.md)):
   - landmarks in a shared frame at several matched poses, with held-out views
   - a wrist fit that also holds away from grasp height (now 10–25 px off there), ideally from board-based hand-eye calibration
3. **Unbiased result for the current recipe:** run the frozen `heldout_v2` suite once on 3 seeds per condition (PROTOCOL_v2). This needs a retrain in the corrected scene, since the v2 seeds and datasets were built with the old camera.
4. **Nominal vs randomized at equal recipe** (the proposal's core question): the v2 pilot shows no difference in sim. The real-arm comparison is still to come.
5. **Policy jitter:** PPO policies reverse direction 1.5–5 times per second per joint, against 0.7–1.8 in the human demos. Candidate fixes are a penalty on action changes, a low-pass filter at deployment, or ACT-style temporal smoothing.
6. **Shadow artifacts:** some randomized light angles produce MuJoCo shadow-map speckles (v2 #2 in the randomization figure). Check whether a shadow bias or light-angle limit removes them, and whether Tony's renders have them too.
7. **Near-base and near-left cube positions** remain the weakest region in every iteration.
8. **Recovering from an off-centre approach** is still weak in sim (about a third of off-centre starts succeed), even after training on such starts (v4, v5).

---

## 9. Reproducing the main results

```powershell
conda activate lerobot; cd so101_rl
# demo dataset (clean re-render with the current camera; noise copies for BC)
python make_perturbed_parallel.py --source <release>/datasets/sim-varying-1-visual-v1 --name physical-v1 --clean --workers 6
# v3 fine-tune from the released refit model
python train_ppo.py --bc outputs\deploy\ft_refit_randomized_s1_500k\model.zip --run-name ft_real_v3_s1 --seed 1 `
  --steps 1000000 --warmup-steps 20000 --n-envs 8 --lr 1e-5 --clip 0.1 --target-kl 0.02 --episode-steps 750 `
  --randomize appearance camera friction actuator calibration --randomize-ranges randomization_ranges_v3_real.json `
  --randomize-curriculum 0.3 --hard-layouts 0.5 --train-encoder --eval-delay 2:0:1 3:0:2 --eval-every 100000
# grid evaluation, plain and with the v3 settings
python grid_eval.py --policies outputs\ppo\ft_real_v3_s1\model_800000.zip --grid 3 --episodes 8 --delay 2:0:1
python grid_eval.py --policies outputs\ppo\ft_real_v3_s1\model_800000.zip --grid 3 --episodes 8 `
  --randomize appearance camera friction actuator calibration
# Tony's suites (validation for selection, final test once)
python eval_suite.py --help
# grasp diagnosis in the weak cells
python diagnose_grasps.py --help
# paired real/sim test on real run logs (build the cases once, then evaluate any bundle)
python paired_real_sim.py build (Get-ChildItem <runs> -Directory).FullName --out outputs\paired\v5_cases.npz
python paired_real_sim.py eval outputs\paired\v5_cases.npz outputs\deploy\ft_real_v7_consistency_s1
python paired_ablation.py outputs\paired\v5_cases.npz outputs\deploy\ft_real_v5_recentre_s1_400k
# v7: real/sim pairs, then the image-head consistency fine-tune
python build_real_pairs.py outputs\paired\v5_cases.npz <runs> --out outputs\paired\pairs_v5.npz
python finetune_consistency.py --help
# real arm (dry run first)
python run_real.py <bundle> --overhead <idx> --wrist <idx> --dry-run --show
```

**Released models** (GitHub releases on `tonyli2/rl-so101`):
- `ppo-v7-consistency` (pre-release): v5 400k with image heads fine-tuned on real/sim pairs. **Current candidate.**
- `ppo-v5-recentre-400k` (pre-release): near-grasp starts, tested on the arm Nov 29.
- `ppo-v3-real-robustness-800k`: the v3 800k and 600k checkpoints, tested on the arm Nov 29.
- `ppo-v2-randomized-refit-500k`: the refit model that v3 started from.
- `ppo-v2-randomized-s1-1300k`: superseded; trained with the old camera pose.

**Branches:**
- `kammy`: main development.
- `sim2real-robustness`: v3 and later (randomization settings, near-grasp starts, the paired tools, v7).
- `main`: shared scene, camera and calibration changes.

**Where the results are:**
- `so101_rl/outputs/suite_eval/`: suite results
- `so101_rl/outputs/ppo/<run>/eval_history.json`: training checks
- `so101_rl/outputs/grid_eval/`: grid results
- `so101_rl/outputs/diag_grasp/`: grasp diagnosis
- `so101_rl/outputs/paired/`: paired cases, pairs, ablation and per-model paired results

The figures in this report are in [docs/report_media/](docs/report_media/).
