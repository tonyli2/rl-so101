"""Collect training-layout ACT attempts for student actor and critic pretraining."""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from learning.placement import PlacementMilestones, PlacementReward  # noqa: E402
from learning.student_critic_targets import (
    DEADLINE,
    FEATURES,
    GAMMA,
    SETTLE_TICKS,
    critic_observation,
    discounted_returns,
)  # noqa: E402
from learning.student_scene import FrozenACT, TrainingScene  # noqa: E402
from recording.archive import capture_state, sha256_file  # noqa: E402
from recording.schema import applied_action  # noqa: E402
from recording.self_collision import RecordingCollisionChecker  # noqa: E402
from recording.visual_randomization import apply_profile, augment_image, sample_profile  # noqa: E402


class TeacherScene(TrainingScene):
    def __init__(self, bundle, profile, near_layout=False, camera_size=(480, 640)):
        super().__init__(bundle, camera_size=camera_size)
        self.profile = profile
        self.near_layout = near_layout

    def _ensure_world(self):
        created = self._world is None
        world = super()._ensure_world()
        if created:
            apply_profile(world.model, self.profile)
        return world

    def _obs(self, world):
        observation = super()._obs(world)
        for camera_index, (key, image) in enumerate(observation["pixels"].items()):
            observation["pixels"][key] = augment_image(
                image, self.profile, camera_index, self._steps
            )
        return observation

    def _sample_layout(self, start_index):
        if not self.near_layout:
            return super()._sample_layout(start_index)
        world = self._ensure_world()
        cube = world.data.xpos[world.cube_bodies[0]].copy()
        return self.sampler.sample(near=(cube, self.start_bins[start_index]))


def run_attempt(scene, teacher, seed):
    observation, layout = scene.reset(seed=seed)
    teacher.reset()
    world = scene._ensure_world()
    checker = RecordingCollisionChecker(world.model)
    reward_model = PlacementReward(world)
    events = PlacementMilestones()
    contact = None

    def check_contact(model, data):
        nonlocal contact
        if contact is None:
            contact = checker.check(data)

    scene.physics_step_callback = check_contact
    archives = [capture_state(world.model, world.data)]
    states, actions, controls, rewards = [], [], [], []
    for tick in range(DEADLINE):
        states.append(critic_observation(world, events, scene._settled_steps, tick))
        request = teacher.action(observation, scene.manifest["instruction"])
        observation, _, success, truncated, _ = scene.step(request)
        check_contact(world.model, world.data)
        action, control = applied_action(world)
        actions.append(action)
        controls.append(control)
        archives.append(capture_state(world.model, world.data))
        off_table = bool(world.data.xpos[world.cube_bodies[0], 2] < -0.03)
        invalid = contact is not None or off_table
        scores = events.score_state(
            world, reward_model, success=success, invalid=invalid
        )
        rewards.append(
            scores["task_reward"] + scores["milestone_reward"] - scores["time_penalty"]
        )
        if invalid or success or truncated:
            break
    outcome = "timeout"
    if contact:
        outcome = "collision"
    elif off_table:
        outcome = "cube_off_table"
    elif success:
        outcome = "success"
    metadata = {
        **layout,
        "seed": seed,
        "profile": scene.profile,
        "outcome": outcome,
        "first_contact": contact,
        "ticks": len(actions),
        "milestones": sorted(events.achieved),
    }
    return dict(
        metadata=json.dumps(metadata, allow_nan=False),
        states=np.stack(archives),
        state=np.stack(states),
        action=np.stack(actions),
        controls=np.stack(controls),
        rewards=np.asarray(rewards, dtype=np.float32),
        returns=discounted_returns(rewards),
        feature_groups=FEATURES,
        gamma=GAMMA,
    )


def collect(bundle, output, successes, max_attempts, seed, near_layouts_after=None):
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    checkpoint = Path(manifest["checkpoint"])
    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "bundle": str(bundle.resolve()),
        "bundle_manifest_sha256": sha256_file(manifest_path),
        "teacher_checkpoint": str(checkpoint),
        "teacher_sha256": sha256_file(checkpoint / "model.safetensors"),
        "temporal_ensemble_coeff": 0.01,
        "inference": {"batch_size": 1, "precision": "fp16", "tf32": True},
        "seed": seed,
        "gamma": GAMMA,
        "deadline": DEADLINE,
        "settle_ticks": SETTLE_TICKS,
    }
    path = output / "collection.json"
    if path.exists():
        if json.loads(path.read_text()) != provenance:
            raise ValueError("Cannot resume a collection with different inputs")
    else:
        path.write_text(json.dumps(provenance, indent=2) + "\n")
    done = sorted(output.glob("attempt-*.npz"))
    clean = 0
    for i, attempt in enumerate(done):
        if attempt.name != f"attempt-{i:06d}.npz":
            raise ValueError("The attempt sequence is incomplete")
        with np.load(attempt) as archive:
            clean += json.loads(archive["metadata"].item())["outcome"] == "success"

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    teacher = FrozenACT(checkpoint)
    for i in range(len(done), max_attempts):
        if clean >= successes:
            break
        profile = sample_profile(i, i % 3, seed=seed)
        near_layout = near_layouts_after is not None and i >= near_layouts_after
        scene = TeacherScene(bundle, profile, near_layout=near_layout)
        started = time.monotonic()
        try:
            data = run_attempt(scene, teacher, seed + i)
        finally:
            scene.close()
        final = output / f"attempt-{i:06d}.npz"
        temporary = final.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **data)
        temporary.replace(final)
        info = json.loads(data["metadata"])
        clean += info["outcome"] == "success"
        print(
            json.dumps(
                {
                    "attempt": i + 1,
                    "clean_successes": clean,
                    "outcome": info["outcome"],
                    "layout_sampling": "near_training_layout"
                    if near_layout
                    else "independent",
                    "ticks": info["ticks"],
                    "wall_seconds": time.monotonic() - started,
                }
            ),
            flush=True,
        )
    print(
        f"Collected {clean} clean successes from {len(list(output.glob('attempt-*.npz')))} attempts",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--successes", type=int, default=50)
    parser.add_argument("--max-attempts", type=int, default=150)
    parser.add_argument("--seed", type=int, default=810000)
    parser.add_argument(
        "--near-layouts-after",
        type=int,
        help="After this many attempts, sample near a paired human training layout.",
    )
    args = parser.parse_args()
    if not 0 < args.successes <= args.max_attempts:
        parser.error("Require a positive success target no larger than max attempts")
    collect(
        args.bundle,
        args.output,
        args.successes,
        args.max_attempts,
        args.seed,
        args.near_layouts_after,
    )


if __name__ == "__main__":
    main()
