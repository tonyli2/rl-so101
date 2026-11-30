"""Evaluate a single-tick student on the corrected ACT comparison cases."""

import argparse
import json
import os
import time
from functools import partial
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive")
    return args


def rollout_deferred(checkpoint, output, *, limit=None):
    step = checkpoint.stem.removeprefix("actor-")
    schedule = checkpoint.parent / "rollout-schedule.json"
    if (
        limit is not None
        or not step.isdecimal()
        or output.resolve() != checkpoint.parent.resolve() / f"validation-{step}"
        or not schedule.is_file()
    ):
        return False
    allowed = json.loads(schedule.read_text())["steps"]
    if int(step) in allowed:
        return False
    output.mkdir(parents=True, exist_ok=False)
    summary = {"status": "deferred", "checkpoint": checkpoint.name}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return True


if __name__ == "__main__":
    args = parse_args()
    if rollout_deferred(args.checkpoint, args.output, limit=args.max_cases):
        raise SystemExit(0)

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from evaluate_suite import summarize  # noqa: E402
from learning.placement import PlacementReward  # noqa: E402
from learning.student_actions import ABSOLUTE, RELATIVE  # noqa: E402
from learning.student_policy import StudentActor  # noqa: E402
from learning.visual_test_suite import VisualScenarioEnv  # noqa: E402
from lerobot.envs.utils import FreezeAfterEpisodeEnd  # noqa: E402
from lerobot.scripts.lerobot_eval import rollout  # noqa: E402
from lerobot.utils.random_utils import set_seed  # noqa: E402
from recording.archive import sha256_file  # noqa: E402


class IdentityProcessor:
    def reset(self):
        pass

    def __call__(self, value):
        return value


class StudentRolloutPolicy(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def reset(self):
        pass

    def select_action(self, observation):
        device = self.actor.action_mean.device
        inputs = {
            key: observation[key].to(device)
            for key in (*self.actor.camera_keys, "observation.state")
        }
        return self.actor.command(self.actor(inputs), inputs["observation.state"])


class StudentScenarioEnv(VisualScenarioEnv):
    """Record approach and grasp progress using the same physics as ACT evaluation."""

    def __init__(self, suite, case_index, *, camera_size=None):
        super().__init__(suite, case_index)
        if camera_size is not None:
            self.height, self.width = camera_size
            image = gym.spaces.Box(0, 255, (*camera_size, 3), np.uint8)
            self.observation_space.spaces["pixels"] = gym.spaces.Dict(
                dict.fromkeys(self.cameras, image)
            )

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        self.placement = PlacementReward(self._ensure_world())
        data = self.placement.world.data
        self.initial_cube = data.xpos[self.placement.cube].copy()
        self.closest = float(
            np.linalg.norm(data.site_xpos[self.placement.site] - self.initial_cube)
        )
        self.peak_cube_rise = 0.0
        self.first_grasp = None
        self.first_lift = None
        return result

    def step(self, action):
        result = super().step(action)
        placement = self.placement
        data = placement.world.data
        self.closest = min(
            self.closest,
            float(np.linalg.norm(data.site_xpos[placement.site] - self.initial_cube)),
        )
        self.peak_cube_rise = max(
            self.peak_cube_rise,
            float(data.xpos[placement.cube, 2] - self.initial_cube[2]),
        )
        stages = placement.stages()
        if stages["grasped"] and self.first_grasp is None:
            self.first_grasp = self._steps
        if stages["lift"] >= 0.5 and self.first_lift is None:
            self.first_lift = self._steps
        if self.outcome:
            self.outcome["progress"] = {
                "closest_gripperframe_to_initial_cube_mm": 1000 * self.closest,
                "peak_cube_rise_mm": 1000 * self.peak_cube_rise,
                "first_grasp_tick": self.first_grasp,
                "first_lift_tick": self.first_lift,
            }
        return result


def evaluate(checkpoint, suite, output, *, limit=None, actor=None):
    if rollout_deferred(checkpoint, output, limit=limit):
        return
    manifest = json.loads((suite / "manifest.json").read_text())
    if not (
        manifest.get("overhead_camera_refit") and manifest.get("appearance_protocol")
    ):
        raise ValueError("Expected a corrected visual rollout suite")
    for filename, field in (
        ("model.mjb", "model_sha256"),
        ("states.npz", "states_sha256"),
    ):
        if sha256_file(suite / filename) != manifest[field]:
            raise ValueError(f"Incorrect suite checksum for {filename}")
    config = json.loads((checkpoint.parent / "config.json").read_text())
    refit = config.get("wrist_camera_refit")
    suite_refit = manifest.get("wrist_camera_refit")
    if bool(refit) != bool(suite_refit) or (
        refit and any(suite_refit.get(key) != value for key, value in refit.items())
    ):
        raise ValueError("Checkpoint and rollout suite use different wrist poses")
    head_type = config.get("head_type", "flat")
    keypoints = head_type == "keypoints"
    image_size = (
        StudentActor.keypoint_image_size if keypoints else StudentActor.image_size
    )
    if (
        config["hz"] != manifest["fps"]
        or tuple(config["camera_keys"]) != StudentActor.camera_keys
        or head_type not in ("flat", "keypoints")
        or tuple(config["image_size"]) != image_size
        or config["action"] not in (ABSOLUTE, RELATIVE)
    ):
        raise ValueError("Checkpoint and simulator observation/action contracts differ")
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(1000)
    actor_source = "in process" if actor is not None else "checkpoint"
    if actor is None:
        stats = json.loads((checkpoint.parent / "normalization.json").read_text())
        actor = StudentActor(stats, head_type=head_type)
        actor.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
    elif actor.action_mean.device.type != "cuda" or actor.head_type != head_type:
        raise ValueError(
            "In-process rollout evaluation requires the matching CUDA actor"
        )
    if actor.action_type != config["action"]:
        raise ValueError("Actor normalization and checkpoint action mode disagree")
    policy = StudentRolloutPolicy(actor).cuda().eval()

    batch_size = 2
    cases = manifest["cases"][:limit] if limit is not None else manifest["cases"]
    output.mkdir(parents=True, exist_ok=False)
    conditions = {
        "suite_sha256": sha256_file(suite / "manifest.json"),
        "checkpoint_sha256": sha256_file(checkpoint),
        "actor_source": actor_source,
        "batch_size": batch_size,
        "precision": "fp16 encoder, fp32 head" if keypoints else "bf16",
        "camera_render_size": list(image_size)
        if keypoints
        else [manifest["height"], manifest["width"]],
        "tf32": True,
        "seed": 1000,
        "action_selection": "deterministic Gaussian mean, one action per observation",
        "case_ids": [case["id"] for case in cases],
    }
    (output / "execution.json").write_text(json.dumps(conditions, indent=2) + "\n")
    started = time.monotonic()
    records = []
    for start in range(0, len(cases), batch_size):
        indices = range(start, min(start + batch_size, len(cases)))

        def factory(index):
            return FreezeAfterEpisodeEnd(
                StudentScenarioEnv(
                    suite, index, camera_size=image_size if keypoints else None
                )
            )

        vector = gym.vector.SyncVectorEnv(
            [partial(factory, index) for index in indices],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
        try:
            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16, enabled=not keypoints),
            ):
                rollout(
                    vector,
                    policy,
                    *(IdentityProcessor() for _ in range(4)),
                    seeds=[1000] * len(indices),
                )
            for index, wrapped in zip(indices, vector.envs, strict=True):
                env = wrapped.env
                case = cases[index]
                if not env.outcome:
                    raise RuntimeError(f"Rollout did not finish: {case['id']}")
                target = np.asarray(env.targets)
                positions = np.asarray(env.positions)
                record = {
                    "scenario_id": case["id"],
                    "family": case["family"],
                    "primary": case["primary"],
                    **env.outcome,
                    "target_acceleration_rms_per_joint": (
                        np.sqrt(np.mean(np.diff(target, n=2, axis=0) ** 2, axis=0))
                        * manifest["fps"] ** 2
                    ).tolist(),
                }
                (output / f"{case['id']}.json").write_text(
                    json.dumps(record, indent=2, allow_nan=False)
                )
                np.savez_compressed(
                    output / f"{case['id']}.npz",
                    targets=target,
                    positions=positions,
                    velocities=env.velocities,
                )
                records.append(record)
                print(
                    case["id"],
                    record["task_success"],
                    record["collision_free_success"],
                    flush=True,
                )
        finally:
            vector.close()
    summary = summarize(suite, checkpoint.stem, records)
    progress = [record["progress"] for record in records]
    summary["progress"] = {
        "grasped_cases": sum(row["first_grasp_tick"] is not None for row in progress),
        "lifted_cases": sum(row["first_lift_tick"] is not None for row in progress),
        "median_closest_gripperframe_to_initial_cube_mm": float(
            np.median(
                [row["closest_gripperframe_to_initial_cube_mm"] for row in progress]
            )
        ),
    }
    summary["elapsed_seconds"] = time.monotonic() - started
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    evaluate(args.checkpoint, args.suite, args.output, limit=args.max_cases)
