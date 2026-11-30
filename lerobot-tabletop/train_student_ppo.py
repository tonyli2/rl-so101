"""Warm-start standard single-tick PPO from offline student actor and value weights."""

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from functools import partial
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from evaluate_student import evaluate  # noqa: E402
from learning.student_actions import ABSOLUTE, RELATIVE  # noqa: E402
from learning.student_critic_targets import FEATURES, GAMMA  # noqa: E402
from learning.student_policy import StudentActor  # noqa: E402
from learning.student_ppo import (  # noqa: E402
    CRITIC_SIZE,
    FrozenStudentFeatures,
    StudentPPOPolicy,
    StudentTask,
)
from lerobot.utils.random_utils import seeded_context  # noqa: E402
from recording.archive import sha256_file  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

NUM_ENVS, ROLLOUT_TICKS, BATCH_SIZE = 8, 250, 250
EPOCHS, LR = 4, 1e-5
MILESTONES = (
    "grasp",
    "lift",
    "above_bin",
    "is_success",
    "collision",
    "off_table",
    "deadline",
)


def parameter_digest(module):
    digest = hashlib.sha256()
    for name, parameter in module.state_dict().items():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class TrainingProgress(BaseCallback):
    """Report trajectory outcomes and verify the first batch's stored probabilities."""

    def __init__(self, output, baseline_actor):
        super().__init__()
        self.output = output
        self.window, self.total = Counter(), Counter()
        self.first_probability_error = None
        self.baseline_actor = baseline_actor
        self.initial_command_error = None
        self.environment_command_error = None

    @torch.inference_mode()
    def _on_training_start(self):
        if self.baseline_actor is None:
            return
        actor, policy = self.baseline_actor, self.model.policy
        obs = {
            key: torch.as_tensor(value, device=policy.device)
            for key, value in self.model._last_obs.items()
        }
        env = self.training_env
        pixels = {
            key: torch.as_tensor(value, device=policy.device).permute(0, 3, 1, 2)
            for key, value in env.first_rgb.items()
        }
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=actor.head_type == "flat"
        ):
            views = actor.encode_images(pixels)
        measured = obs["observation.state"]
        target = actor.command(actor.forward_features(views, measured), measured)
        normalized = policy.get_distribution(obs).mode()
        actual = policy.actor.command(normalized, measured)
        torch.testing.assert_close(actual, target, rtol=0, atol=1e-5)
        self.initial_command_error = float((actual - target).abs().max())
        if actor.action_type == RELATIVE:
            (applied,) = env.env_method(
                "applied_command", normalized[0].cpu().numpy(), indices=0
            )
            target_command = target[0].cpu().numpy()
            np.testing.assert_allclose(applied, target_command, rtol=0, atol=2e-5)
            self.environment_command_error = float(
                np.max(np.abs(applied - target_command))
            )
        self.baseline_actor = None
        env.first_rgb = None

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done:
                counts = {stage: int(info[stage]) for stage in MILESTONES}
                counts["episodes"] = 1
                self.window.update(counts)
                self.total.update(counts)
        if self.num_timesteps % 10000 == 0:
            record = {
                "transitions": self.num_timesteps,
                "recent": self.window,
                "total": self.total,
            }
            with (self.output / "training-outcomes.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            self.window.clear()
        return True

    def _on_rollout_end(self):
        if self.first_probability_error is not None:
            return
        buffer = self.model.rollout_buffer
        policy = self.model.policy
        obs = {
            key: torch.as_tensor(value[0], device=policy.device)
            for key, value in buffer.observations.items()
        }
        actions = torch.as_tensor(buffer.actions[0], device=policy.device)
        with torch.inference_mode():
            values, log_prob, _ = policy.evaluate_actions(obs, actions)
        np.testing.assert_allclose(
            values.flatten().cpu().numpy(), buffer.values[0], atol=1e-5
        )
        difference = np.abs(log_prob.cpu().numpy() - buffer.log_probs[0])
        self.first_probability_error = float(difference.max())
        if self.first_probability_error > 1e-5:
            raise ValueError(
                "The PPO rollout and update disagree on action likelihoods"
            )


def write_status(output, record):
    path = output / "status.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(path)


def train(
    bundle,
    reference,
    actor_root,
    critic_root,
    suite,
    output,
    checkpoints,
    seed=22,
    *,
    actor_checkpoint=None,
    check_only=False,
):
    if (
        not checkpoints
        or sorted(set(checkpoints)) != checkpoints
        or any(n <= 0 or n % (NUM_ENVS * ROLLOUT_TICKS) for n in checkpoints)
    ):
        raise ValueError(
            "Checkpoints must increase in whole 2,000-transition PPO batches"
        )
    actor_file = actor_checkpoint or (actor_root / "actor-200000.pt")
    critic_file = critic_root / "critic.pt"
    stats = json.loads((actor_root / "normalization.json").read_text())
    config = json.loads((actor_root / "config.json").read_text())
    critic_config = json.loads((critic_root / "config.json").read_text())
    head_type = config.get("head_type", "flat")
    image_size = tuple(config["image_size"])
    expected_size = (
        StudentActor.keypoint_image_size
        if head_type == "keypoints"
        else StudentActor.image_size
    )
    if (
        config["action"] not in (ABSOLUTE, RELATIVE)
        or stats.get("action_type", ABSOLUTE) != config["action"]
        or config["hz"] != 30
        or head_type not in ("flat", "keypoints")
        or image_size != expected_size
        or critic_config["gamma"] != GAMMA
        or critic_config["feature_groups"] != FEATURES
    ):
        raise ValueError("Warm-start observation, action, or critic discount mismatch")
    refit = config.get("wrist_camera_refit")
    for scene in (bundle, suite):
        scene_refit = json.loads((scene / "manifest.json").read_text()).get(
            "wrist_camera_refit"
        )
        if bool(refit) != bool(scene_refit) or (
            refit and any(scene_refit.get(key) != value for key, value in refit.items())
        ):
            raise ValueError(f"PPO actor and {scene} use different wrist poses")
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(
        json.dumps(
            {
                **{
                    key: config[key]
                    for key in ("action", "hz", "camera_keys", "image_size")
                },
                "actor_sha256": sha256_file(actor_file),
                "head_type": head_type,
                "wrist_camera_refit": refit,
                "critic_sha256": sha256_file(critic_file),
                "suite_sha256": sha256_file(suite / "manifest.json"),
                "train_layout": "training families with the existing near-trajectory cube/bin sampler",
                "reward": "pretrained critic milestone reward and 900-tick deadline",
                "seed": seed,
                "gamma": GAMMA,
                "environments": NUM_ENVS,
                "rollout_ticks_per_env": ROLLOUT_TICKS,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "learning_rate": LR,
                "checkpoints": checkpoints,
                "clip_range": 0.1,
                "target_kl": 0.02,
            },
            indent=2,
        )
        + "\n"
    )
    (output / "normalization.json").write_text(json.dumps(stats, indent=2) + "\n")
    if not torch.cuda.is_available() or (
        head_type == "flat" and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("The visual student requires a compatible CUDA GPU")
    print(f"PPO GPU {torch.cuda.get_device_name(0)}", flush=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    render_size = image_size if head_type == "keypoints" else (480, 640)
    env = FrozenStudentFeatures(
        SubprocVecEnv(
            [
                partial(StudentTask, bundle, stats, reference, render_size)
                for _ in range(NUM_ENVS)
            ],
            start_method="spawn",
        ),
        image_size=image_size,
    )
    status = {"phase": "training", "transitions": 0, "checks": []}
    write_status(output, status)
    try:
        model = PPO(
            StudentPPOPolicy,
            env,
            policy_kwargs={
                "stats": stats,
                "critic_size": CRITIC_SIZE,
                "head_type": head_type,
            },
            n_steps=ROLLOUT_TICKS,
            batch_size=BATCH_SIZE,
            n_epochs=EPOCHS,
            learning_rate=LR,
            gamma=GAMMA,
            gae_lambda=0.95,
            clip_range=0.1,
            target_kl=0.02,
            vf_coef=0.5,
            max_grad_norm=0.5,
            seed=seed,
            device="cuda",
            verbose=1,
        )
        actor, critic = model.policy.actor, model.policy.critic
        actor_weights = torch.load(actor_file, weights_only=True, map_location="cpu")
        actor.load_state_dict(actor_weights)
        baseline = StudentActor(stats, head_type=head_type)
        baseline.load_state_dict(actor_weights)
        progress = TrainingProgress(output, baseline.cuda().eval())
        del actor_weights, baseline
        critic.load_state_dict(
            torch.load(critic_file, weights_only=True, map_location="cpu")
        )
        env.actor = actor
        actor_start, critic_start, encoder_start = map(
            parameter_digest, (actor, critic, actor.encoder)
        )
        started = time.monotonic()
        model.learn(
            NUM_ENVS * ROLLOUT_TICKS, callback=progress, reset_num_timesteps=False
        )
        audit = {
            "transitions": model.num_timesteps,
            "initial_command_max_error_deg_or_gripper_pct": progress.initial_command_error,
            "environment_command_max_error_deg_or_gripper_pct": progress.environment_command_error,
            "log_probability_max_error": progress.first_probability_error,
            "actor_updated": parameter_digest(actor) != actor_start,
            "critic_updated": parameter_digest(critic) != critic_start,
            "encoder_preserved": parameter_digest(actor.encoder) == encoder_start,
            "training_seconds": time.monotonic() - started,
        }
        if (
            progress.initial_command_error is None
            or config["action"] == RELATIVE
            and progress.environment_command_error is None
            or not all(
                audit[key]
                for key in ("actor_updated", "critic_updated", "encoder_preserved")
            )
        ):
            raise RuntimeError(
                f"First PPO update failed to preserve the learning contract: {audit}"
            )
        (output / "first-update.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit), flush=True)
        if check_only:
            status.update(
                phase="complete", transitions=model.num_timesteps, first_update=audit
            )
            write_status(output, status)
            return
        train_seconds = audit["training_seconds"]
        started = time.monotonic()
        for step in checkpoints:
            model.learn(
                step - model.num_timesteps, callback=progress, reset_num_timesteps=False
            )
            train_seconds += time.monotonic() - started
            if (
                model.num_timesteps != step
                or parameter_digest(actor.encoder) != encoder_start
            ):
                raise RuntimeError(
                    "Unexpected transition count or frozen encoder change"
                )
            path = output / f"actor-{step:06d}.pt"
            torch.save(actor.state_dict(), path)
            torch.save(critic.state_dict(), output / f"critic-{step:06d}.pt")
            model.save(output / f"ppo-{step:06d}.zip")
            status.update(
                phase="validation", transitions=step, training_seconds=train_seconds
            )
            write_status(output, status)
            rollout_dir = output / f"validation-{step:06d}"
            with seeded_context(1000):
                evaluate(path, suite, rollout_dir, actor=actor)
            report = json.loads((rollout_dir / "summary.json").read_text())
            if report["completed_cases"] != 20:
                raise RuntimeError(f"Expected 20 completed validation cases at {step}")
            status["checks"].append({"transitions": step, **report})
            status.update(phase="complete" if step == checkpoints[-1] else "training")
            write_status(output, status)
            started = time.monotonic()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in (
        "bundle",
        "reference",
        "critic-root",
        "suite",
        "output",
    ):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    actor = parser.add_mutually_exclusive_group(required=True)
    actor.add_argument("--actor-root", type=Path)
    actor.add_argument("--actor-checkpoint", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--checkpoints", nargs="+", type=int, default=[50000, 100000, 200000]
    )
    parser.add_argument("--seed", type=int, default=22)
    args = parser.parse_args()
    train(
        args.bundle,
        args.reference,
        args.actor_root or args.actor_checkpoint.parent,
        args.critic_root,
        args.suite,
        args.output,
        args.checkpoints,
        args.seed,
        actor_checkpoint=args.actor_checkpoint,
        check_only=args.check_only,
    )


if __name__ == "__main__":
    main()
