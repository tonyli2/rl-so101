"""Prepare, verify, train and validate the frozen-60k-ACT residual teacher."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from learning.residual_ppo import (  # noqa: E402
    ResiPPPO,
    assert_frozen,
    make_ppo,
    parameter_digest,
)
from learning.residual_task import (  # noqa: E402
    FrozenACT,
    ResidualTeacherEnv,
    TrainingScene,
    prepare_bundle,
    sha256,
)
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TABLETOP = REPO / "lerobot-tabletop"


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def teacher(bundle, device, scene=None):
    manifest = json.loads((bundle / "manifest.json").read_text())
    checkpoint = Path(manifest["checkpoint"])
    for filename, key in (
        ("model.safetensors", "checkpoint_weights_sha256"),
        ("config.json", "checkpoint_config_sha256"),
    ):
        if sha256(checkpoint / filename) != manifest[key]:
            raise ValueError(f"ACT checkpoint changed: {filename}")
    base = FrozenACT(checkpoint, device)
    return ResidualTeacherEnv(scene or TrainingScene(bundle), base, bundle)


def check(args):
    env = teacher(args.run, args.device)
    before = parameter_digest(env.base.policy)
    started = time.monotonic()
    targets, positions, image_inputs, steps = [], [], [], args.steps
    try:
        _, reset_info = env.reset(seed=args.seed)
        from recording.archive import capture_state

        world = env.scene._ensure_world()
        initial_state = capture_state(world.model, world.data)
        initial_images = env.last_image_observation["pixels"]
        for _ in range(steps):
            image_inputs.append(env.last_image_observation)
            _, _, done, truncated, info = env.step(np.zeros(6, np.float32))
            targets.append(info["applied_action"].copy())
            positions.append(env.scene._ensure_world().joint_state().copy())
            if done or truncated:
                break
        # Replay native ACT on the identical recorded camera stream. GPU raster
        # noise can cause independent feedback loops to diverge; it must not be
        # mistaken for a wrapper/control discrepancy.
        env.base.reset()
        observation, second_reset_info = env.scene.reset(seed=args.seed)
        reset_state_error = float(
            np.max(np.abs(capture_state(world.model, world.data) - initial_state))
        )
        reset_image_errors = {
            key: int(
                np.max(
                    np.abs(image.astype(int) - observation["pixels"][key].astype(int))
                )
            )
            for key, image in initial_images.items()
        }
        if reset_info["source_uuid"] != second_reset_info["source_uuid"]:
            raise RuntimeError("Reset chose a different training source")
        env.contact = None
        maximum_target_error, maximum_pose_error = 0.0, 0.0
        for image_input, expected_target, expected_position in zip(
            image_inputs, targets, positions, strict=True
        ):
            action = env.base.action(image_input, env.scene.task_description)
            observation, *_ = env.scene.step(action)
            from recording.schema import applied_action

            actual, _ = applied_action(env.scene._ensure_world())
            maximum_target_error = max(
                maximum_target_error, float(np.max(np.abs(actual - expected_target)))
            )
            maximum_pose_error = max(
                maximum_pose_error,
                float(
                    np.max(
                        np.abs(
                            env.scene._ensure_world().joint_state() - expected_position
                        )
                    )
                ),
            )
        assert_frozen(env.base.policy)
        unchanged = before == parameter_digest(env.base.policy)
        passed = (
            unchanged
            and maximum_target_error < 0.002
            and maximum_pose_error < 0.002
            and reset_state_error == 0
        )
        report = dict(
            status="PASS" if passed else "FAIL",
            seed=args.seed,
            requested_steps=steps,
            compared_steps=len(targets),
            act_unchanged=unchanged,
            max_native_target_error=maximum_target_error,
            max_native_joint_error=maximum_pose_error,
            reset_state_error=reset_state_error,
            reset_image_errors=reset_image_errors,
            seconds=time.monotonic() - started,
            bundle_sha256=sha256(args.run / "manifest.json"),
            zero_residual_outcome={
                k: info[k] for k in ("is_success", "failure", "forbidden_contact")
            },
            limitation="Zero-residual parity on identical recorded camera inputs. Independent renders can differ by one intensity level. Not evidence exploration learns or succeeds.",
        )
        write_json(args.run / "check.json", report)
        print(json.dumps(report, indent=2))
        if not passed:
            raise RuntimeError("Zero residual differs from native ACT")
    finally:
        env.close()


class SaveTeacher(BaseCallback):
    def __init__(
        self,
        output,
        interval,
        *,
        eval_every=0,
        suite=None,
        device="cuda",
        seed=20261126,
        baseline=None,
    ):
        super().__init__()
        self.output, self.interval, self.last = output, interval, 0
        self.act_digests = None
        self.episodes = []
        self.eval_every, self.suite = eval_every, suite
        self.device, self.seed, self.baseline = device, seed, baseline
        self.next_save, self.next_eval = interval, eval_every
        self.best = None

    def status(self, phase, **extra):
        write_json(
            self.output / "status.json",
            {
                "phase": phase,
                "timesteps": self.num_timesteps,
                **extra,
            },
        )

    def _on_training_start(self):
        self.act_digests = [
            parameter_digest(e.unwrapped.base.policy)
            for e in self.training_env.unwrapped.envs
        ]
        initial = self.save("000000000")
        self.status("training")
        if self.eval_every and self.baseline:
            result = json.loads(self.baseline.read_text())
            if (
                result["controller"] != "act_only"
                or result["bundle_sha256"]
                != sha256(self.output.parent / "manifest.json")
                or result["suite_sha256"] != sha256(self.suite / "manifest.json")
            ):
                raise ValueError(
                    "Cached ACT baseline uses a different controller, bundle or suite"
                )
            result["reused_from"] = str(self.baseline.resolve())
            result["reused_sha256"] = sha256(self.baseline)
            target = self.output / "validation" / "000000000.json"
            target.parent.mkdir(exist_ok=True)
            write_json(target, result)
            self.record_validation(result, initial, target)

    def _on_rollout_start(self):
        # PPO has completed the previous update here. Never validate a snapshot
        # saved halfway through collecting the next on-policy batch.
        checkpoint = None
        if self.num_timesteps >= self.next_save:
            checkpoint = self.save(f"{self.num_timesteps:09d}")
            self.next_save = (self.num_timesteps // self.interval + 1) * self.interval
        if self.eval_every and self.num_timesteps >= self.next_eval:
            checkpoint = checkpoint or self.save(f"{self.num_timesteps:09d}")
            self.validate(checkpoint)
            self.next_eval = (
                self.num_timesteps // self.eval_every + 1
            ) * self.eval_every

    def _on_training_end(self):
        checkpoint = self.save("final")
        if self.eval_every:
            self.validate(checkpoint)
        self.status("complete", best=self.best)

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done:
                row = {
                    "timesteps": self.num_timesteps,
                    "success": bool(info.get("is_success", False)),
                    "failure": info.get("failure", ""),
                    "first_contact": info.get("forbidden_contact"),
                    "episode": info.get("episode"),
                }
                self.episodes.append(row)
                with (self.output / "training_episodes.jsonl").open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
        return True

    def record_validation(self, result, checkpoint, result_path):
        row = {
            "timesteps": self.num_timesteps,
            "successes": result["successes"],
            "cases": len(result["rows"]),
            "by_appearance": result["by_appearance"],
            "checkpoint": str(checkpoint.resolve()),
            "result": str(result_path.resolve()),
        }
        with (self.output / "validation_curve.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        if self.best is None or row["successes"] > self.best["successes"]:
            self.best = row
            write_json(self.output / "best.json", row)
        print("VALIDATION", json.dumps(row), flush=True)

    def validate(self, checkpoint):
        directory = self.output / "validation"
        directory.mkdir(exist_ok=True)
        result_path = directory / f"{self.num_timesteps:09d}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "evaluate",
            "--run",
            str(self.output.parent.resolve()),
            "--residual",
            str((checkpoint / "residual.zip").resolve()),
            "--suite",
            str(self.suite.resolve()),
            "--output",
            str(result_path.resolve()),
            "--device",
            self.device,
            "--seed",
            str(self.seed),
        ]
        self.status("validating", checkpoint=str(checkpoint), result=str(result_path))
        print(f"VALIDATION START: {self.num_timesteps} transitions", flush=True)
        try:
            # Separate process preserves the training world's state, ACT's TE
            # history and parent RNG streams. Training pauses during validation.
            with result_path.with_suffix(".log").open("w") as log:
                subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, check=True
                )
            result = json.loads(result_path.read_text())
            if result["controller"] != "learned_residual_mean":
                raise ValueError("Validation unexpectedly used a different controller")
            self.record_validation(result, checkpoint, result_path)
        except Exception as error:
            self.status(
                "validation_failed", error=str(error), checkpoint=str(checkpoint)
            )
            raise
        self.status("training", best=self.best)

    def save(self, name):
        for expected, monitored in zip(
            self.act_digests, self.training_env.unwrapped.envs, strict=True
        ):
            env = monitored.unwrapped
            assert_frozen(env.base.policy)
            if parameter_digest(env.base.policy) != expected:
                raise RuntimeError("Frozen ACT weights changed")
        target = self.output / "checkpoints" / name
        target.mkdir(parents=True, exist_ok=False)
        self.model.save(target / "residual")
        self.training_env.save(target / "reward_normalization.pkl")
        write_json(
            target / "contract.json",
            {
                "bundle_sha256": sha256(self.output.parent / "manifest.json"),
                "residual_sha256": sha256(target / "residual.zip"),
                "timesteps": self.num_timesteps,
            },
        )
        write_json(
            self.output / "training_summary.json",
            {
                "timesteps": self.num_timesteps,
                "episodes": len(self.episodes),
                "successes": sum(r["success"] for r in self.episodes),
                "collisions": sum(r["failure"] == "collision" for r in self.episodes),
                "act_unchanged": True,
            },
        )
        return target


def train(args):
    if args.eval_every < 0:
        raise ValueError("eval-every must be nonnegative")
    if args.eval_every:
        suite_manifest = args.validation_suite / "manifest.json"
        if "final" in str(args.validation_suite).lower():
            raise ValueError("Training cannot use the final test suite")
        json.loads(suite_manifest.read_text())
    if args.total_timesteps < 2 * args.rollout_steps * args.envs:
        raise ValueError(
            "Collect at least two rollout batches for a meaningful cosine-scheduled check"
        )
    report = json.loads((args.run / "check.json").read_text())
    if report["status"] != "PASS" or report["bundle_sha256"] != sha256(
        args.run / "manifest.json"
    ):
        raise ValueError("Run the zero-residual check for this bundle first")
    output = args.run / args.name
    output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        bundle_sha256=sha256(args.run / "manifest.json"),
        implementation="SB3 2.7.1 PPO + ResiP model/settings adaptation",
        departures=[
            "visual ACT+TE",
            "joint-target interface",
            "30Hz",
            "task reward/reset rules",
            "smaller batch",
            "SB3 return normalization and truncation bootstrap",
            "cosine LR over transition budget without paper-specific warmup",
        ],
    )
    write_json(output / "execution.json", config)
    vector = DummyVecEnv(
        [lambda: Monitor(teacher(args.run, args.device)) for _ in range(args.envs)]
    )
    vector.seed(args.seed)
    normalized = VecNormalize(
        vector, norm_obs=False, norm_reward=True, clip_reward=5, gamma=0.999
    )
    try:
        model = make_ppo(
            normalized,
            steps=args.rollout_steps,
            epochs=args.epochs,
            seed=args.seed,
            init_logstd=args.init_logstd,
        )
        model.set_logger(configure(str(output), ["stdout", "csv", "json"]))
        callback = SaveTeacher(
            output,
            args.save_every,
            eval_every=args.eval_every,
            suite=args.validation_suite,
            device=args.device,
            seed=args.seed,
            baseline=args.baseline_result,
        )
        model.learn(total_timesteps=args.total_timesteps, callback=callback)
    finally:
        normalized.close()


def evaluate(args):
    from learning.visual_test_suite import VisualScenarioEnv
    from recording.archive import capture_state

    suite = json.loads((args.suite / "manifest.json").read_text())
    for filename, key in (
        ("model.mjb", "model_sha256"),
        ("states.npz", "states_sha256"),
    ):
        if sha256(args.suite / filename) != suite[key]:
            raise ValueError(f"Validation suite checksum mismatch: {filename}")
    if "final" in str(args.suite).lower():
        raise ValueError(
            "This command is for validation; final-test evaluation is deliberately separate"
        )
    if args.output.exists():
        raise FileExistsError(args.output)
    contract = json.loads(args.residual.with_name("contract.json").read_text())
    if contract["bundle_sha256"] != sha256(args.run / "manifest.json") or contract[
        "residual_sha256"
    ] != sha256(args.residual):
        raise ValueError(
            "Residual checkpoint belongs to a different teacher bundle or was modified"
        )
    model = None if args.zero_residual else ResiPPPO.load(args.residual, device="cpu")
    rows = []
    base = None
    for i, case in enumerate(suite["cases"]):
        scene = VisualScenarioEnv(args.suite, i)
        if base is None:
            env = teacher(args.run, args.device, scene)
            base = env.base
        else:
            env = ResidualTeacherEnv(scene, base, args.run)
        try:
            obs, _ = env.reset(seed=args.seed)
            world = env.scene._ensure_world()
            states = [capture_state(world.model, world.data)]
            baselines, residuals, applied = [], [], []
            total = 0.0
            for step in range(suite["deadline"]):
                action = (
                    np.zeros(6, np.float32)
                    if model is None
                    else model.predict(obs, deterministic=True)[0]
                )
                obs, reward, done, truncated, info = env.step(action)
                states.append(capture_state(world.model, world.data))
                baselines.append(info["base_action"].copy())
                residuals.append(np.asarray(action).copy())
                applied.append(info["applied_action"].copy())
                total += reward
                if done or truncated:
                    break
            row = dict(
                case=case["id"],
                appearance=case["family"],
                steps=step + 1,
                reward=total,
                success=bool(info["is_success"]),
                failure=info["failure"],
                contact=info["forbidden_contact"],
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            traces = args.output.parent / (args.output.stem + "_traces")
            traces.mkdir(exist_ok=True)
            np.savez_compressed(
                traces / (case["id"] + ".npz"),
                states=states,
                bin_position=world.model.body_pos[world.box_body].copy(),
                base_actions=baselines,
                raw_residuals=residuals,
                applied_actions=applied,
            )
            with args.output.with_suffix(".jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
        finally:
            env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        dict(
            rows=rows,
            controller="act_only" if args.zero_residual else "learned_residual_mean",
            successes=sum(r["success"] for r in rows),
            by_appearance={
                group: {
                    "episodes": sum(r["appearance"] == group for r in rows),
                    "successes": sum(
                        r["success"] for r in rows if r["appearance"] == group
                    ),
                }
                for group in sorted({r["appearance"] for r in rows})
            },
            suite_sha256=sha256(args.suite / "manifest.json"),
            residual_sha256=sha256(args.residual),
            bundle_sha256=sha256(args.run / "manifest.json"),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument(
        "--source", type=Path, default=TABLETOP / "recordings/sim-varying-1"
    )
    prepare.add_argument(
        "--export",
        type=Path,
        default=TABLETOP / "recordings/sim-varying-1-visual-v1/export.json",
    )
    prepare.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO
        / "outputs/train/act-physical-v1-visual-100k/checkpoints/060000/pretrained_model",
    )
    prepare.add_argument(
        "--reference", type=Path, default=TABLETOP / "recordings/sim-bootstrap-1"
    )
    prepare.add_argument("--output", type=Path, required=True)
    for name in ("check", "train", "evaluate", "preflight"):
        child = sub.add_parser(name)
        child.add_argument("--run", type=Path, required=True)
        child.add_argument("--device", default="cuda")
        child.add_argument("--seed", type=int, default=20261126)
        if name == "check":
            child.add_argument("--steps", type=int, default=90)
        elif name == "preflight":
            child.add_argument("--episodes", type=int, default=20)
            child.add_argument("--name", default="exploration-preflight")
            child.add_argument("--init-logstd", type=float, default=-1.0)
            child.add_argument("--reference-controls", type=Path)
        elif name == "train":
            child.add_argument("--init-logstd", type=float, default=-1.0)
            child.add_argument("--total-timesteps", type=int, required=True)
            child.add_argument("--rollout-steps", type=int, default=2048)
            child.add_argument("--epochs", type=int, default=50)
            child.add_argument("--envs", type=int, default=1)
            child.add_argument("--save-every", type=int, default=10000)
            child.add_argument("--name", default="training")
            child.add_argument("--eval-every", type=int, default=0)
            child.add_argument(
                "--validation-suite",
                type=Path,
                default=TABLETOP
                / "recordings/sim-varying-1-visual-v1/evaluation/validation",
            )
            child.add_argument("--baseline-result", type=Path)
        else:
            child.add_argument(
                "--zero-residual",
                action="store_true",
                help="ACT-only control with the identical reset, precision and termination pipeline",
            )
            child.add_argument("--residual", type=Path, required=True)
            child.add_argument(
                "--suite",
                type=Path,
                default=TABLETOP
                / "recordings/sim-varying-1-visual-v1/evaluation/validation",
            )
            child.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "prepare":
        result = prepare_bundle(
            args.source, args.export, args.checkpoint, args.reference, args.output
        )
        print(
            json.dumps(
                {
                    "sources": len(result["sources"]),
                    "action_half_ranges": result["action_half_ranges"],
                },
                indent=2,
            )
        )
    else:
        for name in (
            "steps",
            "total_timesteps",
            "rollout_steps",
            "epochs",
            "envs",
            "save_every",
            "episodes",
        ):
            if hasattr(args, name) and getattr(args, name) <= 0:
                parser.error(f"{name} must be positive")
        if args.command == "preflight":
            from learning.exploration_check import run

            run(args, teacher)
        else:
            globals()[args.command](args)


if __name__ == "__main__":
    main()
