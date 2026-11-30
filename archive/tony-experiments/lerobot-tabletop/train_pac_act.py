"""Paper-faithful PAC-ACT algorithm, explicitly adapted to SO-101 pick/place."""

import argparse
import gc
import hashlib
import json
import math
import os
import resource
import time
import zipfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from learning.act_ppo import ACTPPO
from learning.act_ppo_policy import ACTChunkPolicy
from learning.pac_act_policy import PaperACTPolicy
from learning.pac_act_task import PaperChunkEnv, PlacementMilestones
from learning.residual_ppo import parameter_digest
from learning.residual_task import TrainingScene
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import obs_as_tensor, set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv
from train_act_ppo import (
    DEFAULT_BUNDLE,
    DEFAULT_SUITE,
    REPO,
    evaluate_policy,
    export_actor,
    sha256,
    write_json,
)
from train_act_ppo import (
    contract as shared_contract,
)


def contract(args):
    result = shared_contract(args)
    jerk_weight = getattr(args, "jerk_weight", 0.0)
    result.update(
        experiment=(
            "PAC-ACT paper method on SO101"
            if args.actor_lr == 1e-6 and args.horizon == 8 and not jerk_weight
            else "SO101 PAC-ACT adaptation"
        ),
        paper="https://arxiv.org/html/2607.09590v2",
        author_code_commit="1a8c9db3c551ce776091bff6203746b439219c78",
        action=f"six servo radians; raw diagonal Gaussian draws; up to {args.horizon} actions executed sequentially",
        critic="independent ACT visual/state encoder -> pool -> Linear256/ReLU/Linear1; no privileged inputs",
        reward=dict(
            milestones=PlacementMilestones.bonuses,
            success=PlacementMilestones.success_bonus,
            failure=-PlacementMilestones.failure_cost,
            time_per_tick=-PlacementMilestones.time_cost,
            smoothness=".1*.1*L2(applied servo target difference radians)",
            jerk_weight=jerk_weight,
            jerk="integral of mean squared applied command jerk in units of 1000 rad/s^3",
            potential=False,
        ),
        hard_kl_stop=None,
        critic_warmup=0,
        gradient_clipping="global .5",
        environments=args.environments,
        rollout_chunks_per_environment=args.rollout_chunks,
        ppo_epochs=args.epochs,
        minibatch_size=args.batch_size,
        hardware_adaptation="single-observation network forwards and gradient accumulation",
    )
    for relative in (
        "train_pac_act.py",
        "learning/pac_act_policy.py",
        "learning/pac_act_task.py",
    ):
        path = Path(__file__).parent / relative
        result["source_sha256"][str(path.relative_to(REPO))] = sha256(path)
    return result


def make_env(args, scene=None):
    return PaperChunkEnv(
        scene or TrainingScene(args.bundle),
        args.bundle,
        horizon=getattr(args, "horizon", 8),
        visual=scene is None,
        jerk_weight=getattr(args, "jerk_weight", 0.0),
    )


def paper_policy_kwargs(args, vector):
    checkpoint = json.loads((args.bundle / "manifest.json").read_text())["checkpoint"]
    world = vector.envs[0].world
    return dict(
        checkpoint=checkpoint,
        horizon=vector.envs[0].horizon,
        gripper_limits=[float(world.lo[5]), float(world.hi[5])],
        actor_lr=args.actor_lr,
    )


def make_model(args, vector):
    horizon = vector.envs[0].horizon
    return ACTPPO(
        PaperACTPolicy,
        vector,
        device=args.device,
        seed=args.seed,
        verbose=1,
        policy_kwargs=paper_policy_kwargs(args, vector),
        n_steps=args.rollout_chunks,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        learning_rate=args.actor_lr,
        gamma=0.99**horizon,
        gae_lambda=0.95,
        ent_coef=0.001,
        vf_coef=0.5,
        clip_range=0.2,
        max_grad_norm=0.5,
        # Infinity disables the existing collector's optional early-stop guard;
        # the KL loss is still active. This is not an infinite KL loss weight.
        target_kl=float("inf"),
        prior_coef=2.0,
        kl_coef=3.0,
        critic_warmup_updates=0,
        gradient_clipping="global",
        microbatch_size=1,
    )


def vector_env(args):
    environments = []
    try:
        for _ in range(args.environments):
            environments.append(make_env(args))
        return DummyVecEnv([lambda env=env: env for env in environments])
    except Exception:
        for env in environments:
            env.close()
        raise


def preflight(args):
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = contract(args)
    started = time.monotonic()
    vector = vector_env(args)
    try:
        model = make_model(args, vector)
        model.set_logger(configure(str(args.output), ["stdout", "json"]))
        policy = model.policy
        obs = vector.reset()
        batch = obs_as_tensor(obs, policy.device)
        changed = {k: v.clone() for k, v in batch.items()}
        changed["privileged"] += 1000
        with torch.no_grad():
            means = policy.mean(batch)
            values = policy.predict_values(batch)
            privileged_leak = max(
                float((policy.mean(changed) - means).abs().max()),
                float((policy.predict_values(changed) - values).abs().max()),
            )
            distribution = policy.get_distribution(batch)
            actions = distribution.get_actions()
            old_logprob = distribution.log_prob(actions)
            new_logprob = policy.evaluate_actions(batch, actions)[1]
            probability_error = float((old_logprob - new_logprob).abs().max())
            micro_logprob = torch.cat(
                [
                    policy.evaluate_actions(
                        {k: v[i : i + 1] for k, v in batch.items()}, actions[i : i + 1]
                    )[1]
                    for i in range(args.environments)
                ]
            )
            micro_error = float((micro_logprob - old_logprob).abs().max())
            # Prefix density must ignore unexecuted action suffixes.
            prefix = {k: v.clone() for k, v in batch.items()}
            prefix["action_mask"][:, 12:] = 0
            modified = actions.clone()
            modified[:, 12:] += 10
            suffix_error = float(
                (
                    policy.evaluate_actions(prefix, actions)[1]
                    - policy.evaluate_actions(prefix, modified)[1]
                )
                .abs()
                .max()
            )
            captured = []
            hook = policy.actor.model.encoder.register_forward_hook(
                lambda module, inputs, output: captured.append(output.detach().mean(0))
            )
            first = {k: v[:1] for k, v in batch.items()}
            normalized = ACTChunkPolicy.mean(policy, first)
            hook.remove()
            feature_error = float(
                (policy.encoder_features(policy.batch(first)) - captured[0]).abs().max()
            )
            target = (
                normalized.reshape(args.horizon, 6).cpu().numpy()
                * (policy.action_std.cpu().numpy() + 1e-8)
                + policy.action_mean.cpu().numpy()
            )
            world = vector.envs[0].world
            expected = np.stack([world.to_ctrl(t) for t in target])
            actual = np.clip(
                means[0].reshape(args.horizon, 6).cpu().numpy(), world.lo, world.hi
            )
            physical_error = float(np.max(np.abs(expected - actual)))
        if (
            privileged_leak
            or max(probability_error, micro_error) > 1e-3
            or max(suffix_error, feature_error) > 1e-5
            or physical_error > 1e-6
        ):
            raise AssertionError(
                "Paper-policy input, likelihood, or servo-unit contract failed"
            )
        actor_before, critic_before, reference_before = [
            parameter_digest(m)
            for m in (policy.actor, policy.critic_encoder, policy.reference)
        ]
        std_before = policy.log_std.detach().clone()
        update_started = time.monotonic()
        # SB3 always completes one buffer even with this one-tick lower bound.
        model.learn(total_timesteps=1)
        update_seconds = time.monotonic() - update_started
        action_masks = model.rollout_buffer.observations["action_mask"]
        durations = action_masks.reshape(-1, args.horizon, 6).sum(axis=(1, 2)) / 6
        if not (0 < durations.min() <= durations.max() <= args.horizon):
            raise AssertionError("Rollout contains invalid executed chunk lengths")
        if durations.sum() != model.num_timesteps:
            raise AssertionError(
                "Executed action masks disagree with simulator tick count"
            )
        actor_updated = actor_before != parameter_digest(policy.actor)
        critic_updated = critic_before != parameter_digest(policy.critic_encoder)
        reference_frozen = reference_before == parameter_digest(policy.reference)
        std_updated = not torch.equal(std_before, policy.log_std)
        if not (actor_updated and critic_updated and reference_frozen and std_updated):
            raise AssertionError(
                "Paper actor/critic/std updates or frozen baseline failed"
            )
        one = {k: v[:1] for k, v in batch.items()}
        with torch.no_grad():
            expected = policy.mean(one).cpu()
            expected_value = policy.predict_values(one).cpu()
        model.save(args.output / "reload.zip")
        peak = (
            torch.cuda.max_memory_allocated()
            if args.device.startswith("cuda")
            else None
        )
        del policy, model
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        restored = ACTPPO.load(args.output / "reload.zip", device=args.device)
        with torch.no_grad():
            reload_error = max(
                float((restored.policy.mean(one).cpu() - expected).abs().max()),
                float(
                    (restored.policy.predict_values(one).cpu() - expected_value)
                    .abs()
                    .max()
                ),
            )
        if reload_error > 1e-5:
            raise AssertionError("Paper policy save/reload mismatch")
        result = dict(
            status="PASS",
            contract=provenance,
            privileged_input_leak=privileged_leak,
            unchanged_logprob_max_error=probability_error,
            rollout_vs_microbatch_logprob_error=micro_error,
            copied_encoder_feature_error=feature_error,
            unexecuted_suffix_logprob_error=suffix_error,
            physical_action_error_rad=physical_error,
            actor_updated=actor_updated,
            critic_encoder_updated=critic_updated,
            covariance_updated=std_updated,
            reference_frozen=reference_frozen,
            reload_max_error=reload_error,
            primitive_steps=restored.num_timesteps,
            fully_executed_chunks=int((durations == args.horizon).sum()),
            interrupted_chunks=int((durations < args.horizon).sum()),
            rollout_chunks_per_env=args.rollout_chunks,
            optimizer_steps=restored.total_actor_optimizer_steps,
            collection_and_update_seconds=update_seconds,
            peak_cuda_allocated_bytes=peak,
            peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            training_image_buffer_bytes=args.rollout_chunks
            * args.environments
            * 2
            * 3
            * 480
            * 640,
            seconds=time.monotonic() - started,
            scope="Integration check, not evidence of task improvement",
        )
        write_json(args.output / "checks.json", result)
        (args.output / "reload.zip").unlink()
        print(json.dumps(result, indent=2), flush=True)
    finally:
        vector.close()


def checkpoint_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore_model(args, vector, provenance):
    saved = json.loads(args.resume.with_name("contract.json").read_text())
    expected_sha = saved.get("ppo_sha256") or args.resume_sha256
    if not expected_sha or checkpoint_digest(args.resume) != expected_sha:
        raise ValueError("Resume checkpoint checksum mismatch")

    previous = dict(saved["contract"])
    current = dict(provenance)
    for key in ("bundle", "checkpoint"):
        previous.pop(key)
        current.pop(key)
    relocation = REPO / "cloud-relocation.json"
    if relocation.is_file():
        report = json.loads(relocation.read_text())
        for candidate in (previous, current):
            if candidate["bundle_sha256"] == report["relocated_manifest_sha256"]:
                candidate["bundle_sha256"] = report["original_manifest_sha256"]
    for candidate in (previous, current):
        candidate["runtime_versions"] = {
            name: version
            for name, version in candidate["runtime_versions"].items()
            if name != "torch"
        }
    if (
        "jerk_weight" not in previous["reward"]
        and current["reward"]["jerk_weight"] == 0
    ):
        # The original 200k run predates the opt-in jerk cost and its telemetry.
        # Retain the old objective and accept the known trainer/telemetry changes.
        current["reward"] = {
            k: v
            for k, v in current["reward"].items()
            if k not in ("jerk", "jerk_weight")
        }
        reviewed_files = {
            "lerobot-tabletop/train_pac_act.py",
            "lerobot-tabletop/train_act_ppo.py",
            "lerobot-tabletop/learning/act_ppo.py",
            "lerobot-tabletop/learning/act_ppo_task.py",
            "lerobot-tabletop/learning/pac_act_task.py",
        }
        for candidate in (previous, current):
            candidate["source_sha256"] = {
                k: v
                for k, v in candidate["source_sha256"].items()
                if k not in reviewed_files
            }
    mismatches = sorted(
        k for k in previous.keys() | current.keys() if previous.get(k) != current.get(k)
    )
    if mismatches:
        raise ValueError(f"Resume checkpoint contract mismatch: {mismatches}")

    kwargs = paper_policy_kwargs(args, vector)
    with zipfile.ZipFile(args.resume) as archive, archive.open("data") as stream:
        metadata = json.load(stream)
    steps = metadata["num_timesteps"]
    if not 0 < steps == saved["primitive_steps"] < args.total_steps:
        raise ValueError(
            "Resume checkpoint step does not match the requested training budget"
        )
    expected_fields = dict(
        n_envs=args.environments,
        n_steps=args.rollout_chunks,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
    )
    if any(metadata[name] != value for name, value in expected_fields.items()):
        raise ValueError("Resume PPO rollout or optimizer settings changed")
    if {**metadata["policy_kwargs"], "checkpoint": kwargs["checkpoint"]} != kwargs:
        raise ValueError("Resume policy settings changed")
    model = ACTPPO.load(
        args.resume,
        env=vector,
        device=args.device,
        custom_objects={"policy_kwargs": kwargs},
    )
    if (
        model.num_timesteps != steps
        or model.total_actor_optimizer_steps != metadata["total_actor_optimizer_steps"]
        or model.completed_updates != metadata["completed_updates"]
        or not model.policy.optimizer.state
    ):
        raise ValueError("Resume did not restore the PPO progress and optimizer state")
    restart_seed = args.seed + model.completed_updates
    set_random_seed(restart_seed, using_cuda=args.device.startswith("cuda"))
    vector.seed(restart_seed)
    details = dict(
        primitive_steps=steps,
        ppo_sha256=expected_sha,
        optimizer_steps=model.total_actor_optimizer_steps,
        completed_updates=model.completed_updates,
        optimizer_parameter_states=len(model.policy.optimizer.state),
        reset_seed=restart_seed,
    )
    print("Restored PPO checkpoint:", json.dumps(details), flush=True)
    return model, details


def save_checkpoint(model, folder, provenance):
    folder.mkdir(parents=True)
    path = folder / "ppo.zip"
    model.save(path)
    export_actor(model, folder / "pretrained_model")
    write_json(
        folder / "contract.json",
        dict(
            contract=provenance,
            primitive_steps=model.num_timesteps,
            ppo_sha256=checkpoint_digest(path),
        ),
    )


def train(args):
    provenance = contract(args)
    checked = json.loads(args.preflight.read_text()) if args.preflight else {}
    if checked.get("status") != "PASS" or checked.get("contract") != provenance:
        raise ValueError("Require successful matching paper preflight")
    vector = vector_env(args)
    started = time.monotonic()
    try:
        if args.resume is None:
            model, restored = make_model(args, vector), None
        else:
            model, restored = restore_model(args, vector, provenance)
        first_step = model.num_timesteps
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(
            args.output / "execution.json",
            dict(
                contract=provenance,
                resume=restored,
                arguments={
                    k: str(v) if isinstance(v, Path) else v
                    for k, v in vars(args).items()
                },
            ),
        )
        model.set_logger(configure(str(args.output), ["stdout", "csv", "json"]))
        write_json(
            args.output / "status.json",
            dict(
                phase="baseline",
                primitive_steps=first_step,
                seconds=time.monotonic() - started,
            ),
        )
        evaluate_policy(
            args,
            model.policy,
            args.output / "baseline_no_te.json",
            baseline=True,
            env_factory=make_env,
        )
        next_save = (first_step // args.save_every + 1) * args.save_every
        next_eval = (first_step // args.eval_every + 1) * args.eval_every

        def after_update(current):
            nonlocal next_save, next_eval
            step = current.num_timesteps
            if next_save <= step < args.total_steps:
                folder = args.output / "checkpoints" / f"{step:09d}"
                save_checkpoint(current, folder, provenance)
                next_save = (step // args.save_every + 1) * args.save_every
            if next_eval <= step < args.total_steps:
                folder = args.output / "validation"
                folder.mkdir(exist_ok=True)
                evaluate_policy(
                    args,
                    current.policy,
                    folder / f"{step:09d}.json",
                    env_factory=make_env,
                )
                next_eval = (step // args.eval_every + 1) * args.eval_every
            write_json(
                args.output / "status.json",
                dict(
                    phase="training",
                    primitive_steps=step,
                    seconds=time.monotonic() - started,
                ),
            )

        model.after_update = after_update
        model.learn(
            total_timesteps=args.total_steps - first_step,
            reset_num_timesteps=args.resume is None,
        )
        final = args.output / "checkpoints/final"
        save_checkpoint(model, final, provenance)
        evaluate_policy(
            args, model.policy, final / "validation.json", env_factory=make_env
        )
        write_json(
            args.output / "status.json",
            dict(
                phase="complete",
                primitive_steps=model.num_timesteps,
                seconds=time.monotonic() - started,
            ),
        )
    finally:
        vector.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("preflight", "train"))
    p.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    p.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preflight", type=Path)
    p.add_argument(
        "--resume", type=Path, help="Continue from a trusted PPO checkpoint."
    )
    p.add_argument(
        "--resume-sha256",
        help="SHA-256 for older checkpoints without a recorded digest.",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=22)
    p.add_argument("--environments", type=int, default=16)
    p.add_argument("--rollout-chunks", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument(
        "--horizon",
        type=int,
        default=8,
        help="Number of ACT actions executed per replan.",
    )
    p.add_argument(
        "--actor-lr",
        type=float,
        default=1e-6,
        help="Actor learning rate. The paper baseline uses 1e-6.",
    )
    p.add_argument("--total-steps", type=int, default=20480)
    p.add_argument(
        "--jerk-weight",
        type=float,
        default=0.0,
        help="Reward cost per unit of integrated squared actuator command jerk.",
    )
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=80000)
    # Fixed algorithm fields are explicit so shared contract/evaluation helpers
    # receive the same interface without inheriting their experiment defaults.
    p.set_defaults(
        gamma=0.99,
        gae_lambda=0.95,
        train_scope="all",
        microbatch_size=1,
        gradient_clipping="global",
        initial_logstd=-5.5,
        initial_servo_std_deg=None,
        noise_correlation=0.0,
        std_lr=1e-6,
        critic_lr=1e-5,
        critic_head_lr=1e-5,
        prior_coef=2.0,
        kl_coef=3.0,
        critic_warmup_updates=0,
        nominal_only=False,
        sparse_only=False,
        smoothness_weight=0.1,
        case_limit=None,
    )
    args = p.parse_args()
    if not math.isfinite(args.actor_lr) or args.actor_lr <= 0:
        p.error("Actor learning rate must be finite and positive")
    if not math.isfinite(args.jerk_weight) or args.jerk_weight < 0:
        p.error("Jerk weight must be finite and nonnegative")
    if not 3 <= args.horizon <= 100:
        p.error("Horizon must be between 3 and 100 actions")
    if (
        min(
            args.environments,
            args.rollout_chunks,
            args.epochs,
            args.total_steps,
            args.save_every,
            args.eval_every,
        )
        < 1
    ):
        p.error("Positive environment, rollout, epoch and step counts required")
    if args.batch_size < 2 or args.environments * args.rollout_chunks % args.batch_size:
        p.error(
            "Effective minibatch must divide the complete multi-environment rollout"
        )
    torch.set_num_threads(4)
    set_random_seed(args.seed, using_cuda=args.device.startswith("cuda"))
    globals()[args.command](args)


if __name__ == "__main__":
    main()
