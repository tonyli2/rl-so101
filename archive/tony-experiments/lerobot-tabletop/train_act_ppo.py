"""Verify, train, and evaluate direct ACT chunk-PPO (no temporal ensembling)."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from learning.act_ppo import ACTPPO
from learning.act_ppo_policy import ACTChunkPolicy, action_stats, servo_noise_logstd
from learning.act_ppo_task import ChunkEnv
from learning.residual_ppo import parameter_digest
from learning.residual_task import TrainingScene, sha256
from learning.visual_test_suite import VisualScenarioEnv
from recording.archive import capture_state, load_episode_archive
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import obs_as_tensor, set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

REPO = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = REPO / "outputs/residual-ppo/physical-v1-60k"
DEFAULT_SUITE = (
    REPO / "lerobot-tabletop/recordings/sim-varying-1-visual-v1/evaluation/validation"
)
SOURCES = [
    Path(__file__),
    *[
        Path(__file__).parent / "learning" / (n + ".py")
        for n in (
            "act_ppo",
            "act_ppo_policy",
            "act_ppo_task",
            "chunk_distribution",
            "residual_task",
            "tabletop",
            "visual_test_suite",
            "robustness",
            "residual_ppo",
            "reachability",
        )
    ],
]
SOURCES += [
    Path(__file__).parent / "recording" / (name + ".py")
    for name in (
        "layout",
        "self_collision",
        "visual_randomization",
        "archive",
        "schema",
    )
]
SOURCES += [
    Path(__file__).parent / "env.py",
    Path(__file__).parent / "mounts/enclosure.py",
]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validation_contract(args):
    suite = json.loads((args.suite / "manifest.json").read_text())
    if suite["role"] != "development_validation":
        raise ValueError("Only development validation is permitted")
    for name, key in (("model.mjb", "model_sha256"), ("states.npz", "states_sha256")):
        if sha256(args.suite / name) != suite[key]:
            raise ValueError("Validation suite checksum mismatch")
    cases = suite["cases"][: args.case_limit] if args.case_limit else suite["cases"]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Empty or duplicated validation cases")
    return dict(
        suite_sha256=sha256(args.suite / "manifest.json"),
        model_sha256=suite["model_sha256"],
        states_sha256=suite["states_sha256"],
        case_ids=[c["id"] for c in cases],
        seed=args.seed,
        scope="diagnostic_subset" if args.case_limit else "full_validation",
        horizon=args.horizon,
        temporal_ensemble_coeff=None,
        precision="float32",
    )


def reference_contract(reference):
    # Verify and pin the exact external episode that LayoutSampler loads.
    manifest, _, _ = load_episode_archive(Path(reference), 0)
    return dict(
        manifest_sha256=hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
        arrays_sha256=manifest["arrays_sha256"],
        scene_id=manifest["scene_id"],
        model_sha256=sha256(
            Path(reference) / "sim_archive/scenes" / manifest["scene_id"] / "model.mjb"
        ),
    )


def check_cached_validation(result, expected):
    if result.get("validation_contract") != expected:
        raise ValueError(
            "Cached validation belongs to different scenarios, seed, or scope"
        )


def check_resume_arguments(original, current):
    # Preflight may be tiny; a resumed training run must retain its actual PPO
    # settings, rather than silently ignoring new CLI values during SB3.load.
    for key in (
        "rollout_chunks",
        "batch_size",
        "epochs",
        "critic_warmup_updates",
        "microbatch_size",
    ):
        if original.get(key, 2 if key == "microbatch_size" else None) != getattr(
            current, key, 2 if key == "microbatch_size" else None
        ):
            raise ValueError(f"Resume must preserve training setting: {key}")


def contract(args):
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    for name, key in (
        ("model.mjb", "model_sha256"),
        ("training.npz", "training_sha256"),
    ):
        if sha256(args.bundle / name) != manifest[key]:
            raise ValueError("Frozen bundle changed: " + name)
    checkpoint = Path(manifest["checkpoint"])
    for name, key in (
        ("config.json", "checkpoint_config_sha256"),
        ("model.safetensors", "checkpoint_weights_sha256"),
    ):
        if sha256(checkpoint / name) != manifest[key]:
            raise ValueError("ACT checkpoint changed: " + name)
    return dict(
        bundle=str(args.bundle),
        bundle_sha256=sha256(args.bundle / "manifest.json"),
        checkpoint=str(checkpoint),
        checkpoint_weights_sha256=manifest["checkpoint_weights_sha256"],
        processor_sha256={
            p.name: sha256(p) for p in checkpoint.glob("policy_*") if p.is_file()
        },
        source_sha256={str(p.relative_to(REPO)): sha256(p) for p in SOURCES},
        fps=30,
        horizon=args.horizon,
        temporal_ensemble_coeff=None,
        gamma_primitive=args.gamma,
        within_chunk_discount=False,
        direct_bc_loss=False,
        gradient_clipping=getattr(args, "gradient_clipping", "global"),
        likelihood_forward_microbatch_size=args.microbatch_size,
        gae_lambda_per_chunk=getattr(args, "gae_lambda", 0.95),
        critic="independent pretrained ACT encoder, pooled features fused with 40D privileged state",
        reward="sparse task + robosuite-stage potential + action smoothness + frozen ACT squared-distance penalty",
        smoothness=dict(
            weight=0.0 if args.sparse_only else args.smoothness_weight,
            multiplier=0.1,
            norm="L2",
            units="applied actuator radians",
            discount="undiscounted within chunk",
            reset="previous applied control from reset state",
        ),
        action="checkpoint-normalized absolute joints/gripper; raw Gaussian draws retained",
        precision="float32, dropout disabled, VAE posterior bypassed with original zero latent",
        actor_scope=args.train_scope,
        initial_logstd=args.initial_logstd,
        initial_servo_std_deg=getattr(args, "initial_servo_std_deg", None),
        noise_correlation=getattr(args, "noise_correlation", 0.0),
        appearance_randomization=not args.nominal_only,
        reward_shaping=not args.sparse_only,
        prior_coef=args.prior_coef,
        kl_coef=args.kl_coef,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        critic_head_lr=args.critic_head_lr,
        std_lr=args.std_lr,
        validation=validation_contract(args),
        reset_reference=reference_contract(manifest["reference"]),
        runtime_versions={
            name: importlib.metadata.version(name)
            for name in ("torch", "mujoco", "gymnasium", "stable-baselines3", "lerobot")
        },
    )


def make_env(args, scene=None):
    original = json.loads((args.bundle / "manifest.json").read_text())
    mean, std = action_stats(original["checkpoint"])
    return ChunkEnv(
        scene or TrainingScene(args.bundle),
        args.bundle,
        mean,
        std,
        args.horizon,
        args.gamma,
        visual=scene is None and not args.nominal_only,
        shaping=not args.sparse_only,
        smoothness_weight=0.0 if args.sparse_only else args.smoothness_weight,
    )


def make_model(args, vector):
    checkpoint = json.loads((args.bundle / "manifest.json").read_text())["checkpoint"]
    initial_logstd = args.initial_logstd
    if getattr(args, "initial_servo_std_deg", None) is not None:
        world = vector.envs[0].world
        initial_logstd = servo_noise_logstd(
            args.initial_servo_std_deg,
            action_stats(checkpoint)[1],
            float(world.hi[5] - world.lo[5]),
        )
    return ACTPPO(
        ACTChunkPolicy,
        vector,
        device=args.device,
        seed=args.seed,
        verbose=1,
        policy_kwargs=dict(
            checkpoint=checkpoint,
            horizon=args.horizon,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            critic_head_lr=args.critic_head_lr,
            std_lr=args.std_lr,
            initial_logstd=initial_logstd,
            train_scope=args.train_scope,
            noise_correlation=getattr(args, "noise_correlation", 0.0),
        ),
        microbatch_size=args.microbatch_size,
        gradient_clipping=getattr(args, "gradient_clipping", "global"),
        n_steps=args.rollout_chunks,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        gamma=args.gamma**args.horizon,
        gae_lambda=getattr(args, "gae_lambda", 0.95),
        learning_rate=args.actor_lr,
        ent_coef=0.001,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.02,
        prior_coef=args.prior_coef,
        kl_coef=args.kl_coef,
        critic_warmup_updates=args.critic_warmup_updates,
    )


def preflight(args):
    provenance = contract(args)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    print("Creating frozen training scene and loading ACT", flush=True)
    vector = DummyVecEnv([lambda: make_env(args)])
    try:
        model = make_model(args, vector)
        model.set_logger(configure(str(args.output), ["stdout", "csv", "json"]))
        obs = vector.reset()
        batch = obs_as_tensor(obs, args.device)
        policy = model.policy
        # Use the official LeRobot processor and inference method as oracle.
        from lerobot.policies import make_pre_post_processors

        pre, post = make_pre_post_processors(
            policy.actor.config,
            pretrained_path=policy.checkpoint,
            preprocessor_overrides={"device_processor": {"device": args.device}},
        )
        native_input = {
            "observation.state": batch["agent_pos"],
            **{
                "observation.images." + key: batch[key].float() / 255
                for key in ("overhead", "wrist")
            },
        }
        with torch.no_grad():
            normalized = pre(native_input)
            native = policy.actor.predict_action_chunk(normalized)[
                :, : args.horizon
            ].reshape(1, -1)
            proposed = policy.mean(batch)
            reference = policy.mean(batch, reference=True)
            native_physical = post(native.reshape(1, args.horizon, 6))
            proposed_physical = (
                proposed.reshape(1, args.horizon, 6) * (policy.action_std + 1e-8)
                + policy.action_mean
            )
            dist = policy.get_distribution(batch)
            actions = dist.sample()
            old_prob = dist.log_prob(actions)
            _, new_prob, _ = policy.evaluate_actions(batch, actions)
            altered = dict(batch, privileged=batch["privileged"] + 1)
            privileged_leak = float((policy.mean(altered) - proposed).abs().max())
            masked = dict(batch, action_mask=batch["action_mask"].clone())
            masked["action_mask"][:, 6:] = 0
            _, prefix_prob, _ = policy.evaluate_actions(masked, actions)
            changed_suffix = actions.clone()
            changed_suffix[:, 6:] += 100
            _, suffix_prob, _ = policy.evaluate_actions(masked, changed_suffix)
            suffix_error = float((prefix_prob - suffix_prob).abs().max())
        error = float((native - proposed).abs().max())
        physical_error = float(
            (native_physical.cpu() - proposed_physical.cpu()).abs().max()
        )
        probability_error = float((old_prob - new_prob).abs().max())
        if (
            error > 1e-5
            or physical_error > 1e-4
            or probability_error > 1e-5
            or not torch.equal(proposed, reference)
            or privileged_leak != 0
            or suffix_error != 0
        ):
            raise AssertionError(
                f"ACT adapter parity failed: {error}, {physical_error}, {probability_error}"
            )
        actor_before, reference_before = (
            parameter_digest(policy.actor),
            parameter_digest(policy.reference),
        )
        critic_before = parameter_digest(policy.critic_encoder)
        # Compare the copied encoder to the actual actor encoder output, not a
        # second hand-written encoder implementation.
        captured = []
        hook = policy.actor.model.encoder.register_forward_hook(
            lambda module, inputs, output: captured.append(output.detach().mean(0))
        )
        with torch.no_grad():
            policy.mean(batch)
            copied_features = policy.encoder_features(policy.batch(batch))
            feature_error = float((copied_features - captured[0]).abs().max())
            privileged_value_change = float(
                (policy.predict_values(altered) - policy.predict_values(batch))
                .abs()
                .max()
            )
        hook.remove()
        if feature_error > 1e-5 or privileged_value_change == 0:
            raise AssertionError(
                "Transferred critic feature parity or privileged fusion failed"
            )
        actor_ids = {id(p) for p in policy.actor.parameters()}
        if actor_ids & {id(p) for p in policy.critic_encoder.parameters()}:
            raise AssertionError("Actor and critic unexpectedly share weights")
        std_before = policy.log_std.detach().clone()
        # Two updates: critic warmup and a real ACT/PPO optimization update.
        budget = args.rollout_chunks * args.horizon * (args.critic_warmup_updates + 1)
        model.learn(total_timesteps=budget)
        critic_changed = parameter_digest(policy.critic_encoder) != critic_before
        actor_changed = parameter_digest(policy.actor) != actor_before
        reference_frozen = parameter_digest(policy.reference) == reference_before
        if (
            not actor_changed
            or not critic_changed
            or torch.equal(std_before, policy.log_std.detach())
            or not reference_frozen
            or not torch.isfinite(policy.log_std).all()
        ):
            raise AssertionError("ACT failed to update or frozen reference changed")
        model.save(args.output / "reload_check.zip")
        with torch.no_grad():
            expected = policy.mean(batch).cpu()
            expected_values = policy.predict_values(batch).cpu()
        del model, policy
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        restored = ACTPPO.load(args.output / "reload_check.zip", device=args.device)
        with torch.no_grad():
            reload_error = float(
                (restored.policy.mean(batch).cpu() - expected).abs().max()
            )
        with torch.no_grad():
            value_reload_error = float(
                (restored.policy.predict_values(batch).cpu() - expected_values)
                .abs()
                .max()
            )
        if reload_error > 1e-5 or value_reload_error > 1e-5:
            raise AssertionError("Saved policy does not reproduce predictions")
        result = dict(
            status="PASS",
            contract=provenance,
            normalized_mean_max_error=error,
            physical_action_max_error=physical_error,
            unchanged_logprob_max_error=probability_error,
            privileged_actor_input_leakage=privileged_leak,
            unexecuted_suffix_logprob_error=suffix_error,
            initial_physical_std=(
                restored.policy.action_std.detach().cpu()
                * np.exp(restored.policy.initial_logstd)
            ).tolist(),
            actor_updated=actor_changed,
            critic_encoder_updated=critic_changed,
            critic_encoder_feature_max_error=feature_error,
            privileged_value_change=privileged_value_change,
            value_reload_max_error=value_reload_error,
            frozen_reference_unchanged=reference_frozen,
            covariance_updated=not torch.equal(
                std_before, restored.policy.log_std.detach()
            ),
            reload_max_error=reload_error,
            primitive_steps=restored.num_timesteps,
            seconds=time.monotonic() - started,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()
            if args.device.startswith("cuda")
            else None,
            scope="Integration and gradient verification only; not a task-performance estimate",
        )
        write_json(args.output / "checks.json", result)
        # The reload artifact is only needed for this check, not a useful policy.
        (args.output / "reload_check.zip").unlink()
        print(json.dumps(result, indent=2), flush=True)
    finally:
        vector.close()


def export_actor(model, destination):
    destination.mkdir(parents=True)
    model.policy.actor.save_pretrained(destination)
    for source in Path(model.policy.checkpoint).glob("policy_*"):
        if source.is_file():
            shutil.copyfile(source, destination / source.name)


def evaluate_policy(args, policy, output, baseline=False, env_factory=None):
    factory = env_factory or make_env
    scope = validation_contract(args)
    suite = json.loads((args.suite / "manifest.json").read_text())
    if suite["role"] != "development_validation":
        raise ValueError(
            "This entry point only runs development validation, not final tests"
        )
    for name, key in (("model.mjb", "model_sha256"), ("states.npz", "states_sha256")):
        if sha256(args.suite / name) != suite[key]:
            raise ValueError("Validation suite checksum mismatch")
    rows = []
    # An interrupted evaluation may have left partial traces but no report.
    traces = output.parent / (output.stem + f"_traces_{time.time_ns()}")
    traces.mkdir(parents=True, exist_ok=False)
    for index, case in enumerate(
        suite["cases"][: args.case_limit] if args.case_limit else suite["cases"]
    ):
        env = factory(args, VisualScenarioEnv(args.suite, index))
        try:
            obs, _ = env.reset(seed=args.seed)
            states, actions = [capture_state(env.world.model, env.world.data)], []
            variation, smoothness_penalty, maximum_delta = 0.0, 0.0, 0.0
            jerk_energy, jerk_penalty, replan_jumps = 0.0, 0.0, []
            while True:
                batch = obs_as_tensor(
                    {k: v[None] for k, v in obs.items()}, policy.device
                )
                with torch.no_grad():
                    action = policy.mean(batch, reference=baseline)[0].cpu().numpy()
                obs, _, terminated, truncated, info = env.step(action)
                variation += info["action_variation_rad"]
                smoothness_penalty += info["smoothness_penalty"]
                jerk_energy += info["command_jerk_energy"]
                jerk_penalty += info["jerk_penalty"]
                if info["replan_jump_rad"] is not None:
                    replan_jumps.append(info["replan_jump_rad"])
                maximum_delta = max(maximum_delta, info["maximum_action_delta_rad"])
                actions.extend(info["targets"])
                states.append(capture_state(env.world.model, env.world.data))
                if terminated or truncated:
                    break
            row = dict(
                case=case["id"],
                appearance=case["family"],
                success=info["is_success"],
                failure=info["failure"],
                primitive_steps=info["episode_primitive_steps"],
                action_variation_rad=variation,
                maximum_action_delta_rad=maximum_delta,
                smoothness_penalty_sum=smoothness_penalty,
                command_jerk_energy=jerk_energy,
                command_jerk_rms_rad_s3=float(
                    1000 * np.sqrt(jerk_energy / (len(actions) * env.control_dt))
                ),
                jerk_penalty_sum=jerk_penalty,
                mean_replan_jump_rad=float(np.mean(replan_jumps)) if replan_jumps else None,
            )
            if "achieved_milestones" in info:
                row["achieved_milestones"] = info["achieved_milestones"]
            rows.append(row)
            np.savez_compressed(
                traces / (case["id"] + ".npz"),
                chunk_boundary_states=states,
                joint_targets=actions,
                bin_position=env.world.model.body_pos[env.world.box_body],
            )
            print(rows[-1], flush=True)
        finally:
            # Break the scene callback cycle after this finished evaluation.
            env.scene.physics_step_callback = None
            env.close()
            del env
            gc.collect()
    write_json(
        output,
        dict(
            controller="ACT_no_TE" if baseline else "ACT_PPO_mean_no_TE",
            temporal_ensemble_coeff=None,
            horizon=args.horizon,
            rows=rows,
            successes=sum(r["success"] for r in rows),
            suite_sha256=sha256(args.suite / "manifest.json"),
            validation_contract=scope,
            traces=str(traces),
        ),
    )


def train(args):
    provenance = contract(args)
    if args.preflight is None:
        raise ValueError(
            "Provide --preflight PATH/checks.json from a successful preflight"
        )
    checked = json.loads(args.preflight.read_text())
    if checked["status"] != "PASS" or checked["contract"] != provenance:
        raise ValueError(
            "Preflight is stale or uses different scene, source, normalization, or actor settings"
        )
    if args.resume is None:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(
            args.output / "execution.json",
            dict(
                contract=provenance,
                arguments={
                    k: str(v) if isinstance(v, Path) else v
                    for k, v in vars(args).items()
                },
            ),
        )
    else:
        execution = json.loads((args.output / "execution.json").read_text())
        check_resume_arguments(execution["arguments"], args)
        if execution["contract"] != provenance:
            raise ValueError("Resume output belongs to a different experiment")
        saved = json.loads(args.resume.with_name("contract.json").read_text())
        if saved["contract"] != provenance or saved["ppo_sha256"] != sha256(
            args.resume
        ):
            raise ValueError("Resume checkpoint contract mismatch")
    vector = DummyVecEnv([lambda: make_env(args)])
    started = time.monotonic()
    try:
        model = (
            make_model(args, vector)
            if args.resume is None
            else ACTPPO.load(args.resume, env=vector, device=args.device)
        )
        if args.total_steps <= model.num_timesteps:
            raise ValueError(
                "Total primitive-step target must exceed the restored checkpoint"
            )
        artifact_root = (
            args.output
            if args.resume is None
            else args.output / "continuations" / str(time.time_ns())
        )
        artifact_root.mkdir(parents=True, exist_ok=True)
        model.set_logger(configure(str(artifact_root), ["stdout", "csv", "json"]))
        # Required no-TE baseline, same chunk horizon and validation scenarios.
        if not (args.output / "baseline_no_te.json").exists():
            evaluate_policy(
                args, model.policy, args.output / "baseline_no_te.json", baseline=True
            )
        check_cached_validation(
            json.loads((args.output / "baseline_no_te.json").read_text()),
            provenance["validation"],
        )
        next_save = (model.num_timesteps // args.save_every + 1) * args.save_every
        next_eval = (model.num_timesteps // args.eval_every + 1) * args.eval_every
        best = (
            json.loads((args.output / "best.json").read_text())["successes"]
            if (args.output / "best.json").exists()
            else -1
        )
        if (args.output / "best.json").exists():
            check_cached_validation(
                json.loads((args.output / "best.json").read_text()),
                provenance["validation"],
            )

        def record_best(result_path, folder, step):
            nonlocal best
            result = json.loads(result_path.read_text())
            check_cached_validation(result, provenance["validation"])
            if result["successes"] > best:
                best = result["successes"]
                write_json(
                    args.output / "best.json",
                    dict(
                        primitive_steps=step,
                        successes=best,
                        checkpoint=str(folder),
                        validation_contract=provenance["validation"],
                    ),
                )

        latest_validation = None

        def after_update(current):
            nonlocal next_save, next_eval, best, latest_validation
            step = current.num_timesteps
            if step >= next_save or step >= next_eval:
                folder = artifact_root / "checkpoints" / f"{step:09d}"
                folder.mkdir(parents=True)
                current.save(folder / "ppo.zip")
                export_actor(current, folder / "pretrained_model")
                write_json(
                    folder / "contract.json",
                    dict(
                        contract=provenance,
                        primitive_steps=step,
                        ppo_sha256=sha256(folder / "ppo.zip"),
                    ),
                )
                if step >= next_eval:
                    result_path = folder / "validation.json"
                    evaluate_policy(args, current.policy, result_path)
                    latest_validation = (step, result_path)
                    record_best(result_path, folder, step)
                    next_eval = (step // args.eval_every + 1) * args.eval_every
                next_save = (step // args.save_every + 1) * args.save_every
            write_json(
                args.output / "status.json",
                dict(
                    phase="training",
                    primitive_steps=step,
                    best_validation_successes=best,
                    seconds=time.monotonic() - started,
                ),
            )

        model.after_update = after_update
        model.learn(
            total_timesteps=args.total_steps - model.num_timesteps,
            reset_num_timesteps=args.resume is None,
        )
        final = artifact_root / "checkpoints/final"
        final.mkdir(parents=True)
        model.save(final / "ppo.zip")
        export_actor(model, final / "pretrained_model")
        write_json(
            final / "contract.json",
            dict(
                contract=provenance,
                primitive_steps=model.num_timesteps,
                ppo_sha256=sha256(final / "ppo.zip"),
            ),
        )
        if (
            latest_validation is not None
            and latest_validation[0] == model.num_timesteps
        ):
            # Same weights: reuse the result rather than selecting on a noisy repeat.
            shutil.copyfile(latest_validation[1], final / "validation.json")
        else:
            evaluate_policy(args, model.policy, final / "validation.json")
        record_best(final / "validation.json", final, model.num_timesteps)
        write_json(
            args.output / "status.json",
            dict(
                phase="complete",
                primitive_steps=model.num_timesteps,
                seconds=time.monotonic() - started,
            ),
        )
    except BaseException as error:
        write_json(
            args.output / "status.json",
            dict(phase="failed", error=repr(error), seconds=time.monotonic() - started),
        )
        raise
    finally:
        vector.close()


def evaluate(args):
    contract(args)
    if args.ppo is None:
        raise ValueError("Provide --ppo checkpoint/ppo.zip")
    saved = json.loads(args.ppo.with_name("contract.json").read_text())
    if saved["contract"] != contract(args) or saved["ppo_sha256"] != sha256(args.ppo):
        raise ValueError("Evaluation contract/checkpoint mismatch")
    policy = ACTPPO.load(args.ppo, device=args.device).policy
    args.output.mkdir(parents=True, exist_ok=False)
    evaluate_policy(
        args, policy, args.output / "validation.json", baseline=args.baseline
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "train", "evaluate"))
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--ppo", type=Path)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Training checkpoint ppo.zip; total-steps is the overall target",
    )
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--rollout-chunks", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument(
        "--gradient-clipping", choices=("global", "separate"), default="global"
    )
    parser.add_argument("--std-lr", type=float, default=3e-6)
    parser.add_argument("--critic-head-lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--actor-lr", type=float, default=1e-9)
    parser.add_argument("--critic-lr", type=float, default=1e-5)
    parser.add_argument("--initial-logstd", type=float, default=-5.5)
    parser.add_argument(
        "--noise-correlation",
        type=float,
        default=0.0,
        help="Within-chunk AR1 exploration correlation; zero preserves independent noise",
    )
    parser.add_argument(
        "--initial-servo-std-deg",
        type=float,
        help="Optional physical exploration sigma in servo degrees for all six joints; overrides initial-logstd",
    )
    parser.add_argument("--prior-coef", type=float, default=2.0)
    parser.add_argument("--kl-coef", type=float, default=3.0)
    parser.add_argument(
        "--smoothness-weight",
        type=float,
        default=0.1,
        help="PAC-ACT-style weight * 0.1 * L2 change in applied actuator radians per tick",
    )
    parser.add_argument("--critic-warmup-updates", type=int, default=1)
    parser.add_argument("--train-scope", choices=("all", "decoder"), default="all")
    parser.add_argument("--nominal-only", action="store_true")
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument(
        "--total-steps",
        type=int,
        default=20480,
        help="Primitive 30Hz transitions; rounds up to a complete rollout",
    )
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--eval-every", type=int, default=10000)
    parser.add_argument(
        "--case-limit",
        type=int,
        help="Diagnostic evaluation only; omit for the full suite",
    )
    args = parser.parse_args()
    if (
        not 1 <= args.horizon <= 100
        or args.rollout_chunks < 2
        or args.batch_size < 2
        or args.epochs < 1
        or args.microbatch_size < 1
    ):
        parser.error("Invalid chunk, buffer, minibatch, or epoch setting")
    if (
        args.rollout_chunks % args.batch_size
        or not 0 < args.gamma < 1
        or not 0 < args.gae_lambda <= 1
    ):
        parser.error(
            "Rollout size must divide into minibatches; gamma in (0,1), GAE lambda in (0,1]"
        )
    if args.save_every <= 0 or args.eval_every <= 0 or args.total_steps < 1:
        parser.error("Step/save/evaluation budgets must be positive")
    if (
        args.actor_lr <= 0
        or args.critic_lr <= 0
        or args.critic_head_lr <= 0
        or args.std_lr <= 0
        or args.prior_coef < 0
        or args.kl_coef < 0
        or args.critic_warmup_updates < 0
        or not np.isfinite(args.smoothness_weight)
        or args.smoothness_weight < 0
    ):
        parser.error(
            "Learning rates must be positive; penalties/warmup must be nonnegative"
        )
    if (
        not -8 <= args.initial_logstd <= -1
        or not np.isfinite(args.noise_correlation)
        or not 0 <= args.noise_correlation < 1
        or args.case_limit is not None
        and args.case_limit < 1
    ):
        parser.error(
            "Initial logstd in [-8,-1]; noise correlation in [0,1); case-limit positive"
        )
    torch.set_num_threads(4)
    set_random_seed(args.seed, using_cuda=args.device.startswith("cuda"))
    globals()[args.command](args)


if __name__ == "__main__":
    main()
