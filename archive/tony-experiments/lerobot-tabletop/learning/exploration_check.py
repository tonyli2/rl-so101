"""Paired training-only rollouts: zero residual versus initial ResiP exploration."""

import json
import time
from collections import Counter

import numpy as np
import torch
from recording.archive import capture_state

from learning.residual_ppo import ResiPPolicy, assert_frozen, parameter_digest
from learning.residual_task import sha256


def run(args, teacher_factory):
    output = args.run / args.name
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.run / "manifest.json").read_text())
    allowed = {s["uuid"] for s in manifest["sources"]}
    excluded = set(manifest["excluded_source_uuids"])
    if allowed & excluded:
        raise ValueError("Training reset families overlap held-out sources")
    config = dict(
        episodes_per_condition=args.episodes,
        seed=args.seed,
        conditions=["zero_residual", "initial_exploration"],
        bundle_sha256=sha256(args.run / "manifest.json"),
        scope="Training layouts only. No PPO updates, validation or final-test access.",
        pairing="Same integration state and bin position; independent GPU image rendering may differ slightly.",
        init_logstd=args.init_logstd,
        reference_controls=str(args.reference_controls)
        if args.reference_controls
        else None,
    )
    (output / "execution.json").write_text(json.dumps(config, indent=2) + "\n")
    env = teacher_factory(args.run, args.device)
    rows = []
    started = time.monotonic()
    try:
        policy = ResiPPolicy(
            env.observation_space,
            env.action_space,
            lambda _: 3e-4,
            initial_logstd=args.init_logstd,
        ).eval()
        actor_digest = parameter_digest(policy)
        act_digest = parameter_digest(env.base.policy)
        physical_std = env.action_norm.half_range * 0.1 * np.exp(args.init_logstd)
        controls = args.reference_controls
        if controls:
            prior = json.loads((controls / "execution.json").read_text())
            if (
                prior["bundle_sha256"] != config["bundle_sha256"]
                or prior["seed"] != args.seed
            ):
                raise ValueError("Reference controls use a different bundle or seed")
        for episode in range(args.episodes):
            reference_state, reference_bin = None, None
            conditions = config["conditions"]
            if controls:
                control_path = controls / f"pair{episode:03d}_zero_residual.json"
                control_row = json.loads(control_path.read_text())
                with np.load(control_path.with_suffix(".npz")) as trace:
                    reference_state = trace["states"][0].copy()
                    reference_bin = trace["bin_position"].copy()
                if (
                    control_row["seed"] != args.seed + episode
                    or control_row["condition"] != "zero_residual"
                ):
                    raise ValueError("Mismatched reference control")
                rows.append({**control_row, "reused_from": str(control_path)})
                conditions = ["initial_exploration"]
            for condition in conditions:
                key = f"pair{episode:03d}_{condition}"
                seed = args.seed + episode
                torch.manual_seed(seed)
                observation, reset_info = env.reset(seed=seed)
                if reset_info["source_uuid"] not in allowed:
                    raise RuntimeError("Reset did not come from training sources")
                if controls and reset_info["source_uuid"] != control_row["source_uuid"]:
                    raise RuntimeError("Reset does not match reference control source")
                world = env.scene._ensure_world()
                initial = capture_state(world.model, world.data)
                bin_position = world.model.body_pos[world.box_body].copy()
                if reference_state is None:
                    reference_state, reference_bin = initial.copy(), bin_position.copy()
                else:
                    np.testing.assert_array_equal(initial, reference_state)
                    np.testing.assert_array_equal(bin_position, reference_bin)
                states = [initial]
                observations, residuals, baselines, targets, applied, rewards = (
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                )
                episode_started = time.monotonic()
                for step in range(manifest["deadline"]):
                    with torch.inference_mode():
                        distribution = policy.get_distribution(
                            torch.as_tensor(observation)[None]
                        ).distribution
                        if not torch.all(distribution.mean == 0):
                            raise RuntimeError("Initial residual mean is not zero")
                        residual = (
                            distribution.sample()[0].numpy()
                            if condition == "initial_exploration"
                            else np.zeros(6, np.float32)
                        )
                    observations.append(observation.copy())
                    observation, reward, terminal, truncated, info = env.step(residual)
                    states.append(capture_state(world.model, world.data))
                    residuals.append(residual.copy())
                    baselines.append(info["base_action"].copy())
                    targets.append(info["proposed_target"].copy())
                    applied.append(info["applied_action"].copy())
                    rewards.append(reward)
                    if terminal or truncated:
                        break
                row = dict(
                    id=key,
                    episode=episode,
                    seed=seed,
                    condition=condition,
                    source_uuid=reset_info["source_uuid"],
                    layout=reset_info["layout"],
                    task_success=bool(info["is_success"]),
                    failure=info["failure"],
                    first_contact=info["forbidden_contact"],
                    steps=step + 1,
                    seconds=time.monotonic() - episode_started,
                    return_=float(sum(rewards)),
                    clipped_steps=int(
                        np.sum(
                            np.max(
                                np.abs(np.asarray(targets) - np.asarray(applied)),
                                axis=1,
                            )
                            > 1e-4
                        )
                    ),
                )
                np.savez_compressed(
                    output / f"{key}.npz",
                    states=states,
                    bin_position=bin_position,
                    observations=observations,
                    raw_residuals=residuals,
                    base_actions=baselines,
                    proposed_targets=targets,
                    applied_actions=applied,
                    rewards=rewards,
                )
                (output / f"{key}.json").write_text(json.dumps(row, indent=2) + "\n")
                rows.append(row)
                print(
                    json.dumps(
                        {
                            k: row[k]
                            for k in (
                                "id",
                                "task_success",
                                "failure",
                                "steps",
                                "seconds",
                            )
                        }
                    ),
                    flush=True,
                )
        assert_frozen(env.base.policy)
        if (
            parameter_digest(policy) != actor_digest
            or parameter_digest(env.base.policy) != act_digest
        ):
            raise RuntimeError("Preflight changed policy weights")
        groups = {}
        for condition in config["conditions"]:
            selected = [r for r in rows if r["condition"] == condition]
            groups[condition] = dict(
                episodes=len(selected),
                successes=sum(r["task_success"] for r in selected),
                failures=dict(
                    Counter(r["failure"] for r in selected if not r["task_success"])
                ),
                steps=sum(r["steps"] for r in selected),
                clipped_steps=sum(r["clipped_steps"] for r in selected),
            )
        report = dict(
            **config,
            groups=groups,
            act_unchanged=True,
            residual_unchanged=True,
            physical_exploration_std_native=physical_std.tolist(),
            total_seconds=time.monotonic() - started,
            observed_successful_exploration=groups["initial_exploration"]["successes"]
            > 0,
            limitation="Small preflight sample, not validation or evidence of learning/generalization.",
        )
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print("COMPLETE", json.dumps(report), flush=True)
    finally:
        env.close()
