"""Evaluate frozen ACT with a different execution prefix, without training."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from learning.act_ppo_policy import ACTChunkPolicy
from learning.residual_task import sha256
from learning.visual_test_suite import VisualScenarioEnv
from stable_baselines3.common.utils import set_random_seed
from train_act_ppo import REPO, contract, evaluate_policy, make_env, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot", type=Path, default=REPO / "outputs/act-ppo/pilot-20k"
    )
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--smoothness-weight", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()
    cli.pilot, cli.output = cli.pilot.resolve(), cli.output.resolve()
    prior = json.loads((cli.pilot / "execution.json").read_text())
    args = SimpleNamespace(**prior["arguments"])
    for field in ("bundle", "suite"):
        setattr(args, field, Path(getattr(args, field)))
    args.horizon, args.case_limit, args.output = cli.horizon, None, cli.output
    args.smoothness_weight = cli.smoothness_weight
    args.critic_head_lr = getattr(args, "critic_head_lr", 1e-4)
    args.std_lr = getattr(args, "std_lr", 3e-6)
    args.microbatch_size = getattr(args, "microbatch_size", 1)
    if not 1 <= args.horizon <= 100:
        parser.error("horizon must be between 1 and 100")
    torch.set_num_threads(4)
    set_random_seed(args.seed, using_cuda=args.device.startswith("cuda"))
    provenance = contract(args)
    checkpoint = provenance["checkpoint"]
    cli.output.mkdir(parents=True, exist_ok=False)
    write_json(
        cli.output / "execution.json",
        dict(
            controller="Frozen ACT without temporal ensembling",
            execution="entire predicted chunk"
            if cli.horizon == 100
            else "prediction prefix",
            contract=provenance,
            evaluation_script_sha256=sha256(__file__),
            previous_pilot=str(cli.pilot),
            training=False,
        ),
    )
    space_env = make_env(args, VisualScenarioEnv(args.suite, 0))
    try:
        policy = (
            ACTChunkPolicy(
                space_env.observation_space,
                space_env.action_space,
                lambda _: args.actor_lr,
                checkpoint=checkpoint,
                horizon=args.horizon,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                initial_logstd=args.initial_logstd,
                train_scope=args.train_scope,
            )
            .to(args.device)
            .eval()
            .requires_grad_(False)
        )
    finally:
        space_env.close()
    if policy.actor.config.chunk_size != 100:
        raise ValueError("Expected the original 100-action ACT checkpoint")
    evaluate_policy(args, policy, cli.output / "validation.json", baseline=True)
    result = json.loads((cli.output / "validation.json").read_text())
    old = json.loads((cli.pilot / "baseline_no_te.json").read_text())
    if [r["case"] for r in old["rows"]] != [r["case"] for r in result["rows"]]:
        raise ValueError("Comparison cases differ")
    summary = dict(
        cases=len(result["rows"]),
        old_prefix=old["horizon"],
        old_successes=old["successes"],
        new_prefix=result["horizon"],
        new_successes=result["successes"],
        by_appearance={
            kind: dict(
                cases=sum(r["appearance"] == kind for r in result["rows"]),
                successes=sum(
                    r["success"] for r in result["rows"] if r["appearance"] == kind
                ),
            )
            for kind in ("nominal", "randomized")
        },
        limitation="Same frozen weights, scene, precision, seed and cases; execution horizon differs. Native rollout variation remains possible.",
    )
    write_json(cli.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
