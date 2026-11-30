"""Score the training-family human snapshots with the PPO milestone reward."""

import argparse
import json
from pathlib import Path

import numpy as np
from recording.archive import load_episode_archive, restore_state

from learning.placement import PlacementMilestones, PlacementReward
from learning.student_scene import STATE_FIELDS, privileged_state, wire_world
from learning.tabletop import EvaluationEnv

GAMMA = 0.99
DEADLINE = 900
SETTLE_TICKS = 15
MILESTONES = tuple(PlacementMilestones.bonuses)
FEATURES = [name for name, _ in STATE_FIELDS] + [
    *(f"achieved_{name}" for name in MILESTONES),
    "settled_fraction",
    "remaining_fraction",
]


def critic_observation(world, events, settled, tick):
    progress = [name in events.achieved for name in MILESTONES]
    progress += [settled / SETTLE_TICKS, (DEADLINE - tick) / DEADLINE]
    return np.concatenate(
        [privileged_state(world), np.asarray(progress, dtype=np.float32)]
    )


def discounted_returns(reward, gamma=GAMMA):
    targets = np.empty(len(reward), dtype=np.float32)
    value = 0.0
    for i in reversed(range(len(reward))):
        value = reward[i] + gamma * value
        targets[i] = value
    return targets


def human_trajectory(source, uuid):
    manifest, arrays, model = load_episode_archive(source, uuid)
    metadata = manifest["metadata"]
    assert (
        metadata["fps"] == 30
        and metadata["policy_eligible"]
        and metadata["outcome"] == "success"
    )
    for gate in (
        "self_collision_check",
        "upright_collision_check",
        "curtain_collision_check",
    ):
        assert metadata[gate]["passed"] and metadata[gate]["physics_substeps"]
    world = wire_world(model)
    env = EvaluationEnv()
    env._world = world
    reward_model = PlacementReward(world)
    events = PlacementMilestones()
    restore_state(model, world.data, arrays["states"][0])
    observations, rewards = [], []
    settled = 0
    for tick, next_state in enumerate(arrays["states"][1 : DEADLINE + 1]):
        observations.append(critic_observation(world, events, settled, tick))
        restore_state(model, world.data, next_state)
        settled = settled + 1 if env.placement_valid() else 0
        success = settled >= SETTLE_TICKS
        terms = events.score_state(world, reward_model, success=success)
        rewards.append(
            terms["task_reward"] + terms["milestone_reward"] - terms["time_penalty"]
        )
        if success:
            return np.stack(observations), np.asarray(rewards, dtype=np.float32)
    return None


def prepare(source, manifest, destination):
    assert not destination.exists()
    export = json.loads(manifest.read_text())
    sources = {
        row["source_episode_uuid"] for row in export["rows"] if row["split"] == "train"
    }
    held = {
        row["source_episode_uuid"] for row in export["rows"] if row["split"] == "eval"
    }
    assert len(sources) == 45 and len(held) == 5 and not sources & held
    features, rewards, returns, episodes = [], [], [], []
    skipped = []
    for uuid in sorted(sources):
        result = human_trajectory(source, uuid)
        if result is None:
            skipped.append(uuid)
            continue
        state, reward = result
        features.append(state)
        rewards.append(reward)
        returns.append(discounted_returns(reward))
        episodes.append(np.repeat(uuid, len(reward)))
    assert features
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        np.savez_compressed(
            output,
            state=np.concatenate(features),
            rewards=np.concatenate(rewards),
            returns=np.concatenate(returns),
            source_uuid=np.concatenate(episodes),
            feature_groups=FEATURES,
            skipped_uuids=skipped,
            gamma=GAMMA,
        )
    print(
        f"Prepared {len(episodes)}/{len(sources)} human successes, {sum(map(len, rewards))} critic targets. "
        f"Skipped {len(skipped)} without a complete settled placement under the PPO gate.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.export, args.output)


if __name__ == "__main__":
    main()
