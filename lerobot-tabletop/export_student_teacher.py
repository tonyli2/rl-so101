"""Export clean teacher rollouts as native LeRobot data and save all critic targets."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from learning.student_critic_targets import FEATURES, GAMMA  # noqa: E402
from lerobot.datasets import LeRobotDataset, VideoEncodingManager  # noqa: E402
from recording.archive import (
    restore_state,  # noqa: E402
    sha256_file,  # noqa: E402
)
from recording.replay import _observation  # noqa: E402
from recording.schema import (  # noqa: E402
    CAMERAS,
    check_encoder,
    create_dataset,
    learning_frame,
    wait_for_encoder_space,
)
from recording.visual_randomization import apply_profile, augment_image  # noqa: E402


def export(attempts, output):
    config = json.loads((attempts / "collection.json").read_text())
    bundle = Path(config["bundle"])
    model_path = bundle / "model.mjb"
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (
        sha256_file(bundle / "manifest.json") != config["bundle_manifest_sha256"]
        or sha256_file(model_path) != manifest["model_sha256"]
    ):
        raise ValueError("The saved teacher scene changed after collection")
    actor_attempts, critic = (
        [],
        {
            key: []
            for key in (
                "state",
                "rewards",
                "returns",
                "source_uuid",
                "start_family",
                "outcome",
            )
        },
    )
    outcomes = {}
    for attempt in sorted(attempts.glob("attempt-*.npz")):
        with np.load(attempt) as data:
            info = json.loads(data["metadata"].item())
            layout = (
                "near_training_layout"
                if "sampling_center" in info["layout"]
                else "independent"
            )
            outcomes.setdefault(layout, Counter())[info["outcome"]] += 1
            count = info["ticks"]
            assert (
                len(data["state"])
                == len(data["rewards"])
                == len(data["returns"])
                == count
            )
            assert len(data["states"]) == count + 1 and len(data["action"]) == count
            assert (
                data["feature_groups"].tolist() == FEATURES
                and float(data["gamma"]) == GAMMA
            )
            if info["outcome"] == "success":
                assert info["first_contact"] is None
                actor_attempts.append((attempt, info))
            for key in ("state", "rewards", "returns"):
                critic[key].append(data[key])
            critic["source_uuid"].append(np.repeat(f"act-seed-{info['seed']}", count))
            critic["start_family"].append(np.repeat(info["source_uuid"], count))
            critic["outcome"].append(np.repeat(info["outcome"], count))
    if not actor_attempts:
        raise ValueError("No clean teacher episodes to export")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    repo_id = f"local/{output.name}"
    with TemporaryDirectory(dir=output.parent, prefix=".teacher-export-") as tmp:
        stage = Path(tmp) / output.name
        actor = stage / "actor"
        dataset = create_dataset(actor, repo_id)
        labels, joints = [], []
        with VideoEncodingManager(dataset):
            for i, (attempt, info) in enumerate(actor_attempts):
                model = mujoco.MjModel.from_binary_path(str(model_path))
                model.body_pos[model.body("box").id] = info["layout"]["bin_position"]
                profile = info["profile"]
                apply_profile(model, profile)
                data = mujoco.MjData(model)
                with np.load(attempt) as archive:
                    states, actions = archive["states"], archive["action"]
                    joints.append(archive["state"][:, :6])
                labels.append(actions)
                with mujoco.Renderer(model, 480, 640) as renderer:
                    for tick, action in enumerate(actions):
                        restore_state(model, data, states[tick])
                        obs = _observation(
                            model, data, renderer, {"camera_map": CAMERAS}
                        )
                        for camera_index, (key, image) in enumerate(
                            obs["pixels"].items()
                        ):
                            obs["pixels"][key] = augment_image(
                                image, profile, camera_index, tick
                            )
                        wait_for_encoder_space(dataset)
                        dataset.add_frame(
                            learning_frame(obs, action, manifest["instruction"])
                        )
                    check_encoder(dataset)
                    dataset.save_episode()
                print(
                    f"Exported clean teacher episode {i + 1}/{len(actor_attempts)}",
                    flush=True,
                )
        check = LeRobotDataset(
            repo_id, root=actor, video_backend="pyav", return_uint8=True
        )
        expected = np.concatenate(labels)
        assert check.num_episodes == len(actor_attempts) and len(check) == len(expected)
        actual = check.hf_dataset.select_columns(["action"]).with_format("numpy")[:][
            "action"
        ]
        np.testing.assert_array_equal(actual, expected)
        actual_joints = check.hf_dataset.select_columns(
            ["observation.state"]
        ).with_format("numpy")[:]["observation.state"]
        np.testing.assert_array_equal(actual_joints, np.concatenate(joints))
        offset = 0
        for episode in labels:
            for tick in (0, len(episode) // 2, len(episode) - 1):
                sample = check[offset + tick]
                for key in CAMERAS:
                    assert sample[f"observation.images.{key}"].shape == (3, 480, 640)
            offset += len(episode)
        np.savez_compressed(
            stage / "critic-targets.npz",
            **{k: np.concatenate(v) for k, v in critic.items()},
            feature_groups=FEATURES,
            gamma=GAMMA,
        )
        summary = {
            **config,
            "actor_episodes": len(labels),
            "actor_frames": len(expected),
            "actor_episode_seeds": [info["seed"] for _, info in actor_attempts],
            "critic_attempts": len(critic["state"]),
            "critic_frames": sum(map(len, critic["state"])),
            "outcomes_by_layout_sampling": outcomes,
        }
        (stage / "export.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(output)
    print(f"Verified actor and critic exports under {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.attempts, args.output)


if __name__ == "__main__":
    main()
