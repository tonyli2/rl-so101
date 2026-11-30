"""Fast assembly checks: all numeric labels, metadata, and sampled video decoding.

This complements the full per-episode validation performed before commit. It
does not replace that gate or claim to perform a new collision audit.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lerobot.datasets import LeRobotDataset
from recording.replay import _episodes


def check_preserved_motion(source, combined, rows):
    """Compare every derived numeric row and full archived array to its source."""
    original = LeRobotDataset(
        "local/source-check", root=Path(source), video_backend="pyav"
    )
    keys = ["observation.state", "action"]
    a = original.hf_dataset.select_columns(keys).with_format("numpy")[:]
    b = combined.hf_dataset.select_columns(keys).with_format("numpy")[:]
    for row in rows:
        old = original.meta.episodes[row["source_episode_index"]]
        new = combined.meta.episodes[row["episode_index"]]
        old_slice = slice(old["dataset_from_index"], old["dataset_to_index"])
        new_slice = slice(new["dataset_from_index"], new["dataset_to_index"])
        for key in keys:
            np.testing.assert_allclose(
                b[key][new_slice], a[key][old_slice], atol=1e-4, rtol=0
            )
        source_file = (
            Path(source)
            / "sim_archive/episodes"
            / (row["source_episode_uuid"] + ".npz")
        )
        output_file = (
            combined.root / "sim_archive/episodes" / (row["episode_uuid"] + ".npz")
        )
        with (
            np.load(source_file) as original_arrays,
            np.load(output_file) as derived_arrays,
        ):
            assert set(original_arrays.files) == set(derived_arrays.files)
            for key in original_arrays.files:
                np.testing.assert_array_equal(original_arrays[key], derived_arrays[key])
    return {
        "episodes": len(rows),
        "all_archived_arrays_bit_identical": True,
        "all_native_action_state_rows_match_source": True,
    }


def check_dataset(root, *, sample_video=True):
    root = Path(root)
    dataset = LeRobotDataset("local/assembly-check", root=root, video_backend="pyav")
    manifests = _episodes(root)
    assert len(manifests) == dataset.num_episodes
    assert sum(m["transition_count"] for m in manifests) == len(dataset)
    columns = dataset.hf_dataset.select_columns(
        ["episode_index", "frame_index", "timestamp", "observation.state", "action"]
    ).with_format("numpy")[:]
    offset = 0
    for index, manifest in enumerate(manifests):
        count = manifest["transition_count"]
        assert manifest["episode_index"] == index
        selected = slice(offset, offset + count)
        np.testing.assert_array_equal(columns["episode_index"][selected], index)
        np.testing.assert_array_equal(
            columns["frame_index"][selected], np.arange(count)
        )
        np.testing.assert_allclose(
            columns["timestamp"][selected], np.arange(count) / dataset.fps, atol=1e-5
        )
        for key in ("observation.state", "action"):
            assert np.isfinite(columns[key][selected]).all()
        archive = root / "sim_archive/episodes" / (manifest["episode_uuid"] + ".npz")
        with np.load(archive) as arrays:
            np.testing.assert_allclose(
                columns["action"][selected], arrays["applied_actions"], atol=1e-4
            )
        row = dataset.meta.episodes[index]
        assert row["length"] == count
        for key in dataset.meta.video_keys:
            assert (root / dataset.meta.get_video_file_path(index, key)).is_file()
        if sample_video:
            for frame in sorted({0, count // 2, count - 1}):
                item = dataset[offset + frame]
                for key in dataset.meta.video_keys:
                    image = np.asarray(item[key])
                    h, w, c = dataset.meta.features[key]["shape"]
                    assert image.shape in ((c, h, w), (h, w, c))
                    assert np.isfinite(image).all()
        offset += count
        print("ASSEMBLY CHECK", index + 1, "/", len(manifests), flush=True)
    report = {
        "status": "PASS",
        "episodes": len(manifests),
        "frames": len(dataset),
        "numeric_rows_checked": "all",
        "decoded_frames_per_episode": 3 if sample_video else 0,
        "collision_audit": "Inherited collection gates; not repeated here",
    }
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    report_path = args.bundle / "export.json"
    report = json.loads(report_path.read_text())
    if report["status"] != "complete":
        raise ValueError("Assembly must finish first")
    combined = LeRobotDataset(
        "local/handoff-check", root=args.bundle / "all", video_backend="pyav"
    )
    preserved = check_preserved_motion(args.source, combined, report["rows"])
    source_rows = _episodes(args.source)
    for item in source_rows:
        for key in (
            "self_collision_check",
            "upright_collision_check",
            "curtain_collision_check",
        ):
            assert item["metadata"][key]["passed"] is True
            assert item["metadata"][key]["physics_substeps"] is True
    preserved["source_collection_collision_gates_passed"] = len(source_rows)
    groups = {}
    for row in report["rows"]:
        groups.setdefault(row["source_episode_uuid"], []).append(row)
    assert len(groups) == 50
    for family in groups.values():
        assert sorted(r["variant"] for r in family) == [0, 1, 2, 3]
        assert len({r["split"] for r in family}) == 1
    stats = (args.bundle / "all/meta/stats.json").read_bytes()
    assert stats == (args.bundle / "splits/train/meta/stats.json").read_bytes()
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_train_eval_datasets
    from lerobot.policies.act.configuration_act import ACTConfig

    config = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="local/handoff-check",
            root=args.bundle / "all",
            episodes=report["native_episode_order"],
            eval_split=0.1,
            video_backend="pyav",
        ),
        policy=ACTConfig(device="cpu"),
    )
    train, evaluation = make_train_eval_datasets(config)
    assert train.episodes == report["train_indices"]
    assert evaluation.episodes == report["eval_indices"]
    first = train[0]
    assert first["action"].shape == (100, 6)
    preserved["native_act_grouped_split_verified"] = True
    preserved["native_act_action_chunk_shape"] = list(first["action"].shape)
    report["handoff_check"] = preserved
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(report_path)
    print("HANDOFF CHECK PASS", json.dumps(preserved), flush=True)


if __name__ == "__main__":
    main()
