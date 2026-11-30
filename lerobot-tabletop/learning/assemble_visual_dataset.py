"""Preserve original media, render only missing variants, and split by metadata."""

import errno
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import (
    _copy_and_reindex_data,
    _copy_and_reindex_episodes_metadata,
    merge_datasets,
)
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from recording.replay import _episodes

from learning.check_visual_dataset import check_dataset
from learning.export_visual_dataset import atomic_json, export, fingerprint, make_plan


def link_or_copy(source, destination):
    try:
        return os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        return shutil.copy2(source, destination)


def metadata_view(dataset, destination, indices):
    """Native data/metadata reindexing, with whole video files preserved exactly.

    There is deliberately no video trimming, decoding, or encoding in this path.
    Files can contain unused intervals; the native episode metadata selects the
    permitted intervals. This is normal shared-container dataset semantics.
    """
    if destination.exists():
        raise FileExistsError(destination)
    mapping = {old: new for new, old in enumerate(sorted(indices))}
    meta = LeRobotDatasetMetadata.create(
        repo_id=f"local/{destination.parent.name}-{destination.name}",
        root=destination,
        fps=dataset.meta.fps,
        features=dataset.meta.features,
        robot_type=dataset.meta.robot_type,
        use_videos=bool(dataset.meta.video_keys),
        chunks_size=dataset.meta.chunks_size,
        data_files_size_in_mb=dataset.meta.data_files_size_in_mb,
        video_files_size_in_mb=dataset.meta.video_files_size_in_mb,
    )
    videos = {}
    for old, new in mapping.items():
        row = dataset.meta.episodes[old]
        videos[new] = {k: v for k, v in row.items() if k.startswith("videos/")}
        for key in dataset.meta.video_keys:
            relative = dataset.meta.get_video_file_path(old, key)
            target = destination / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                link_or_copy(dataset.root / relative, target)
    data = _copy_and_reindex_data(dataset, meta, mapping)
    _copy_and_reindex_episodes_metadata(dataset, meta, mapping, data, videos)
    return LeRobotDataset(meta.repo_id, root=destination, video_backend="pyav")


def copy_archives(source, destination, mapping):
    manifests = {}
    for path in (source / "sim_archive/episodes").glob("*.json"):
        item = json.loads(path.read_text())
        if item["status"] == "committed":
            manifests[item["episode_index"]] = (path, item)
    folder = destination / "sim_archive/episodes"
    folder.mkdir(parents=True, exist_ok=True)
    for old, new in mapping.items():
        path, item = manifests[old]
        if old == new:
            shutil.copy2(path, folder / path.name)
        else:
            item = json.loads(json.dumps(item))
            item["episode_index"] = new
            atomic_json(folder / path.name, item)
        target = folder / path.with_suffix(".npz").name
        if not target.exists():
            link_or_copy(path.with_suffix(".npz"), target)
        scene = item["scene_id"]
        target = destination / "sim_archive/scenes" / scene
        if not target.exists():
            shutil.copytree(
                source / "sim_archive/scenes" / scene,
                target,
                copy_function=link_or_copy,
            )


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def normalize_metadata_locations(root):
    """Repair stale metadata-shard references emitted by native aggregation.

    LeRobot 0.6.2 can pack metadata into one file while retaining its source
    file indices. Record actual physical locations before native split tools
    use those references to load per-episode statistics.
    """
    for path in sorted((root / "meta/episodes").glob("chunk-*/*.parquet")):
        frame = pd.read_parquet(path)
        chunk = int(path.parent.name.split("-")[1])
        file = int(path.stem.split("-")[1])
        frame["meta/episodes/chunk_index"] = chunk
        frame["meta/episodes/file_index"] = file
        frame.to_parquet(path, index=False)


def assemble(source, output, *, resume=False):
    source = source.resolve()
    output = output.resolve()
    if source == output or source in output.parents:
        raise ValueError("Output must be separate from source")
    if output.exists() and not (output / "export.json").is_file():
        raise FileExistsError("Output is not a resumable visual export")
    source_rows = _episodes(source)
    if len(source_rows) != 50:
        raise ValueError("Expected 50 original episodes")
    families = make_plan(source_rows)
    eval_families = {r["source_episode_uuid"] for r in families if r["split"] == "eval"}
    code_hash = sha(Path(__file__).parents[1] / "recording/visual_randomization.py")
    if (output / "export.json").exists():
        prior = json.loads((output / "export.json").read_text())
        if not prior.get("preserve_originals"):
            raise ValueError("Legacy export: choose a new output directory")
        if not resume:
            raise FileExistsError("Use --resume for this export")
        if prior.get("status") == "complete":
            print("Already complete", output, flush=True)
            return
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(
        output / "export.json",
        {
            "status": "running",
            "preserve_originals": True,
            "source": str(source),
            "visual_code_sha256": code_hash,
        },
    )
    stage = output / "randomized"
    stage_report = stage / "export.json"
    stage_complete = (
        stage_report.exists()
        and json.loads(stage_report.read_text()).get("status") == "complete"
    )
    if stage_complete:
        saved = json.loads(stage_report.read_text())
        if saved["visual_code_sha256"] != code_hash or saved["source"] != str(source):
            raise ValueError(
                "Completed variants belong to a different source or appearance code"
            )
        if saved["rows"] != make_plan(source_rows, variants=(1, 2, 3)):
            raise ValueError("Completed variants do not match the frozen plan")
    if not stage_complete:
        export(source, stage, resume=stage.exists(), variants=(1, 2, 3))
    root = output / "all"
    original = LeRobotDataset("local/sim-varying-1", root=source, video_backend="pyav")
    randomized = LeRobotDataset(
        "local/randomized-variants", root=stage / "all", video_backend="pyav"
    )
    print(
        "ASSEMBLING: byte-copy video files, no nominal rendering or encoding",
        flush=True,
    )
    if not root.exists():
        merge_datasets(
            [original, randomized],
            f"local/{output.name}",
            output_dir=root,
            concatenate_videos=False,
            concatenate_data=False,
        )
    normalize_metadata_locations(root)
    combined = LeRobotDataset(f"local/{output.name}", root=root, video_backend="pyav")
    if combined.num_episodes != 200 or len(combined) != 4 * len(original):
        raise ValueError("Incomplete native merge; inspect before retrying")
    copy_archives(source, root, {i: i for i in range(50)})
    copy_archives(stage / "all", root, {i: i + 50 for i in range(150)})
    aug_plan = json.loads((stage / "export.json").read_text())["rows"]
    rows = []
    for i, item in enumerate(source_rows):
        rows.append(
            {
                "episode_index": i,
                "episode_uuid": item["episode_uuid"],
                "source_episode_index": i,
                "source_episode_uuid": item["episode_uuid"],
                "variant": 0,
            }
        )
    rows += [{**r, "episode_index": r["episode_index"] + 50} for r in aug_plan]
    for r in rows:
        r["split"] = "eval" if r["source_episode_uuid"] in eval_families else "train"
    train_indices = sorted(r["episode_index"] for r in rows if r["split"] == "train")
    eval_indices = sorted(r["episode_index"] for r in rows if r["split"] == "eval")
    assert len(train_indices) == 180 and len(eval_indices) == 20
    for name, indices in [("train", train_indices), ("eval", eval_indices)]:
        target = output / "splits" / name
        if target.exists():
            # Only derived metadata views are rebuilt; shared video bytes stay intact.
            shutil.rmtree(target)
        metadata_view(combined, target, indices)
        copy_archives(root, target, {old: new for new, old in enumerate(indices)})
        check_dataset(target, sample_video=False)
    # Verify every original numeric label and every original MP4 byte.
    columns = [
        "observation.state",
        "action",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    ]
    a = original.hf_dataset.select_columns(columns).with_format("numpy")[:]
    b = (
        combined.hf_dataset.select(range(len(original)))
        .select_columns(columns)
        .with_format("numpy")[:]
    )
    for key in columns:
        np.testing.assert_array_equal(a[key], b[key])
    verified = {}
    for i in range(50):
        for key in original.meta.video_keys:
            src = source / original.meta.get_video_file_path(i, key)
            dst = root / combined.meta.get_video_file_path(i, key)
            if str(src.relative_to(source)) not in verified:
                digest = sha(src)
                if sha(dst) != digest:
                    raise RuntimeError("An original video changed")
                verified[str(src.relative_to(source))] = digest
    assembly_check = check_dataset(root)
    shutil.copy2(root / "meta/stats.json", output / "all_episode_stats_reference.json")
    shutil.copy2(output / "splits/train/meta/stats.json", root / "meta/stats.json")
    source_digest, _ = fingerprint(source)
    expected = json.loads((stage / "export.json").read_text())["source_sha256"]
    if source_digest != expected:
        raise RuntimeError("Original source changed")
    report = {
        "assembly_check": assembly_check,
        "status": "complete",
        "preserve_originals": True,
        "source": str(source),
        "source_sha256": source_digest,
        "source_files": json.loads(stage_report.read_text())["source_files"],
        "visual_code_sha256": code_hash,
        "rows": rows,
        "train_indices": train_indices,
        "eval_indices": eval_indices,
        "native_episode_order": train_indices + eval_indices,
        "total_episodes": 200,
        "train_episodes": 180,
        "eval_episodes": 20,
        "original_episodes": 50,
        "rendered_episodes": 150,
        "source_unchanged": True,
        "original_video_checksums": verified,
        "original_numeric_values_bit_identical": True,
        "normalization": "training-only statistics in all/meta/stats.json",
        "split_media_policy": "Whole unchanged MP4 files; episode metadata selects allowed intervals",
        "test": "Separate frozen rollout suite; no test samples in training/eval",
    }
    atomic_json(output / "export.json", report)
    shutil.copy2(
        Path(__file__).parents[2] / "docs/visual-dataset-handoff.md",
        output / "README.md",
    )
    print("COMPLETE PRESERVED ORIGINALS + 150 RANDOMIZED", output, flush=True)
