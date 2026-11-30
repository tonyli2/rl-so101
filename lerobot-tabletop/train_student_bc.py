"""Pretrain the one-tick student actor on human and optional ACT data."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from itertools import chain, groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from learning.student_policy import StudentActor
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.utils import shift_timestamps
from lerobot.datasets.video_utils import decode_video_frames_pyav
from lerobot.utils.random_utils import seeded_context
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler


class ActorExamples(Dataset):
    def __init__(self, root, episodes=None):
        self.native = LeRobotDataset(
            f"local/{root.name}",
            root=root,
            episodes=episodes,
            video_backend="pyav",
            return_uint8=True,
        )

    def __len__(self):
        return len(self.native)

    def columns(self, *names):
        return self.native.select_columns(list(names)).with_format("numpy")[:]

    def __getitem__(self, index):
        row = self.native[index]
        observation = {
            key: row[key] for key in (*StudentActor.camera_keys, "observation.state")
        }
        return observation, row["action"]

    def __getitems__(self, indices):
        if not indices or indices != list(range(indices[0], indices[0] + len(indices))):
            return [self[index] for index in indices]
        # One seek and decode per camera and episode for contiguous cache batches.
        names = ("episode_index", "timestamp", "observation.state", "action")
        rows = self.native.select_columns(list(names))[indices]
        result = []
        for episode, group in groupby(
            range(len(indices)), key=lambda i: int(rows["episode_index"][i])
        ):
            positions = list(group)
            item = self.native.meta.episodes[episode]
            timestamps = [float(rows["timestamp"][i]) for i in positions]
            frames = {
                key: decode_video_frames_pyav(
                    self.native.root
                    / self.native.meta.get_video_file_path(episode, key),
                    shift_timestamps(timestamps, item[f"videos/{key}/from_timestamp"]),
                    self.native.tolerance_s,
                    return_uint8=True,
                )
                for key in StudentActor.camera_keys
            }
            for j, i in enumerate(positions):
                observation = {key: video[j] for key, video in frames.items()}
                observation["observation.state"] = rows["observation.state"][i]
                result.append((observation, rows["action"][i]))
        return result


class CachedActorExamples(Dataset):
    def __init__(self, feature_file, joints, actions):
        self.feature_file = feature_file
        self.features = None
        self.joints = joints
        self.actions = actions

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, index):
        if self.features is None:
            self.features = np.load(self.feature_file, mmap_mode="r")
        features = torch.from_numpy(self.features[index].copy())
        if features.dtype == torch.uint16:
            features = features.view(torch.bfloat16)
        return {
            "features": features,
            "observation.state": self.joints[index],
        }, self.actions[index]


class PackedActorExamples(Dataset):
    """Losslessly packed BF16 features with one byte range per example."""

    def __init__(self, features, offsets, shape, joints, actions):
        self.features = features
        self.offsets = offsets
        self.shape = shape
        self.frame_bytes = int(np.prod(shape)) * np.dtype(np.uint16).itemsize
        self.joints = joints
        self.actions = actions
        self.codec = pa.Codec("zstd")

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, index):
        start, end = self.offsets[index : index + 2]
        raw = self.codec.decompress(self.features[start:end], self.frame_bytes)
        features = torch.from_numpy(
            np.frombuffer(raw, dtype=np.uint16).reshape(self.shape).copy()
        ).view(torch.bfloat16)
        return {
            "features": features,
            "observation.state": self.joints[index],
        }, self.actions[index]


def load_packed_actor_examples(samples, directory):
    raw_file = directory / "frozen-features.npy"
    source = np.load(raw_file, mmap_mode="r")
    if source.dtype != np.uint16 or len(source) != len(samples):
        raise ValueError("Saved BF16 feature cache does not cover the training samples")
    feature_file = directory / "frozen-features.zstd"
    offset_file = directory / "offsets.npy"
    if not (feature_file.exists() and offset_file.exists()):
        codec = pa.Codec("zstd", compression_level=1)
        offsets = np.zeros(len(source) + 1, dtype=np.int64)
        temporary = feature_file.with_suffix(".tmp")
        started = time.monotonic()
        with temporary.open("wb", buffering=16 * 1024**2) as handle:
            for index, frame in enumerate(source):
                buffer = memoryview(frame).cast("B")
                packed = codec.compress(buffer)
                offsets[index + 1] = offsets[index] + handle.write(packed)
                if index % 10000 == 0:
                    assert codec.decompress(packed, frame.nbytes) == pa.py_buffer(
                        buffer
                    )
                    if index:
                        print(
                            f"Packed {index}/{len(source)} training frames", flush=True
                        )
        temporary.replace(feature_file)
        temporary = offset_file.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.save(handle, offsets)
        temporary.replace(offset_file)
        print(
            f"Packed {len(source)} frozen training frames to {offsets[-1] / 1e9:.2f} GB "
            f"in {time.monotonic() - started:.1f}s",
            flush=True,
        )
    offsets = np.load(offset_file)
    if (
        offsets.shape != (len(samples) + 1,)
        or offsets[0] != 0
        or offsets[-1] != feature_file.stat().st_size
        or (np.diff(offsets) <= 0).any()
    ):
        raise ValueError("Packed feature index does not match the training cache")
    sources = samples.datasets if isinstance(samples, ConcatDataset) else [samples]
    columns = ("observation.state", "action")
    rows = [dataset.columns(*columns) for dataset in sources]
    joints, actions = (
        torch.from_numpy(np.concatenate([table[key] for table in rows])).float()
        for key in columns
    )
    if joints.shape != (len(samples), 6) or actions.shape != (len(samples), 6):
        raise ValueError(
            "Packed features require one six-joint observation and action per row"
        )
    # File-backed pages were evicted under local I/O pressure. Keep one private
    # copy of the compressed data in the trainer to avoid random disk faults.
    packed = PackedActorExamples(
        feature_file.read_bytes(), offsets, source.shape[1:], joints, actions
    )
    for index in (0, len(source) // 2, len(source) - 1):
        obs, _ = packed[index]
        np.testing.assert_array_equal(
            obs["features"].view(torch.uint16).numpy(), source[index]
        )
    del source
    if hasattr(os, "posix_fadvise"):
        with raw_file.open("rb") as handle:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        with feature_file.open("rb") as handle:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    print(
        f"Verified {len(packed.features) / 1e9:.2f} GB of packed features in memory",
        flush=True,
    )
    return packed


def add_recovery_examples(clean, human, teacher, bundle, teacher_root, directory):
    from learning.student_recovery import label_fingerprint, leading_motion_mask

    meta = json.loads((directory / "manifest.json").read_text())
    feature_file = directory / "features.zstd"
    if (
        meta["version"] != 1
        or meta["human_export_sha256"]
        != hashlib.sha256((bundle / "export.json").read_bytes()).hexdigest()
        or meta["teacher_export_sha256"]
        != hashlib.sha256((teacher_root / "export.json").read_bytes()).hexdigest()
        or meta["clean_label_sha256"] != label_fingerprint(clean.joints, clean.actions)
        or tuple(meta["feature_shape"]) != clean.shape
    ):
        raise ValueError("Recovery features do not match this clean training dataset")
    with np.load(directory / "rows.npz", allow_pickle=False) as rows:
        indices, offsets, joints = rows["clean_row"], rows["offsets"], rows["joints"]
    count = len(indices)
    if (
        count != meta["frames"]
        or indices.shape != (count,)
        or not np.issubdtype(indices.dtype, np.integer)
        or (indices < 0).any()
        or (indices >= len(clean)).any()
        or joints.shape != (count, 6)
        or not np.isfinite(joints).all()
        or offsets.shape != (count + 1,)
        or offsets[0] != 0
        or offsets[-1] != feature_file.stat().st_size
        or (np.diff(offsets) <= 0).any()
    ):
        raise ValueError("Recovery feature index is incomplete or invalid")
    keep = np.concatenate(
        [
            leading_motion_mask(
                dataset.columns("episode_index", "observation.state", "action")
            )
            for dataset in (human, teacher)
        ]
    )
    if not keep[indices].all():
        raise ValueError("Recovery cache includes leading idle frames")
    recovery = PackedActorExamples(
        feature_file.read_bytes(),
        offsets,
        clean.shape,
        torch.from_numpy(joints).float(),
        clean.actions[indices],
    )
    # Preserve the 50/50 human/ACT mix while reserving 25% for recovery examples.
    weights = np.zeros(len(clean) + count, dtype=np.float64)
    for from_human in (True, False):
        clean_group = ((np.arange(len(clean)) < len(human)) == from_human) & keep
        recovery_group = (indices < len(human)) == from_human
        if not clean_group.any() or not recovery_group.any():
            raise ValueError("Both sources need clean and recovery training examples")
        weights[: len(clean)][clean_group] = 0.375 / clean_group.sum()
        weights[len(clean) :][recovery_group] = 0.125 / recovery_group.sum()
    print(
        f"Training on {keep.sum()} clean frames and {count} recovery frames", flush=True
    )
    return ConcatDataset([clean, recovery]), weights, int(keep.sum()), meta


def cache_actor_examples(actor, samples, directory, device, workers):
    cuda = device == "cuda"
    file = directory / "frozen-features.npy"
    joints = torch.empty((len(samples), 6))
    actions = torch.empty_like(joints)
    sources = samples.datasets if isinstance(samples, ConcatDataset) else [samples]
    loaders = (
        DataLoader(
            source,
            batch_size=24,
            num_workers=workers,
            pin_memory=cuda,
            **({"multiprocessing_context": "spawn", "timeout": 180} if workers else {}),
        )
        for source in sources
    )
    store = None
    offset = 0
    started = time.monotonic()
    with torch.inference_mode():
        for obs, labels in chain.from_iterable(loaders):
            cameras = {
                key: obs[key].to(device, non_blocking=cuda) for key in actor.camera_keys
            }
            with torch.autocast(device, dtype=torch.bfloat16, enabled=cuda):
                encoded = torch.stack(actor.encode_images(cameras), dim=1).cpu()
            packed = encoded.view(torch.uint16) if cuda else encoded
            array = packed.numpy()
            if store is None:
                store = np.lib.format.open_memmap(
                    file,
                    mode="w+",
                    dtype=array.dtype,
                    shape=(len(samples), *array.shape[1:]),
                )
            end = offset + len(labels)
            store[offset:end] = array
            joints[offset:end] = obs["observation.state"]
            actions[offset:end] = labels
            if offset // 5000 != end // 5000:
                print(f"Cached {end}/{len(samples)} training frames", flush=True)
            offset = end
    if offset != len(samples):
        raise ValueError("Incomplete frozen feature cache")
    store.flush()
    print(
        f"Cached {offset} frozen training frames in {time.monotonic() - started:.1f}s",
        flush=True,
    )
    return CachedActorExamples(file, joints, actions)


def train(
    bundle,
    output,
    steps,
    *,
    batch_size,
    workers,
    device,
    pretrained,
    initialize_from=None,
    teacher_root=None,
    save_steps=None,
    cache_features=False,
    prepared_features=None,
    rollout_suite=None,
    recovery_features=None,
):
    restored_optimizer = False
    inline_rollout = None
    manifest = json.loads((bundle / "export.json").read_text())
    train_ids, val_ids = manifest["train_indices"], manifest["eval_indices"]
    train_families = {
        row["source_episode_uuid"]
        for row in manifest["rows"]
        if row["split"] == "train"
    }
    val_families = {
        row["source_episode_uuid"] for row in manifest["rows"] if row["split"] == "eval"
    }
    assert manifest["handoff_check"]["native_act_grouped_split_verified"]
    assert (len(train_ids), len(val_ids), len(train_families), len(val_families)) == (
        180,
        20,
        45,
        5,
    )
    assert not train_families & val_families and not set(train_ids) & set(val_ids)
    human = ActorExamples(bundle / "all", train_ids)
    val_data = ActorExamples(bundle / "all", val_ids)
    assert human.native.episodes == train_ids and val_data.native.episodes == val_ids
    train_data, sampler, teacher = human, None, None
    if teacher_root is not None:
        teacher_export = json.loads((teacher_root / "export.json").read_text())
        teacher = ActorExamples(teacher_root / "actor")
        if (len(teacher), teacher.native.num_episodes) != (
            teacher_export["actor_frames"],
            teacher_export["actor_episodes"],
        ):
            raise ValueError("Teacher data differs from the checked export")
        for key in (*StudentActor.camera_keys, "observation.state", "action"):
            if (
                teacher.native.features[key]["shape"]
                != human.native.features[key]["shape"]
            ):
                raise ValueError(f"Teacher and human feature shapes differ for {key}")
        if teacher.native.fps != human.native.fps:
            raise ValueError("Teacher and human control rates differ")
        train_data = ConcatDataset([human, teacher])
    if recovery_features is not None and (teacher is None or prepared_features is None):
        raise ValueError(
            "Recovery training requires prepared features and the ACT export"
        )
    stats = json.loads((bundle / "all/meta/stats.json").read_text())
    normalizers = {k: stats[k] for k in ("action", "observation.state")}
    start_step = 0
    if initialize_from is not None:
        start_step = int(initialize_from.stem.removeprefix("actor-"))
        if not 0 < start_step < steps:
            raise ValueError("Total steps must exceed the warm-start checkpoint step")
        saved_stats = json.loads(
            (initialize_from.parent / "normalization.json").read_text()
        )
        if saved_stats != normalizers:
            raise ValueError(
                "Warm-start checkpoint uses different normalization statistics"
            )
    seed = 1000 + start_step
    if save_steps is not None and any(
        not start_step < step <= steps for step in save_steps
    ):
        raise ValueError("Save steps must be within the active training interval")
    if rollout_suite is not None and (save_steps is None or not rollout_suite.is_dir()):
        raise ValueError(
            "Rollout evaluation requires an existing suite and explicit checkpoint steps"
        )
    if prepared_features is not None:
        previous = json.loads((prepared_features / "config.json").read_text())
        if (
            cache_features
            or workers != 0
            or teacher is None
            or not pretrained
            or device != "cuda"
            or not previous["frozen_training_features"]
            or not previous["pretrained"]
            or previous["start_step"] != 0
            or previous["seed"] != 1000
            or previous["dataset"] != str(bundle)
            or previous["train_frames"] != len(train_data)
            or previous["teacher"]["export"] != teacher_export
            or previous["camera_keys"] != list(StudentActor.camera_keys)
            or previous["image_size"] != list(StudentActor.image_size)
            or json.loads((prepared_features / "normalization.json").read_text())
            != normalizers
        ):
            raise ValueError(
                "Prepared features require the original dataset, frozen ImageNet encoder, and --workers 0"
            )
        if rollout_suite is not None:
            # Share the current model and Torch runtime so a second interpreter
            # does not force the in-memory feature cache onto swap.
            from evaluate_student import evaluate as inline_rollout
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    cuda = device == "cuda"
    if cuda:
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    actor = StudentActor(
        stats,
        pretrained=pretrained
        and (initialize_from is None or prepared_features is not None),
    )
    if initialize_from is not None:
        checkpoint_state = torch.load(
            initialize_from, map_location="cpu", weights_only=True
        )
        if prepared_features is not None and any(
            not torch.equal(checkpoint_state[key], value)
            for key, value in actor.encoder.state_dict(prefix="encoder.").items()
        ):
            raise ValueError(
                "The checkpoint encoder differs from the cached ImageNet encoder"
            )
        actor.load_state_dict(checkpoint_state)
    actor.to(device)
    optimizer = torch.optim.AdamW(
        (p for p in actor.parameters() if p.requires_grad), lr=3e-4
    )
    if teacher is not None:
        # Equal source probability keeps the smaller teacher export visible.
        weights = torch.cat(
            (
                torch.full((len(human),), 1 / len(human)),
                torch.full((len(teacher),), 1 / len(teacher)),
            )
        )
        sampler = WeightedRandomSampler(
            weights, len(train_data), generator=torch.Generator().manual_seed(seed)
        )
        if initialize_from is not None:
            optimizer_state = initialize_from.with_name(
                f"optimizer-{start_step:06d}.pt"
            )
            if not optimizer_state.is_file():
                optimizer_state = initialize_from.with_name("final-optimizer.pt")
            if optimizer_state.is_file():
                saved = torch.load(
                    optimizer_state, map_location="cpu", weights_only=True
                )
                if (
                    saved["step"] != start_step
                    or saved["actor_sha256"]
                    != hashlib.sha256(initialize_from.read_bytes()).hexdigest()
                ):
                    raise ValueError(
                        "Saved optimizer does not belong to the actor checkpoint"
                    )
                optimizer.load_state_dict(saved["optimizer"])
                restored_optimizer = True
            elif prepared_features is not None:
                raise FileNotFoundError(
                    "Prepared continuation requires matching AdamW state"
                )
    output.mkdir(parents=True, exist_ok=False)
    feature_staging = (
        TemporaryDirectory(dir=output, prefix=".actor-features-")
        if cache_features
        else None
    )
    if prepared_features is not None:
        training_samples = load_packed_actor_examples(train_data, prepared_features)
    elif feature_staging is not None:
        training_samples = cache_actor_examples(
            actor, train_data, Path(feature_staging.name), device, workers
        )
    else:
        training_samples = train_data
    train_frame_count = len(train_data)
    if recovery_features is not None:
        training_samples, weights, clean_count, recovery = add_recovery_examples(
            training_samples,
            human,
            teacher,
            bundle,
            teacher_root,
            recovery_features,
        )
        train_frame_count = clean_count + recovery["frames"]
        sampler = WeightedRandomSampler(
            weights, train_frame_count, generator=torch.Generator().manual_seed(seed)
        )
    loader = DataLoader(
        training_samples,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=cuda,
        drop_last=True,
        persistent_workers=workers > 0,
        **(
            {"multiprocessing_context": "spawn", "prefetch_factor": 2}
            if workers
            else {}
        ),
    )
    val_indices = (
        torch.linspace(0, len(val_data) - 1, steps=min(512, len(val_data)))
        .long()
        .tolist()
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(val_data, val_indices),
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=cuda,
        persistent_workers=workers > 0,
        **({"multiprocessing_context": "spawn"} if workers else {}),
    )
    config = {
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "start_step": start_step,
        "dataset": str(bundle),
        "train_episodes": len(train_ids),
        "validation_episodes": len(val_ids),
        "train_frames": train_frame_count,
        "backbone": "ImageNet ResNet18 through layer3",
        "pretrained": pretrained,
        "camera_keys": StudentActor.camera_keys,
        "image_size": StudentActor.image_size,
        "action": "absolute applied joint target",
        "hz": 30,
        "frozen_training_features": cache_features or prepared_features is not None,
    }
    if prepared_features is not None:
        config["feature_storage"] = "lossless zstd in process memory"
    if recovery_features is not None:
        config["recovery"] = {
            "path": str(recovery_features),
            "trimmed_idle_frames": len(train_data) - clean_count,
            "sampling_probability": 0.25,
            "export": recovery,
        }
    if teacher is not None:
        config["train_episodes"] += teacher.native.num_episodes
        config["teacher"] = {
            "export": teacher_export,
            "sampling_probability": 0.5,
        }
    if save_steps is not None:
        config["save_steps"] = sorted(set(save_steps) | {steps})
    if rollout_suite is not None:
        config["rollout_suite"] = str(rollout_suite.resolve())
        config["rollout_execution"] = (
            "in process" if inline_rollout is not None else "subprocess"
        )
    if initialize_from is not None:
        optimizer_label = "restored AdamW" if restored_optimizer else "fresh AdamW"
        with initialize_from.open("rb") as stream:
            config["warm_start"] = {
                "checkpoint": str(initialize_from),
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                "optimizer": optimizer_label,
            }
        print(
            f"Loaded {initialize_from} at update {start_step} with {optimizer_label}",
            flush=True,
        )
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "normalization.json").write_text(json.dumps(normalizers, indent=2) + "\n")
    iterator = iter(loader)
    window_start = started = time.monotonic()
    window_loss = 0.0
    window_steps = 0

    def loss_for(batch):
        observation, action = batch
        observation = {
            key: value.to(device, non_blocking=cuda)
            for key, value in observation.items()
        }
        action = action.to(device, non_blocking=cuda)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=cuda):
            if "features" in observation:
                views = observation["features"].unbind(dim=1)
                prediction = actor.forward_features(
                    tuple(view.contiguous() for view in views),
                    observation["observation.state"],
                )
            else:
                prediction = actor(observation)
        label = (action - actor.action_mean) / actor.action_std
        return F.mse_loss(prediction, label)

    for step in range(start_step + 1, steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(batch)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite actor loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        optimizer.step()
        window_loss += loss.item()
        window_steps += 1
        if step % 100 == 0 or step == steps:
            now = time.monotonic()
            metrics = {
                "step": step,
                "train_loss": window_loss / window_steps,
                "updates_per_second": window_steps / (now - window_start),
                "elapsed_seconds": now - started,
            }
            with (output / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
            window_start, window_loss, window_steps = now, 0.0, 0
        save = step % 2000 == 0 if save_steps is None else step in save_steps
        if save or step == steps:
            actor.eval()
            with torch.inference_mode():
                val_loss = sum(loss_for(batch).item() for batch in val_loader) / len(
                    val_loader
                )
            checkpoint = output / f"actor-{step:06d}.pt"
            torch.save(actor.state_dict(), checkpoint)
            if teacher is not None:
                torch.save(
                    {
                        "step": step,
                        "actor_sha256": hashlib.sha256(
                            checkpoint.read_bytes()
                        ).hexdigest(),
                        "optimizer": optimizer.state_dict(),
                    },
                    output
                    / (
                        "final-optimizer.pt"
                        if step == steps
                        else f"optimizer-{step:06d}.pt"
                    ),
                )
            with (output / "validation.jsonl").open("a") as log:
                log.write(json.dumps({"step": step, "imitation_mse": val_loss}) + "\n")
            print(f"SAVED actor-{step:06d}.pt val_mse={val_loss:.6f}", flush=True)
            if rollout_suite is not None:
                torch.cuda.empty_cache()
                rollout_output = output / f"validation-{step:06d}"
                with (output / f"validation-{step:06d}.log").open("w") as rollout_log:
                    if inline_rollout is None:
                        subprocess.run(
                            [
                                sys.executable,
                                "-u",
                                str(Path(__file__).with_name("evaluate_student.py")),
                                "--checkpoint",
                                str(checkpoint),
                                "--suite",
                                str(rollout_suite),
                                "--output",
                                str(rollout_output),
                            ],
                            check=True,
                            stdout=rollout_log,
                            stderr=subprocess.STDOUT,
                        )
                    else:
                        with (
                            redirect_stdout(rollout_log),
                            redirect_stderr(rollout_log),
                            seeded_context(1000),
                        ):
                            inline_rollout(
                                checkpoint, rollout_suite, rollout_output, actor=actor
                            )
                report = json.loads((rollout_output / "summary.json").read_text())
                print(json.dumps({"rollout_step": step, **report}), flush=True)
            actor.train()
            window_start = time.monotonic()
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, help="Exact optimizer budget.")
    parser.add_argument(
        "--epochs", type=int, help="Shuffled passes over the BC-v2 corpus (default 40)."
    )
    parser.add_argument(
        "--bc-v2-data", type=Path, help="RGB corpus from prepare_student_bc.py pack."
    )
    parser.add_argument(
        "--initialize-from",
        type=Path,
        help="Actor weights to warm-start. --steps remains the total update count.",
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--teacher-root", type=Path)
    parser.add_argument("--save-steps", type=int, nargs="+")
    parser.add_argument(
        "--relative-selection",
        type=Path,
        help="Train BC-v2 on relative action labels using prepare_student_bc.py select-relative metadata.",
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        help="Stop BC-v2 at this update while keeping the original optimizer schedule.",
    )
    parser.add_argument("--cache-features", action="store_true")
    parser.add_argument("--prepared-features", type=Path)
    parser.add_argument(
        "--recovery-features",
        type=Path,
        help="Add perturbed poses and trim leading idle frames from the clean training samples.",
    )
    parser.add_argument("--rollout-suite", type=Path)
    parser.add_argument("--resume", action="store_true", help="Resume BC-v2 training.")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.bc_v2_data is not None:
        if args.teacher_root is None:
            parser.error("BC-v2 requires --teacher-root for dataset verification")
        if (
            args.initialize_from is not None
            or args.cache_features
            or args.prepared_features
            or args.recovery_features
            or args.workers not in (None, 0)
        ):
            parser.error(
                "BC-v2 uses a fresh keypoint head and the packed RGB corpus in one process"
            )
        if args.steps is not None and args.epochs is not None:
            parser.error("Choose --steps or --epochs")
        from learning.student_bc_v2 import train as train_v2

        train_v2(
            args.bundle,
            args.teacher_root,
            args.bc_v2_data,
            args.output,
            epochs=(40 if args.epochs is None else args.epochs)
            if args.steps is None
            else None,
            steps=args.steps,
            save_steps=args.save_steps,
            stop_after=args.stop_after,
            relative_selection=args.relative_selection,
            resume=args.resume,
            batch_size=256 if args.batch_size is None else args.batch_size,
            device=args.device,
            rollout_suite=args.rollout_suite,
        )
        return
    if (
        args.epochs is not None
        or args.resume
        or args.stop_after is not None
        or args.relative_selection
    ):
        parser.error(
            "--epochs, --resume, --stop-after and --relative-selection require --bc-v2-data"
        )
    train(
        args.bundle,
        args.output,
        10_000 if args.steps is None else args.steps,
        batch_size=12 if args.batch_size is None else args.batch_size,
        workers=4 if args.workers is None else args.workers,
        device=args.device,
        pretrained=True,
        initialize_from=args.initialize_from,
        teacher_root=args.teacher_root,
        save_steps=args.save_steps,
        cache_features=args.cache_features,
        prepared_features=args.prepared_features,
        rollout_suite=args.rollout_suite,
        recovery_features=args.recovery_features,
    )


if __name__ == "__main__":
    main()
