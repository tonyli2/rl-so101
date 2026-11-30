"""Render lossless RGB samples for the v2-style, absolute-action BC recipe."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
from learning.residual_task import sha256  # noqa: E402
from learning.student_camera_refit import CALIBRATION, refit_wrist  # noqa: E402
from learning.student_policy import StudentActor  # noqa: E402
from learning.student_recovery import leading_motion_mask  # noqa: E402
from prepare_student_recovery import (  # noqa: E402
    archived_human_episode,
    render_episode,
    teacher_episodes,
)
from recording.schema import CAMERAS, JOINTS  # noqa: E402
from train_student_bc import ActorExamples  # noqa: E402


def actuator_normalizers(model):
    controls = model.actuator_ctrlrange[[model.actuator(joint).id for joint in JOINTS]]
    limits = np.rad2deg(controls)
    limits[-1] = [0, 100]
    scale = {
        "mean": limits.mean(axis=1).tolist(),
        "std": (np.ptp(limits, axis=1) / 2).tolist(),
    }
    return {"observation.state": scale, "action": scale}


def prepare(bundle, teacher_root, attempts, output, *, limit=None, wrist_refit=False):
    if output.exists():
        raise FileExistsError(output)
    human_manifest = bundle / "export.json"
    teacher_manifest = teacher_root / "export.json"
    human_export = json.loads(human_manifest.read_text())
    teacher_export = json.loads(teacher_manifest.read_text())
    originals = {
        split: sorted(
            (
                r
                for r in human_export["rows"]
                if r["split"] == split and r["variant"] == 0
            ),
            key=lambda r: r["episode_index"],
        )
        for split in ("train", "eval")
    }
    train_families = {r["source_episode_uuid"] for r in originals["train"]}
    val_families = {r["source_episode_uuid"] for r in originals["eval"]}
    if (
        len(train_families) != 45
        or len(val_families) != 5
        or train_families & val_families
    ):
        raise ValueError(
            "Expected the original split of 45 human train and 5 validation trajectories"
        )
    human_training = originals["train"][:limit]
    if wrist_refit:
        families = {row["source_episode_uuid"] for row in human_training}
        variants = {family: set() for family in families}
        human_training = sorted(
            (row for row in human_export["rows"] if row["source_episode_uuid"] in families),
            key=lambda row: (row["source_episode_uuid"], row["variant"]),
        )
        for row in human_training:
            family, variant = row["source_episode_uuid"], row["variant"]
            if row["split"] != "train" or variant in variants[family]:
                raise ValueError(f"Split or appearance variant mismatch in {family}")
            variants[family].add(variant)
        if any(value != {0, 1, 2, 3} for value in variants.values()):
            raise ValueError("Expected four appearances per human training trajectory")
        recovery_variant = {
            family: i % 4 for i, family in enumerate(sorted(families))
        }
        calibration = json.loads(CALIBRATION.read_text())
    else:
        recovery_variant = {
            row["source_episode_uuid"]: 0 for row in human_training
        }
        calibration = None
    human_validation = originals["eval"][:limit]
    columns = ("episode_index", "frame_index", "observation.state", "action")
    human_rows = ActorExamples(
        bundle / "all",
        [r["episode_index"] for r in (*human_training, *human_validation)],
    ).columns(*columns)
    teacher_rows = ActorExamples(teacher_root / "actor").columns(*columns)
    groups = (
        (
            "human",
            human_rows,
            (
                (
                    archived_human_episode(bundle, r, human_rows),
                    3 if r["variant"] == recovery_variant[r["source_episode_uuid"]] else 0,
                )
                for r in human_training
            ),
        ),
        (
            "ACT",
            teacher_rows,
            (
                (episode, 3)
                for episode in teacher_episodes(
                    teacher_export,
                    attempts,
                    teacher_rows,
                    train_families,
                    limit,
                    nominal=not wrist_refit,
                )
            ),
        ),
        (
            "validation",
            human_rows,
            (
                (archived_human_episode(bundle, r, human_rows), 0)
                for r in human_validation
            ),
        ),
    )
    camera_size = StudentActor.keypoint_image_size
    rng = np.random.default_rng(0)
    codec = pa.Codec("zstd", compression_level=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    offsets, joints, actions, validation = [0], [], [], []
    normalizers, counts = None, {}
    wrist_pose = None
    with TemporaryDirectory(prefix=".bc-v2-", dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        stage.mkdir()
        with (stage / "rgb.zstd").open("wb", buffering=1024 * 1024) as stream:
            for group, rows, episodes in groups:
                holdout = group == "validation"
                keep = leading_motion_mask(rows)
                phase_counts = Counter()
                episodes_done = 0
                for (name, model, states, indices, cameras, profile), copies in episodes:
                    if calibration is not None:
                        refit_wrist(model, calibration)
                        camera = model.camera("wrist_cam")
                        pose = {"pos": camera.pos.tolist(), "quat": camera.quat.tolist()}
                        if wrist_pose is None:
                            wrist_pose = pose
                        elif pose != wrist_pose:
                            raise ValueError(f"Wrist camera pose differs in {name}")
                    stats = actuator_normalizers(model)
                    if normalizers is None:
                        normalizers = stats
                    if normalizers != stats:
                        raise ValueError(f"Actuator units changed in {name}")
                    for row, measured, pixels, _, phase in render_episode(
                        name,
                        model,
                        states,
                        rows,
                        indices,
                        keep,
                        cameras,
                        profile,
                        None,
                        copies,
                        np.deg2rad(2.5),
                        rng,
                        camera_size=camera_size,
                        include_clean=True,
                    ):
                        rgb = (
                            np.stack([pixels[key] for key in CAMERAS])
                            .transpose(0, 3, 1, 2)
                            .copy()
                        )
                        if (
                            rgb.shape != (len(CAMERAS), 3, *camera_size)
                            or rgb.dtype != np.uint8
                        ):
                            raise ValueError(f"Invalid RGB sample in {name}")
                        absolute = rows["action"][row]
                        scale = normalizers["action"]
                        if (
                            np.abs(
                                (absolute - np.asarray(scale["mean"])) / scale["std"]
                            )
                            > 1.00001
                        ).any():
                            raise ValueError(
                                f"Absolute target outside actuator bounds in {name}"
                            )
                        packed = codec.compress(memoryview(rgb).cast("B"))
                        offsets.append(offsets[-1] + stream.write(packed))
                        joints.append(measured)
                        actions.append(absolute)
                        validation.append(holdout)
                        phase_counts[phase] += 1
                    episodes_done += 1
                    print(
                        f"{group} episode {episodes_done}: {sum(phase_counts.values())} RGB samples",
                        flush=True,
                    )
                if not phase_counts["clean"] or (
                    not holdout and not phase_counts["finger_contact"]
                ):
                    raise ValueError(f"Incomplete RGB corpus for {group}")
                counts[group] = {
                    "episodes": episodes_done,
                    "frames": dict(phase_counts),
                }
        np.savez(
            stage / "rows.npz",
            offsets=offsets,
            joints=joints,
            actions=actions,
            validation=validation,
        )
        manifest = {
            "format": "student-bc-v2-rgb-v1",
            "image_size": camera_size,
            "human_export_sha256": sha256(human_manifest),
            "teacher_export_sha256": sha256(teacher_manifest),
            "normalization": normalizers,
            "counts": counts,
            "limit_per_source": limit,
            "pose_perturbation": "three 2.5-degree Gaussian perturbations attempted per non-idle training frame; contact preserved, invalid poses filtered",
        }
        if wrist_refit:
            manifest["wrist_camera_refit"] = {
                "calibration_sha256": sha256(CALIBRATION),
                **wrist_pose,
            }
            manifest["appearance"] = {
                "human_train": "four clean appearances per source; perturb one balanced appearance",
                "human_validation": "nominal, original held-out sources",
                "ACT": "archived collection appearances",
            }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    print(f"Saved {len(actions)} lossless RGB samples at {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "teacher-root", "attempts", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--wrist-refit", action="store_true")
    parser.add_argument(
        "--limit-per-source",
        type=int,
        help="Use a small subset for integration checks.",
    )
    args = parser.parse_args()
    if args.limit_per_source is not None and args.limit_per_source < 1:
        parser.error("--limit-per-source must be positive")
    prepare(
        args.bundle,
        args.teacher_root,
        args.attempts,
        args.output,
        limit=args.limit_per_source,
        wrist_refit=args.wrist_refit,
    )


if __name__ == "__main__":
    main()
