"""Build packed student images and measured-relative BC labels from archived rollouts."""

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
import pyarrow as pa  # noqa: E402
from learning.refit_camera_dataset import WRIST_CALIBRATION, refit_wrist  # noqa: E402
from learning.student_policy import StudentActor  # noqa: E402
from learning.student_recovery import (  # noqa: E402
    archived_human_episode,
    leading_motion_mask,
    render_episode,
    teacher_episodes,
)
from recording.archive import STATE_MASK, sha256_file  # noqa: E402
from recording.schema import CAMERAS, JOINTS  # noqa: E402
from recording.self_collision import RecordingCollisionChecker  # noqa: E402
from train_student_bc import ActorExamples  # noqa: E402

LABEL_COLUMNS = ("episode_index", "frame_index", "observation.state", "action")


def actuator_normalizers(model):
    controls = model.actuator_ctrlrange[[model.actuator(joint).id for joint in JOINTS]]
    limits = np.rad2deg(controls)
    limits[-1] = [0, 100]
    scale = {
        "mean": limits.mean(axis=1).tolist(),
        "std": (np.ptp(limits, axis=1) / 2).tolist(),
    }
    return {"observation.state": scale, "action": scale}


def pack_rgb(bundle, teacher_root, attempts, output, *, limit=None, wrist_refit=False):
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
            (
                row
                for row in human_export["rows"]
                if row["source_episode_uuid"] in families
            ),
            key=lambda row: (row["source_episode_uuid"], row["variant"]),
        )
        for row in human_training:
            family, variant = row["source_episode_uuid"], row["variant"]
            if row["split"] != "train" or variant in variants[family]:
                raise ValueError(f"Split or appearance variant mismatch in {family}")
            variants[family].add(variant)
        if any(value != {0, 1, 2, 3} for value in variants.values()):
            raise ValueError("Expected four appearances per human training trajectory")
        recovery_variant = {family: i % 4 for i, family in enumerate(sorted(families))}
        calibration = json.loads(WRIST_CALIBRATION.read_text())
    else:
        recovery_variant = {row["source_episode_uuid"]: 0 for row in human_training}
        calibration = None
    human_validation = originals["eval"][:limit]
    human_rows = ActorExamples(
        bundle / "all",
        [r["episode_index"] for r in (*human_training, *human_validation)],
    ).columns(*LABEL_COLUMNS)
    teacher_rows = ActorExamples(teacher_root / "actor").columns(*LABEL_COLUMNS)
    groups = (
        (
            "human",
            human_rows,
            (
                (
                    archived_human_episode(bundle, r, human_rows),
                    3
                    if r["variant"] == recovery_variant[r["source_episode_uuid"]]
                    else 0,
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
                for (
                    name,
                    model,
                    states,
                    indices,
                    cameras,
                    profile,
                ), copies in episodes:
                    if calibration is not None:
                        refit_wrist(model, calibration)
                        camera = model.camera("wrist_cam")
                        pose = {
                            "pos": camera.pos.tolist(),
                            "quat": camera.quat.tolist(),
                        }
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
            "human_export_sha256": sha256_file(human_manifest),
            "teacher_export_sha256": sha256_file(teacher_manifest),
            "normalization": normalizers,
            "counts": counts,
            "limit_per_source": limit,
            "pose_perturbation": "three 2.5-degree Gaussian perturbations attempted per non-idle training frame; contact preserved, invalid poses filtered",
        }
        if wrist_refit:
            manifest["wrist_camera_refit"] = {
                "calibration_sha256": sha256_file(WRIST_CALIBRATION),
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


def idle_frames(model, states, measured, actions, eligible):
    """Thin sustained quiet intervals while preserving active manipulation."""
    count = len(actions)
    if len(states) != count + 1:
        raise ValueError("Expected one state before every action and a final state")
    data = mujoco.MjData(model)
    site = model.site("gripperframe").id
    cube = model.body("red_cube").id
    bin_body = model.body("box").id
    robot_bodies = RecordingCollisionChecker(model).robot_bodies
    ee, cube_positions, bin_positions, contact = [], [], [], []
    for state in states:
        mujoco.mj_setState(model, data, state, STATE_MASK)
        mujoco.mj_fwdPosition(model, data)
        ee.append(data.site_xpos[site].copy())
        cube_positions.append(data.xpos[cube].copy())
        bin_positions.append(data.xpos[bin_body].copy())
        contact.append(
            any(
                (a == cube and b in robot_bodies) or (b == cube and a in robot_bodies)
                for a, b in (model.geom_bodyid[item.geom] for item in data.contact)
            )
        )
    ee, cube_positions, bin_positions = map(
        np.asarray, (ee, cube_positions, bin_positions)
    )
    ee_displacement = np.linalg.norm(np.diff(ee, axis=0), axis=1)
    cube_distance = np.linalg.norm(ee[:-1] - cube_positions[:-1], axis=1)
    cube_step = np.linalg.norm(np.diff(cube_positions, axis=0), axis=1)
    bin_distance = np.linalg.norm(ee[:-1, :2] - bin_positions[:-1, :2], axis=1)
    grip_step = np.abs(np.diff(measured[:, 5], append=measured[-1, 5]))
    grip_command_step = np.abs(np.diff(actions[:, 5], prepend=actions[0, 5]))
    residual = np.abs(actions - measured)
    quiet = (
        eligible
        & (ee_displacement < 0.0001)
        & (grip_step < 0.2)
        & (grip_command_step < 0.2)
        & (residual[:, :5].max(axis=1) < 0.6)
        & (residual[:, 5] < 0.9)
        & (cube_distance > 0.020)
        & (cube_step < 0.0001)
        & ~np.asarray(contact[:-1])
        & ~np.asarray(contact[1:])
        & (bin_distance > 0.06)
    )
    boundaries = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    candidates = []
    for start, end in boundaries.reshape(-1, 2):
        if end - start >= 12:
            candidates.extend(i for i in range(start + 4, end - 4) if (i - start) % 5)
    remove = np.zeros(count, dtype=bool)
    cap = min(len(candidates), int(eligible.sum() * 0.10))
    if cap:
        selected = np.linspace(0, len(candidates) - 1, cap, dtype=int)
        remove[np.asarray(candidates)[selected]] = True
    return remove


def recover_clean_rows(joints, actions, source_joints, source_actions, copies):
    """Match clean archive ticks to the ordered clean/DART groups in the pack."""
    clean = np.empty(len(source_actions), dtype=np.int64)
    cursor = 0
    for i, allowed in enumerate(copies):
        if not (
            cursor < len(actions)
            and np.array_equal(actions[cursor], source_actions[i])
            and np.allclose(joints[cursor], source_joints[i], atol=2e-5, rtol=0)
        ):
            raise ValueError(f"Cannot match packed row {cursor} to source frame {i}")
        clean[i] = cursor
        cursor += 1
        end = min(len(actions), cursor + int(allowed))
        while cursor < end:
            if (
                i + 1 < len(source_actions)
                and np.array_equal(actions[cursor], source_actions[i + 1])
                and np.allclose(joints[cursor], source_joints[i + 1], atol=2e-5, rtol=0)
            ):
                break
            if not (
                np.array_equal(actions[cursor], source_actions[i])
                and abs(joints[cursor, 5] - joints[clean[i], 5]) <= 2e-5
            ):
                raise ValueError(f"Unexpected perturbed label at packed row {cursor}")
            cursor += 1
    if cursor != len(actions):
        raise ValueError(f"Unmatched packed rows after frame {cursor}")
    return clean


def select_relative_rows(bundle, teacher_root, attempts, pack, scene, output):
    human = json.loads((bundle / "export.json").read_text())
    teacher = json.loads((teacher_root / "export.json").read_text())
    pack_manifest = json.loads((pack / "manifest.json").read_text())
    for path, field in (
        (bundle / "export.json", "human_export_sha256"),
        (teacher_root / "export.json", "teacher_export_sha256"),
    ):
        if sha256_file(path) != pack_manifest[field]:
            raise ValueError(f"Archive source differs from packed dataset: {path}")
    human_train = sorted(
        (row for row in human["rows"] if row["split"] == "train"),
        key=lambda row: (row["source_episode_uuid"], row["variant"]),
    )
    originals = {
        row["source_episode_uuid"]: row for row in human_train if row["variant"] == 0
    }
    recovery_variant = {family: i % 4 for i, family in enumerate(sorted(originals))}
    h_rows = ActorExamples(
        bundle / "all", [row["episode_index"] for row in human_train]
    ).columns(*LABEL_COLUMNS)
    t_rows = ActorExamples(teacher_root / "actor").columns(*LABEL_COLUMNS)
    h_indices = {
        episode: np.flatnonzero(h_rows["episode_index"] == episode)
        for episode in {row["episode_index"] for row in human_train}
    }
    source_joint, source_action, source_idle, source_copies = [], [], [], []
    keep_h, keep_t = leading_motion_mask(h_rows), leading_motion_mask(t_rows)
    remove_by_family = {}

    def append(rows, indices, eligible, removal, copies):
        source_joint.append(rows["observation.state"][indices][eligible])
        source_action.append(rows["action"][indices][eligible])
        source_idle.append(removal[eligible])
        source_copies.append(np.full(int(eligible.sum()), copies, dtype=np.uint8))

    for row in human_train:
        family = row["source_episode_uuid"]
        indices = h_indices[row["episode_index"]]
        eligible = keep_h[indices]
        if row["variant"] == 0:
            _, model, states, _, _, _ = archived_human_episode(bundle, row, h_rows)
            remove_by_family[family] = idle_frames(
                model,
                states,
                h_rows["observation.state"][indices],
                h_rows["action"][indices],
                eligible,
            )
        original_indices = h_indices[originals[family]["episode_index"]]
        for field in ("frame_index", "observation.state", "action"):
            np.testing.assert_array_equal(
                h_rows[field][indices], h_rows[field][original_indices]
            )
        append(
            h_rows,
            indices,
            eligible,
            remove_by_family[family],
            3 if row["variant"] == recovery_variant[family] else 0,
        )

    source_human = len(source_joint)
    for _, model, states, indices, _, _ in teacher_episodes(
        teacher, attempts, t_rows, set(originals), None
    ):
        eligible = keep_t[indices]
        removal = idle_frames(
            model,
            states,
            t_rows["observation.state"][indices],
            t_rows["action"][indices],
            eligible,
        )
        append(t_rows, indices, eligible, removal, 3)

    pack_rows = pack / "rows.npz"
    with np.load(pack_rows, allow_pickle=False) as saved:
        joints, actions, val = (
            saved[key] for key in ("joints", "actions", "validation")
        )
    train = np.flatnonzero(~val)
    np.testing.assert_array_equal(train, np.arange(len(train)))
    clean = recover_clean_rows(
        joints[train],
        actions[train],
        np.concatenate(source_joint),
        np.concatenate(source_action),
        np.concatenate(source_copies),
    )
    n_human = sum(len(a) for a in source_joint[:source_human])
    assert n_human == pack_manifest["counts"]["human"]["frames"]["clean"]
    assert len(clean) - n_human == pack_manifest["counts"]["ACT"]["frames"]["clean"]
    remove = np.concatenate(source_idle)
    keep = np.ones(len(actions), dtype=bool)
    keep[clean[remove]] = False
    if not keep[val].all() or not 0 < np.count_nonzero(~keep) <= len(train) * 0.10:
        raise ValueError("Idle filter must remove a small, training-only subset")
    retained_clean = clean[~remove]
    model = mujoco.MjModel.from_binary_path(str(scene / "model.mjb"))
    gripper_span = np.ptp(model.actuator("gripper").ctrlrange)
    floor = [0.5] * 5 + [100 * np.deg2rad(0.5) / gripper_span]
    delta = actions - joints
    scale = np.maximum(np.percentile(np.abs(delta[retained_clean]), 99, axis=0), floor)
    report = {
        "pack_rows_sha256": sha256_file(pack_rows),
        "kept_training_rows": int(keep[train].sum()),
        "original_training_rows": len(train),
        "removed_idle_rows": {
            "human": int(remove[:n_human].sum()),
            "ACT": int(remove[n_human:].sum()),
        },
        "untouched_validation_rows": int(val.sum()),
        "retained_clean_rows_for_scale": len(retained_clean),
        "delta_scale_deg_or_gripper_pp": scale.tolist(),
        "clipped_fraction_per_joint": (np.abs(delta[train[keep[train]]]) > scale)
        .mean(axis=0)
        .tolist(),
        "idle_rule": "12+ quiet ticks; <0.1 mm tip and cube step; quiet gripper and small command residual; protect robot-cube contact, 2 cm around cube and 6 cm around bin; keep run boundaries and a regular sample; cap at 10% per source; preserve DART",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, keep=keep, scale=scale)
    report["selection_sha256"] = sha256_file(output)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    pack = subcommands.add_parser(
        "pack", help="Render and pack BC images from archived states."
    )
    select = subcommands.add_parser(
        "select-relative",
        help="Build an idle-frame mask and relative action scales for the pack.",
    )
    for command in (pack, select):
        for name in ("bundle", "teacher-root", "attempts", "output"):
            command.add_argument(f"--{name}", type=Path, required=True)
    pack.add_argument("--wrist-refit", action="store_true")
    pack.add_argument(
        "--limit-per-source", type=int, help="Limit episodes for integration checks."
    )
    select.add_argument("--pack", type=Path, required=True)
    select.add_argument("--scene", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pack":
        if args.limit_per_source is not None and args.limit_per_source < 1:
            parser.error("--limit-per-source must be positive")
        pack_rgb(
            args.bundle,
            args.teacher_root,
            args.attempts,
            args.output,
            limit=args.limit_per_source,
            wrist_refit=args.wrist_refit,
        )
    else:
        select_relative_rows(
            args.bundle,
            args.teacher_root,
            args.attempts,
            args.pack,
            args.scene,
            args.output,
        )


if __name__ == "__main__":
    main()
