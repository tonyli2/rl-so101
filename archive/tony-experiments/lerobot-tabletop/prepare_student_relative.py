"""Build a conservative idle-frame selection for the existing packed BC images."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from learning.student_recovery import leading_motion_mask
from prepare_student_recovery import archived_human_episode, teacher_episodes
from recording.archive import STATE_MASK
from recording.self_collision import RecordingCollisionChecker
from train_student_bc import ActorExamples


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
        contact.append(any(
            (a == cube and b in robot_bodies) or (b == cube and a in robot_bodies)
            for a, b in (model.geom_bodyid[item.geom] for item in data.contact)
        ))
    ee, cube_positions, bin_positions = map(np.asarray, (ee, cube_positions, bin_positions))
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


def prepare(bundle, teacher_root, attempts, pack, scene, output):
    human = json.loads((bundle / "export.json").read_text())
    teacher = json.loads((teacher_root / "export.json").read_text())
    pack_manifest = json.loads((pack / "manifest.json").read_text())
    for path, field in (
        (bundle / "export.json", "human_export_sha256"),
        (teacher_root / "export.json", "teacher_export_sha256"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != pack_manifest[field]:
            raise ValueError(f"Archive source differs from packed dataset: {path}")
    human_train = sorted(
        (row for row in human["rows"] if row["split"] == "train"),
        key=lambda row: (row["source_episode_uuid"], row["variant"]),
    )
    originals = {
        row["source_episode_uuid"]: row for row in human_train if row["variant"] == 0
    }
    recovery_variant = {family: i % 4 for i, family in enumerate(sorted(originals))}
    columns = ("episode_index", "frame_index", "observation.state", "action")
    h_rows = ActorExamples(
        bundle / "all", [row["episode_index"] for row in human_train]
    ).columns(*columns)
    t_rows = ActorExamples(teacher_root / "actor").columns(*columns)
    h_indices = {episode: np.flatnonzero(h_rows["episode_index"] == episode)
                 for episode in {row["episode_index"] for row in human_train}}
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
                model, states, h_rows["observation.state"][indices],
                h_rows["action"][indices], eligible,
            )
        original_indices = h_indices[originals[family]["episode_index"]]
        for field in ("frame_index", "observation.state", "action"):
            np.testing.assert_array_equal(h_rows[field][indices], h_rows[field][original_indices])
        append(h_rows, indices, eligible, remove_by_family[family],
               3 if row["variant"] == recovery_variant[family] else 0)

    source_human = len(source_joint)
    for _, model, states, indices, _, _ in teacher_episodes(
        teacher, attempts, t_rows, set(originals), None
    ):
        eligible = keep_t[indices]
        removal = idle_frames(
            model, states, t_rows["observation.state"][indices], t_rows["action"][indices], eligible
        )
        append(t_rows, indices, eligible, removal, 3)

    pack_rows = pack / "rows.npz"
    with np.load(pack_rows, allow_pickle=False) as saved:
        joints, actions, val = (saved[key] for key in ("joints", "actions", "validation"))
    train = np.flatnonzero(~val)
    np.testing.assert_array_equal(train, np.arange(len(train)))
    clean = recover_clean_rows(
        joints[train], actions[train], np.concatenate(source_joint),
        np.concatenate(source_action), np.concatenate(source_copies),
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
        "pack_rows_sha256": hashlib.sha256(pack_rows.read_bytes()).hexdigest(),
        "kept_training_rows": int(keep[train].sum()),
        "original_training_rows": len(train),
        "removed_idle_rows": {
            "human": int(remove[:n_human].sum()),
            "ACT": int(remove[n_human:].sum()),
        },
        "untouched_validation_rows": int(val.sum()),
        "retained_clean_rows_for_scale": len(retained_clean),
        "delta_scale_deg_or_gripper_pp": scale.tolist(),
        "clipped_fraction_per_joint": (np.abs(delta[train[keep[train]]]) > scale).mean(axis=0).tolist(),
        "idle_rule": "12+ quiet ticks; <0.1 mm tip and cube step; quiet gripper and small command residual; protect robot-cube contact, 2 cm around cube and 6 cm around bin; keep run boundaries and a regular sample; cap at 10% per source; preserve DART",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, keep=keep, scale=scale)
    report["selection_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "teacher-root", "attempts", "pack", "scene", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.bundle, args.teacher_root, args.attempts, args.pack, args.scene, args.output)


if __name__ == "__main__":
    main()
