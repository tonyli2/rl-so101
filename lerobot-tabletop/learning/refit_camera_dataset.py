"""Check a camera-only replay and migrate the frozen rollout suites."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from recording.archive import load_episode_archive, restore_state, sha256_file
from recording.replay import _camera_overrides, _episodes


def verify_pose(model, state, refit):
    data = mujoco.MjData(model)
    restore_state(model, data, state)
    camera = model.camera("overhead").id
    np.testing.assert_allclose(
        data.cam_xpos[camera], refit["world_position_m"], atol=1e-6
    )
    rotation = data.cam_xmat[camera].reshape(3, 3)
    np.testing.assert_allclose(rotation[:, :2].T.ravel(), refit["xyaxes"], atol=1e-6)


def verify_replay(source, replayed, refit, episode=None):
    originals = _episodes(source, episode)
    results = _episodes(replayed)
    if [row["episode_uuid"] for row in originals] != [
        row["episode_uuid"] for row in results
    ]:
        raise ValueError("Replay changed episode identity or order")
    for row in originals:
        uuid = row["episode_uuid"]
        _, before, old_model = load_episode_archive(source, uuid)
        _, after, new_model = load_episode_archive(replayed, uuid)
        if before.keys() != after.keys():
            raise ValueError(f"Replay changed archive columns for {uuid}")
        for name in before:
            np.testing.assert_array_equal(after[name], before[name])
        for field in (
            "body_pos",
            "body_mass",
            "geom_size",
            "geom_friction",
            "actuator_ctrlrange",
            "cam_intrinsic",
            "cam_resolution",
        ):
            np.testing.assert_array_equal(
                getattr(new_model, field), getattr(old_model, field)
            )
        wrist = old_model.camera("wrist_cam")
        np.testing.assert_array_equal(new_model.camera("wrist_cam").pos, wrist.pos)
        np.testing.assert_array_equal(new_model.camera("wrist_cam").quat, wrist.quat)
        verify_pose(new_model, after["states"][0], refit)
    print(
        f"Verified {len(results)} replayed archives, exact labels, unchanged wrist and refit overhead",
        flush=True,
    )


def migrate_suite(source, output, overrides, refit):
    old_manifest = json.loads((source / "manifest.json").read_text())
    for name, key in (("model.mjb", "model_sha256"), ("states.npz", "states_sha256")):
        if sha256_file(source / name) != old_manifest[key]:
            raise ValueError(f"Source suite checksum mismatch for {name}")
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".camera-refit-"
    ) as workspace:
        staged = Path(workspace) / output.name
        shutil.copytree(source, staged)
        model = mujoco.MjModel.from_binary_path(str(staged / "model.mjb"))
        _camera_overrides(model, overrides)
        with np.load(staged / "states.npz") as arrays:
            verify_pose(model, arrays["states"][0], refit)
        mujoco.mj_saveModel(model, str(staged / "model.mjb"))
        manifest = {
            **old_manifest,
            "name": old_manifest["name"] + "-overhead-refit",
            "model_sha256": sha256_file(staged / "model.mjb"),
            "overhead_camera_refit": {
                "source_model_sha256": old_manifest["model_sha256"],
                "override": overrides,
            },
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if sha256_file(staged / "states.npz") != old_manifest["states_sha256"]:
            raise ValueError("Migrated suite unexpectedly changed the states")
        if output.exists():
            if (
                sha256_file(output / "manifest.json")
                != sha256_file(staged / "manifest.json")
                or sha256_file(output / "model.mjb") != manifest["model_sha256"]
                or sha256_file(output / "states.npz") != manifest["states_sha256"]
            ):
                raise FileExistsError(
                    f"Existing suite differs from the refit: {output}"
                )
        else:
            staged.rename(output)
    print(
        f"Verified {output.name}: {len(old_manifest['cases'])} unchanged cases with refit overhead",
        flush=True,
    )


WRIST_CALIBRATION = (
    Path(__file__).resolve().parents[1]
    / "mounts/calibration/wrist_extrinsics_refit.json"
)


def refit_wrist(model, calibration):
    camera = model.camera("wrist_cam")
    if camera.mode[0] != mujoco.mjtCamLight.mjCAMLIGHT_FIXED:
        raise ValueError("Expected a fixed camera attached to the wrist")
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, camera.quat)
    camera.pos[:] += rotation.reshape(3, 3) @ calibration["camera_offset_m"]
    vector = np.deg2rad(calibration["camera_rotvec_deg"])
    angle = np.linalg.norm(vector)
    correction = np.array([1.0, 0.0, 0.0, 0.0])
    if angle:
        mujoco.mju_axisAngle2Quat(correction, vector / angle, angle)
    original = camera.quat.copy()
    mujoco.mju_mulQuat(camera.quat, original, correction)


def migrate_wrist(source, output):
    manifest = json.loads((source / "manifest.json").read_text())
    if "wrist_camera_refit" in manifest:
        raise ValueError(f"{source} already has a wrist pose correction")
    model_path = source / "model.mjb"
    arrays, field = (
        ("training.npz", "training_sha256")
        if "training_sha256" in manifest
        else ("states.npz", "states_sha256")
    )
    for file, key in ((model_path, "model_sha256"), (source / arrays, field)):
        if sha256_file(file) != manifest[key]:
            raise ValueError(f"Checksum mismatch for {file}")
    calibration = json.loads(WRIST_CALIBRATION.read_text())
    model = mujoco.MjModel.from_binary_path(str(model_path))
    refit_wrist(model, calibration)
    camera = model.camera("wrist_cam")
    manifest["wrist_camera_refit"] = {
        "calibration_sha256": sha256_file(WRIST_CALIBRATION),
        "source_model_sha256": manifest["model_sha256"],
        "pos": camera.pos.tolist(),
        "quat": camera.quat.tolist(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(
        prefix=".wrist-refit-", dir=output.parent
    ) as workspace:
        stage = Path(workspace) / output.name
        stage.mkdir()
        shutil.copyfile(source / arrays, stage / arrays)
        model_out = stage / "model.mjb"
        mujoco.mj_saveModel(model, str(model_out))
        compiled = mujoco.MjModel.from_binary_path(str(model_out))
        originals = mujoco.MjModel.from_binary_path(str(model_path))
        # Revert the optical fields and compare the serialized model as a whole.
        compiled.camera("wrist_cam").pos[:] = originals.camera("wrist_cam").pos
        compiled.camera("wrist_cam").quat[:] = originals.camera("wrist_cam").quat
        original_bytes = np.empty(mujoco.mj_sizeModel(originals), dtype=np.uint8)
        reverted_bytes = np.empty(mujoco.mj_sizeModel(compiled), dtype=np.uint8)
        mujoco.mj_saveModel(originals, None, original_bytes)
        mujoco.mj_saveModel(compiled, None, reverted_bytes)
        np.testing.assert_array_equal(original_bytes, reverted_bytes)
        if sha256_file(stage / arrays) != manifest[field]:
            raise ValueError("Wrist refit changed saved states")
        manifest["model_sha256"] = sha256_file(model_out)
        if "name" in manifest:
            manifest["name"] += "-wrist-refit"
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    print(
        f"Verified optical-only refit of {output}; archived states unchanged",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--replayed", type=Path)
    parser.add_argument(
        "--wrist",
        nargs=2,
        type=Path,
        metavar=("SOURCE", "OUTPUT"),
        help="Refit only the wrist pose of a frozen scene or rollout suite.",
    )
    parser.add_argument("--episode")
    parser.add_argument("--old-export", type=Path)
    parser.add_argument("--new-export", type=Path)
    parser.add_argument("--overrides", type=Path)
    args = parser.parse_args()
    if args.wrist is not None:
        if any(
            (
                args.source,
                args.replayed,
                args.episode,
                args.old_export,
                args.new_export,
                args.overrides,
            )
        ):
            parser.error("--wrist takes only the source and output directories")
        migrate_wrist(*args.wrist)
        return
    if args.source is None or args.replayed is None:
        parser.error("Overhead verification requires --source and --replayed")
    refit_path = (
        Path(__file__).resolve().parents[1]
        / "mounts/calibration/overhead_extrinsics_refit.json"
    )
    refit = json.loads(refit_path.read_text())
    verify_replay(args.source, args.replayed, refit, args.episode)
    if not (args.old_export or args.new_export or args.overrides):
        return
    if (
        not (args.old_export and args.new_export and args.overrides)
        or args.episode is not None
    ):
        parser.error(
            "Suite migration requires both full exports and the camera override"
        )
    before, after = [
        json.loads((d / "export.json").read_text())
        for d in (args.old_export, args.new_export)
    ]
    for field in ("rows", "train_indices", "eval_indices", "native_episode_order"):
        if before[field] != after[field]:
            raise ValueError(
                f"Corrected export changed frozen episode/split metadata: {field}"
            )
    if (
        after["status"] != "complete"
        or after["assembly_check"]["frames"] != before["assembly_check"]["frames"]
    ):
        raise ValueError("Corrected export is incomplete or has different frame counts")
    overrides = json.loads(args.overrides.read_text())
    if set(overrides) != {"overhead"} or set(overrides["overhead"]) != {"pos", "quat"}:
        raise ValueError("Expected a camera pose-only refit")
    evaluation = args.new_export / "evaluation"
    evaluation.mkdir(exist_ok=True)
    for name in ("validation", "final-test"):
        migrate_suite(
            args.old_export / "evaluation" / name, evaluation / name, overrides, refit
        )


if __name__ == "__main__":
    main()
