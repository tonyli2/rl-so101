"""Apply the measured wrist lens pose to archived models without changing physics."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from learning.residual_task import sha256

CALIBRATION = (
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


def migrate(source, output):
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
        if sha256(file) != manifest[key]:
            raise ValueError(f"Checksum mismatch for {file}")
    calibration = json.loads(CALIBRATION.read_text())
    model = mujoco.MjModel.from_binary_path(str(model_path))
    refit_wrist(model, calibration)
    camera = model.camera("wrist_cam")
    manifest["wrist_camera_refit"] = {
        "calibration_sha256": sha256(CALIBRATION),
        "source_model_sha256": manifest["model_sha256"],
        "pos": camera.pos.tolist(),
        "quat": camera.quat.tolist(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".wrist-refit-", dir=output.parent) as workspace:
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
        if sha256(stage / arrays) != manifest[field]:
            raise ValueError("Wrist refit changed saved states")
        manifest["model_sha256"] = sha256(model_out)
        if "name" in manifest:
            manifest["name"] += "-wrist-refit"
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    print(f"Verified optical-only refit of {output}; archived states unchanged", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    migrate(args.source, args.output)


if __name__ == "__main__":
    main()
