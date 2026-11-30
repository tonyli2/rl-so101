"""Held-out paired visual stress tests with one frozen physical starting state."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
from mounts.enclosure import update_paper_scene
from recording.archive import capture_state, load_episode_archive, restore_state
from recording.replay import _episodes
from recording.schema import JOINTS
from recording.self_collision import RecordingCollisionChecker
from recording.visual_randomization import apply_profile, augment_image, sample_profile

from learning.reachability import find_reachability_witness, select_reference_pose
from learning.robustness import ScenarioEnv


def apply_case_appearance(model, case):
    profile = case.get("appearance_profile")
    if profile is not None:
        apply_profile(model, profile)
    extra = case.get("secondary_light")
    if extra:
        if model.nlight < 2:
            raise ValueError("Stress case requires an existing secondary light")
        model.light_pos[1] = extra["position"]
        model.light_dir[1] = extra["direction"]
        model.light_diffuse[1] = extra["diffuse"]
        model.light_specular[1] = extra["specular"]


class VisualScenarioEnv(ScenarioEnv):
    def _ensure_world(self):
        created = self._world is None
        world = super()._ensure_world()
        if created:
            self.checker = RecordingCollisionChecker(world.model)
            apply_case_appearance(world.model, self.case)
        return world

    def _obs(self, world):
        images = {}
        for i, (key, name) in enumerate(self.cameras.items()):
            update_paper_scene(world.renderer, world.model, world.data, name)
            image = world.renderer.render().copy()
            if self.case.get("appearance_profile") is not None:
                image = augment_image(
                    image, self.case["appearance_profile"], i, self._steps
                )
            images[key] = image
        return {"agent_pos": world.joint_state(), "pixels": images}


def modest_profile(pair):
    p = sample_profile(pair, 1, seed=202611251)
    p["light_intensity"]["scale"] = 1 + 0.5 * (p["light_intensity"]["scale"] - 1)
    p["light_direction"]["tilt_x"] *= 0.6
    p["light_direction"]["tilt_y"] *= 0.6
    p["light_color"]["rgb_gain"] = [
        1 + 0.5 * (v - 1) for v in p["light_color"]["rgb_gain"]
    ]
    p["camera_effects"]["exposure"] = 1 + 0.5 * (p["camera_effects"]["exposure"] - 1)
    p["camera_effects"]["noise_sigma_255"] = 1.5
    p["camera_effects"]["blur_radius_px"] = 0.2
    return p


def prepare(source, bootstrap, destination):
    if destination.exists():
        raise FileExistsError(
            "Final suite already exists; never overwrite a frozen test set"
        )
    source_rows = _episodes(source)
    observed = np.array(
        [
            r["metadata"]["layout_randomization"]["cube_position"][:2]
            for r in source_rows
        ]
    )
    manifest, archive, model = load_episode_archive(bootstrap, 0)
    data = mujoco.MjData(model)
    restore_state(model, data, archive["states"][0])
    cube_id, box_id = model.body("red_cube").id, model.body("box").id
    cube0 = data.xpos[cube_id].copy()
    bin0 = data.xpos[box_id].copy()
    reference = select_reference_pose(model, archive["states"], cube0)
    checker = RecordingCollisionChecker(model)
    qadr = model.jnt_qposadr[[model.joint(n).id for n in JOINTS]]
    ids = np.array([model.actuator(n).id for n in JOINTS])
    cube_qa = int(model.jnt_qposadr[model.body_jntadr[cube_id]])
    # Pick an unused gap inside the demonstrated position envelope, rather than
    # an unreachable extrapolation chosen just to make scores low.
    axis = [
        np.linspace(
            max(observed[:, i].min() + 0.003, cube0[i] - 0.035),
            min(observed[:, i].max() - 0.003, cube0[i] + 0.035),
            31,
        )
        for i in range(2)
    ]
    candidates = [
        (
            float(np.linalg.norm(observed - [x, y], axis=1).min()),
            np.array([x, y, cube0[2]]),
        )
        for x in axis[0]
        for y in axis[1]
    ]
    candidates.sort(key=lambda x: -x[0])
    renderer = mujoco.Renderer(model, 480, 640)
    renderer.enable_segmentation_rendering()
    selected = None
    try:
        for distance, position in candidates[:100]:
            if distance < 0.006:
                continue
            witness = find_reachability_witness(
                model,
                reference["qpos"],
                np.array(reference["position"]) + position - cube0,
            )
            if not witness["reachable"]:
                continue
            for state_index in (0, 15, 30, 45, 60):
                restore_state(model, data, archive["states"][state_index])
                data.qpos[cube_qa : cube_qa + 3] = position
                data.qvel[:] = 0
                data.qacc_warmstart[:] = 0
                data.ctrl[ids] = data.qpos[qadr]
                mujoco.mj_forward(model, data)
                if checker.check(data):
                    continue
                if (
                    np.linalg.norm(
                        data.site_xpos[model.site("gripperframe").id] - position
                    )
                    < 0.07
                ):
                    continue
                valid = True
                for _ in range(63):
                    mujoco.mj_step(model, data)
                    if checker.check(data):
                        valid = False
                        break
                mujoco.mj_forward(model, data)
                if not valid or checker.check(data):
                    continue
                robot_object_contact = any(
                    c.dist <= 0
                    and any(
                        int(model.geom_bodyid[g]) in checker.robot_bodies
                        for g in c.geom
                    )
                    and any(
                        int(model.geom_bodyid[g]) in (cube_id, box_id) for g in c.geom
                    )
                    for c in data.contact
                )
                if robot_object_contact:
                    continue
                update_paper_scene(renderer, model, data, "overhead")
                image = renderer.render()
                gids = np.flatnonzero(model.geom_bodyid == cube_id)
                mask = (image[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(
                    image[:, :, 0], gids
                )
                y, x = np.where(mask)
                if (
                    len(x) < 16
                    or x.min() < 2
                    or y.min() < 2
                    or x.max() >= 638
                    or y.max() >= 478
                ):
                    continue
                selected = {
                    "state": capture_state(model, data),
                    "position": data.xpos[cube_id].copy(),
                    "minimum_distance_from_recorded_cube_m": distance,
                    "reference_state_index": state_index,
                    "reachability": witness,
                }
                break
            if selected:
                break
    finally:
        renderer.close()
    if selected is None:
        raise RuntimeError("No unused, clear, visible, endpoint-verified layout found")
    destination.mkdir(parents=True)
    mujoco.mj_saveModel(model, str(destination / "model.mjb"))
    cases = []
    factors = ["dim_light", "bright_light", "side_light", "blur", "warm_light"]
    for pair, factor in enumerate(factors):
        mild = modest_profile(pair)
        for severity in ("modest", "stress"):
            profile = copy.deepcopy(mild)
            case = {
                "id": f"pair{pair + 1}_{severity}_{factor}",
                "family": severity,
                "index": len(cases),
                "pair": pair + 1,
                "stress_factor": factor,
                "primary": True,
                "appearance_profile": profile,
                "cube_position": selected["position"].tolist(),
                "bin_position": bin0.tolist(),
            }
            if severity == "stress":
                if factor == "dim_light":
                    profile["light_intensity"] = {"scale": 0.35, "ambient_scale": 0.55}
                elif factor == "bright_light":
                    profile["light_intensity"] = {"scale": 1.9, "ambient_scale": 1.2}
                elif factor == "side_light":
                    pos = selected["position"] + np.array([0.1, 0.15, 0.35])
                    direction = selected["position"] - pos
                    case["secondary_light"] = {
                        "position": pos.tolist(),
                        "direction": (direction / np.linalg.norm(direction)).tolist(),
                        "diffuse": [1.15, 1.0, 0.85],
                        "specular": [0.5, 0.5, 0.5],
                    }
                elif factor == "blur":
                    profile["camera_effects"]["blur_radius_px"] = 1.8
                elif factor == "warm_light":
                    profile["light_color"]["rgb_gain"] = [1.2, 0.88, 0.65]
            cases.append(case)
    np.savez_compressed(
        destination / "states.npz",
        states=np.repeat(selected["state"][None], 10, axis=0),
        bin_positions=np.repeat(bin0[None], 10, axis=0),
    )
    result = {
        "schema_version": 1,
        "name": "sim-varying-1-final-visual-test-v1",
        "role": "final_test",
        "appearance_protocol": "visual-v1",
        "source_episode_uuid": manifest["episode_uuid"],
        "fps": 30,
        "deadline": 900,
        "height": 480,
        "width": 640,
        "substeps": manifest["metadata"]["substeps"],
        "instruction": manifest["metadata"]["task"],
        "cases": cases,
        "bin_reachability_checked": True,
        "bin_reachability": "Original demonstrated bootstrap bin destination; no displacement",
        "novel_cube_reachability": selected["reachability"],
        "minimum_distance_from_recorded_cube_m": selected[
            "minimum_distance_from_recorded_cube_m"
        ],
        "initial_robot_reference_state_index": selected["reference_state_index"],
        "all_ten_share_identical_physics_state": True,
        "held_out_from_data_export": True,
        "scope": "Conditional visual robustness at one new layout and one arm pose; not a workspace-wide success estimate",
        "usage": "Use development validation to select checkpoints. Reserve this frozen set for final comparison, or explicitly label results test-tuned.",
        "source_dataset": str(source.resolve()),
        "source_bootstrap": str(bootstrap.resolve()),
        "model_sha256": hashlib.sha256(
            (destination / "model.mjb").read_bytes()
        ).hexdigest(),
        "states_sha256": hashlib.sha256(
            (destination / "states.npz").read_bytes()
        ).hexdigest(),
    }
    (destination / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(destination),
                "cube": selected["position"].tolist(),
                "nearest_demonstrated_cube_mm": selected[
                    "minimum_distance_from_recorded_cube_m"
                ]
                * 1000,
                "cases": 10,
            }
        ),
        flush=True,
    )


def prepare_validation(source, destination):
    """Rollout validation uses only the five held-out source families."""
    from learning.export_visual_dataset import make_plan

    if destination.exists():
        raise FileExistsError("Validation suite is already frozen")
    plan = [r for r in make_plan(_episodes(source)) if r["split"] == "eval"]
    states, bins, cases = [], [], []
    reference_model = None
    for row in plan:
        manifest, arrays, current = load_episode_archive(
            source, row["source_episode_uuid"]
        )
        data = mujoco.MjData(current)
        restore_state(current, data, arrays["states"][0])
        if RecordingCollisionChecker(current).check(data):
            raise ValueError("Validation source has initial prohibited contact")
        if reference_model is None:
            reference_model = current
        else:
            if (
                current.names != reference_model.names
                or current.opt.timestep != reference_model.opt.timestep
            ):
                raise ValueError("Validation scenes have incompatible physics layouts")
            for name in (
                "body_mass",
                "body_inertia",
                "geom_size",
                "geom_pos",
                "geom_friction",
                "cam_pos",
                "cam_quat",
                "cam_intrinsic",
            ):
                if not np.array_equal(
                    getattr(current, name), getattr(reference_model, name)
                ):
                    raise ValueError(f"Validation scenes differ in {name}")
            body_pos = current.body_pos.copy()
            body_pos[current.body("box").id] = reference_model.body_pos[
                reference_model.body("box").id
            ]
            if not np.array_equal(body_pos, reference_model.body_pos):
                raise ValueError("Unexpected static geometry variation")
        position = data.xpos[current.body("box").id].copy()
        states.append(arrays["states"][0])
        bins.append(position)
        cases.append(
            {
                "id": f"source{row['source_episode_index']:02d}_variant{row['variant']}",
                "index": len(cases),
                "family": "nominal" if row["variant"] == 0 else "randomized",
                "primary": True,
                "appearance_profile": sample_profile(
                    row["source_episode_index"], row["variant"]
                ),
                "source_episode_index": row["source_episode_index"],
                "source_episode_uuid": row["source_episode_uuid"],
                "bin_position": position.tolist(),
            }
        )
    destination.mkdir(parents=True)
    mujoco.mj_saveModel(reference_model, str(destination / "model.mjb"))
    np.savez_compressed(destination / "states.npz", states=states, bin_positions=bins)
    result = {
        "schema_version": 1,
        "name": "sim-varying-1-visual-validation-v1",
        "role": "development_validation",
        "appearance_protocol": "visual-v1",
        "cases": cases,
        "fps": 30,
        "deadline": 900,
        "height": 480,
        "width": 640,
        "substeps": manifest["metadata"]["substeps"],
        "instruction": manifest["metadata"]["task"],
        "source_dataset": str(source.resolve()),
        "bin_reachability_checked": True,
        "bin_reachability": "Successful human demonstrations under these exact layouts",
        "source_family_split_seed": 20261125,
        "scope": "20 rollouts from five held-out validation trajectories; use for checkpoint selection, not final test claims",
        "model_sha256": hashlib.sha256(
            (destination / "model.mjb").read_bytes()
        ).hexdigest(),
        "states_sha256": hashlib.sha256(
            (destination / "states.npz").read_bytes()
        ).hexdigest(),
    }
    (destination / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print("VALIDATION SUITE", destination, "20 cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bootstrap", type=Path)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.validation:
        prepare_validation(args.source, args.output)
    else:
        if args.bootstrap is None:
            parser.error("--bootstrap is required for the final test suite")
        prepare(args.source, args.bootstrap, args.output)


if __name__ == "__main__":
    main()
