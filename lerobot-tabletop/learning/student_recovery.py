"""Load archived demonstrations and render contact-aware pose perturbations for BC."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from recording.archive import load_episode_archive, restore_state, sha256_file
from recording.replay import _joint_state, _metadata, _observation
from recording.schema import CAMERAS, JOINTS
from recording.self_collision import RecordingCollisionChecker
from recording.visual_randomization import apply_profile, augment_image

from learning.reachability import _obstacle_contact


def leading_motion_mask(rows):
    """Keep each episode from its first arm command over one degree onward."""
    episodes = rows["episode_index"]
    joints, actions = rows["observation.state"], rows["action"]
    moving = (np.abs(actions[:, :5] - joints[:, :5]) > 1.0).any(axis=1)
    keep = np.ones(len(episodes), dtype=bool)
    edges = np.r_[0, np.flatnonzero(episodes[1:] != episodes[:-1]) + 1, len(episodes)]
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        active = np.flatnonzero(moving[start:end])
        if active.size:
            keep[start : start + active[0]] = False
    return keep


def label_fingerprint(joints, actions):
    digest = hashlib.sha256()
    for values in (joints, actions):
        digest.update(np.ascontiguousarray(values, dtype=np.float32))
    return digest.hexdigest()


def episode_rows(rows, episode):
    indices = np.flatnonzero(rows["episode_index"] == episode)
    np.testing.assert_array_equal(rows["frame_index"][indices], np.arange(len(indices)))
    if not indices.size:
        raise ValueError(f"Missing actor dataset episode {episode}")
    return indices


def cube_contacts(model, data, robot_bodies, cube):
    """Return the robot geoms touching the cube and its deepest support penetration."""
    robot_contacts = set()
    support_penetration = 0.0
    for contact in data.contact:
        if contact.dist > 0:
            continue
        a, b = model.geom_bodyid[contact.geom]
        if a != cube and b != cube:
            continue
        other = int(contact.geom[1] if a == cube else contact.geom[0])
        if model.geom_bodyid[other] in robot_bodies:
            robot_contacts.add(other)
        else:
            support_penetration = max(support_penetration, -float(contact.dist))
    return robot_contacts, support_penetration


def cube_pose_in_gripper(data, gripper, cube):
    """Capture the cube pose relative to the rigid gripper body."""
    inverse = np.empty(4)
    orientation = np.empty(4)
    mujoco.mju_negQuat(inverse, data.xquat[gripper])
    mujoco.mju_mulQuat(orientation, inverse, data.xquat[cube])
    relative = data.xmat[gripper].reshape(3, 3).T @ (
        data.xpos[cube] - data.xpos[gripper]
    )
    return relative, orientation


def place_cube_from_gripper(data, gripper, cube_qadr, local_pose):
    """Restore the same relative cube pose after updating arm kinematics."""
    position, orientation = local_pose
    data.qpos[cube_qadr : cube_qadr + 3] = (
        data.xpos[gripper] + data.xmat[gripper].reshape(3, 3) @ position
    )
    mujoco.mju_mulQuat(
        data.qpos[cube_qadr + 3 : cube_qadr + 7], data.xquat[gripper], orientation
    )


def evenly_spaced(ticks, count):
    if len(ticks) <= count:
        return ticks
    return [ticks[i] for i in np.linspace(0, len(ticks) - 1, count, dtype=int)]


def render_episode(
    episode,
    model,
    states,
    rows,
    indices,
    keep,
    cameras,
    profile,
    frames_per_episode,
    copies,
    sigma,
    rng,
    *,
    camera_size=(480, 640),
    include_clean=False,
):
    """Yield synthetic observations paired with a row's original absolute label."""
    data = mujoco.MjData(model)
    checker = RecordingCollisionChecker(model)
    qadr = [model.joint(name).qposadr[0] for name in JOINTS[:5]]
    ranges = np.asarray([model.joint(name).range for name in JOINTS[:5]])
    cube = model.body("red_cube").id
    cube_qadr = int(model.jnt_qposadr[model.body_jntadr[cube]])
    gripper = model.body("gripper").id
    site = model.site("gripperframe").id
    fingers = {
        geom
        for geom in range(model.ngeom)
        if (model.geom(geom).name or "").startswith(("fixed_jaw_", "moving_jaw_"))
    }
    approach, close, in_contact, after_contact = [], [], [], []
    seen_contact = False
    usable = np.flatnonzero(keep[indices])
    for tick in usable if copies else ():
        restore_state(model, data, states[tick])
        contacts, _ = cube_contacts(model, data, checker.robot_bodies, cube)
        seen_contact = seen_contact or bool(contacts)
        if contacts:
            if contacts <= fingers:
                in_contact.append(int(tick))
        elif seen_contact:
            after_contact.append(int(tick))
        else:
            distance = np.linalg.norm(data.site_xpos[site] - data.xpos[cube])
            (close if distance <= 0.10 else approach).append(int(tick))
    if frames_per_episode is not None:
        count = frames_per_episode
        close = evenly_spaced(
            close, min(len(close), max(count // 2, count - len(approach)))
        )
        approach = evenly_spaced(approach, count - len(close))
        in_contact = evenly_spaced(in_contact, count // 2)
        after_contact = evenly_spaced(after_contact, count // 4)
    phase_ticks = {
        tick: phase
        for phase, ticks in (
            ("approach", approach),
            ("alignment", close),
            ("finger_contact", in_contact),
            ("after_contact", after_contact),
        )
        for tick in ticks
    }
    with mujoco.Renderer(model, *camera_size) as renderer:
        for tick in usable if include_clean else sorted(phase_ticks):
            phase = phase_ticks.get(tick)
            row = indices[tick]
            restore_state(model, data, states[tick])
            measured = _joint_state(model, data)
            np.testing.assert_allclose(
                measured,
                rows["observation.state"][row],
                rtol=0,
                atol=2e-5,
                err_msg=f"Replayed observation differs at {episode}:{tick}",
            )
            if include_clean:
                observation = _observation(
                    model, data, renderer, {"camera_map": cameras}
                )
                yield (
                    int(row),
                    measured,
                    apply_camera_effects(observation["pixels"], profile, tick),
                    np.zeros(5),
                    "clean",
                )
            if phase is None:
                continue
            original = data.qpos[qadr].copy()
            cube_pose = None
            if phase == "finger_contact":
                _, support_penetration = cube_contacts(
                    model, data, checker.robot_bodies, cube
                )
                cube_pose = cube_pose_in_gripper(data, gripper, cube)
            for _ in range(copies):
                for _ in range(4):
                    offset = rng.normal(0, sigma, len(qadr))
                    data.qpos[qadr] = np.clip(original + offset, *ranges.T)
                    if cube_pose is not None:
                        mujoco.mj_kinematics(model, data)
                        place_cube_from_gripper(data, gripper, cube_qadr, cube_pose)
                    mujoco.mj_forward(model, data)
                    contacts, penetration = cube_contacts(
                        model, data, checker.robot_bodies, cube
                    )
                    if cube_pose is None:
                        valid_cube = not contacts
                    else:
                        # Reject placing a carried cube through the table or bin.
                        valid_cube = (
                            bool(contacts)
                            and contacts <= fingers
                            and (penetration <= support_penetration + 0.0001)
                        )
                    if (
                        checker.check(data) is None
                        and not _obstacle_contact(model, data, checker)
                        and valid_cube
                    ):
                        break
                else:
                    continue
                observation = _observation(
                    model, data, renderer, {"camera_map": cameras}
                )
                yield (
                    int(row),
                    observation["agent_pos"],
                    apply_camera_effects(observation["pixels"], profile, tick),
                    np.rad2deg(data.qpos[qadr] - original),
                    phase,
                )


def apply_camera_effects(pixels, profile, tick):
    if profile is None or profile["variant"] == 0:
        return pixels
    return {
        key: augment_image(image, profile, i, tick)
        for i, (key, image) in enumerate(pixels.items())
    }


def archived_human_episode(bundle, source, rows):
    manifest, arrays, model = load_episode_archive(
        bundle / "all", source["episode_uuid"]
    )
    metadata = _metadata(manifest)
    indices = episode_rows(rows, source["episode_index"])
    if not metadata.get("policy_eligible"):
        raise ValueError("Ineligible human trajectory")
    np.testing.assert_array_equal(arrays["applied_actions"], rows["action"][indices])
    # The compiled archive already contains its material and light settings.
    return (
        source["episode_uuid"],
        model,
        arrays["states"],
        indices,
        metadata["camera_map"],
        metadata.get("visual_domain_randomization"),
    )


def teacher_episodes(
    teacher_export, attempts, rows, train_families, limit, *, nominal=False
):
    bundle = Path(teacher_export["bundle"])
    model_path = bundle / "model.mjb"
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (
        sha256_file(bundle / "manifest.json")
        != teacher_export["bundle_manifest_sha256"]
        or sha256_file(model_path) != manifest["model_sha256"]
    ):
        raise ValueError("Teacher scene no longer matches the collection export")
    seeds = teacher_export["actor_episode_seeds"][:limit]
    for episode, seed in enumerate(seeds):
        path = attempts / f"attempt-{seed - teacher_export['seed']:06d}.npz"
        indices = episode_rows(rows, episode)
        with np.load(path, allow_pickle=False) as archive:
            info = json.loads(archive["metadata"].item())
            if (
                info["seed"] != seed
                or info["outcome"] != "success"
                or info["first_contact"] is not None
                or info["source_uuid"] not in train_families
            ):
                raise ValueError(f"Ineligible ACT trajectory {path}")
            np.testing.assert_array_equal(archive["action"], rows["action"][indices])
            states = archive["states"]
        model = mujoco.MjModel.from_binary_path(str(model_path))
        model.body_pos[model.body("box").id] = info["layout"]["bin_position"]
        profile = None if nominal else info["profile"]
        if profile is not None:
            apply_profile(model, profile)
        yield f"act-seed-{seed}", model, states, indices, CAMERAS, profile
